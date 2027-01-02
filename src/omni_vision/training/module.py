"""``OmniLightningModule``: the student, frozen teachers and loss weighting in one module."""

from __future__ import annotations

import itertools
import time
from collections.abc import Iterable, Mapping
from typing import Any, cast

import lightning as pl
import torch
from torch import Tensor, nn
from torch.optim.lr_scheduler import LambdaLR
from torchmetrics import Metric

from omni_vision.components import build, build_teachers
from omni_vision.config import active_teachers
from omni_vision.core.errors import ConfigError
from omni_vision.core.types import IMAGE, Batch
from omni_vision.models.omni import build_model
from omni_vision.tasks.base import Task
from omni_vision.teachers.base import Teacher, TeacherProvider
from omni_vision.training.checkpoint import (
    DATA_HISTORY,
    TEACHER_DIMS,
    check_cameras,
    data_history,
    data_record,
)
from omni_vision.training.optim import warmup_cosine
from omni_vision.utils.redact import redact

TEACHERS_PREFIX = "teachers."
# What a run can be monitored by, whatever its tasks are. Lightning itself provides step and epoch;
# mem_gb needs an accelerator.
LOGGED = ("train/loss", "val/loss", "lr", "throughput_img_s", "mem_gb", "step", "epoch")


def mem_gb(device: torch.device) -> float | None:
    """Accelerator memory in GB (CUDA peak, MPS current); ``None`` on CPU."""
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated() / 1e9
    if device.type == "mps":
        return torch.mps.current_allocated_memory() / 1e9
    return None


class OmniLightningModule(pl.LightningModule):
    """Built from the resolved config as a plain dict, which is also saved as hparams."""

    def __init__(self, cfg: dict[str, Any], teacher_dims: dict[str, int] | None = None) -> None:
        """``teacher_dims`` comes from the teacher cache and is required in offline mode."""
        super().__init__()
        # logger=False: Lightning would send the config to the tracker by itself; cli.train logs a
        # redacted copy instead (design D13).
        self.save_hyperparameters(redact(cfg), logger=False)
        self.cfg = cfg
        provider_cfg = cfg.get("teacher_provider") or {}
        mode = provider_cfg.get("mode", "online")
        if mode == "offline":
            if teacher_dims is None:
                raise ConfigError("offline mode needs the teacher dimensions from the cache")
            self.teachers, self.teacher_dims = nn.ModuleDict(), teacher_dims
        else:
            names = active_teachers(cfg)
            self.teachers = build_teachers(cfg["teachers"], only=names)
            self.teacher_dims = {k: cast(Teacher, t).embed_dim for k, t in self.teachers.items()}
        self.model = build_model(cfg["model"], cfg["tasks"], self.teacher_dims)
        self.model.freeze(cfg.get("freeze") or [])
        self.model.set_frozen_encoder_fp16(bool(cfg.get("frozen_encoder_fp16", False)))
        self.provider = TeacherProvider(
            self.teacher_dims if mode == "offline" else self.teachers, mode=mode
        )
        self.weighting = build(
            "loss",
            {"name": cfg["model"].get("loss_weighting", "fixed")},
            path="model.loss_weighting",
            weights={k: cast(Task, t).weight for k, t in self.model.tasks.items()},
        )
        # Teacher weights are not checkpointed (see on_save_checkpoint), so loading is lenient.
        self.strict_loading = False
        self._t_last: float | None = None
        self._validated: set[str] = set()  # names of the validation values so far
        # The data of earlier runs that this one starts from.
        self.data_history: list[dict[str, Any]] = []

    def compute_losses(
        self, batch: Batch, stage: str, *, with_metrics: bool = False
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Total weighted loss plus detached per-task components, keyed ``<stage>/<task>/<x>``."""
        teachers = self.provider(batch)
        out = self.model(batch)
        per_task: dict[str, Tensor] = {}
        logs: dict[str, Tensor] = {}
        for name, module in self.model.tasks.items():
            task = cast(Task, module)
            target = task.targets(batch, teachers)
            parts = task.loss(out[name], target)
            per_task[name] = parts["loss"]
            logs.update({f"{stage}/{name}/{k}": v.detach() for k, v in parts.items()})
            if with_metrics:
                if getattr(task, "epoch_metric", None) is not None:
                    task.update_epoch_metric(out[name], batch)
                metrics = task.metrics(out[name], target)
                logs.update({f"{stage}/{name}/{k}": v for k, v in metrics.items()})
        total: Tensor = self.weighting(per_task)
        logs[f"{stage}/loss"] = total.detach()
        return total, logs

    def training_step(self, batch: Batch, batch_idx: int) -> Tensor:
        total, logs = self.compute_losses(batch, "train")
        if not torch.isfinite(total):
            bad = sorted(k for k, v in logs.items() if not torch.isfinite(v))
            raise FloatingPointError(
                f"training loss is not finite at step {self.global_step}: {', '.join(bad)}. "
                "Try a lower optim.lr or trainer.precision=32-true; the last checkpoint is intact."
            )
        bs = int(batch[IMAGE].shape[0])
        self.log_dict(logs, batch_size=bs)
        self.log("lr", float(self.trainer.optimizers[0].param_groups[-1]["lr"]), batch_size=bs)
        now = time.perf_counter()
        if self._t_last is not None:
            self.log("throughput_img_s", bs / max(now - self._t_last, 1e-9), batch_size=bs)
        self._t_last = now
        accum = max(1, int(getattr(self.trainer, "accumulate_grad_batches", 1)))
        if (batch_idx + 1) % accum == 0:
            mem = mem_gb(self.device)
            if mem is not None:
                self.log("mem_gb", mem, batch_size=bs)
        return total

    def on_train_epoch_start(self) -> None:
        self._t_last = None

    def validation_step(self, batch: Batch, batch_idx: int) -> None:
        _, logs = self.compute_losses(batch, "val", with_metrics=True)
        self._validated.update(logs)
        self.log_dict(logs, batch_size=int(batch[IMAGE].shape[0]), sync_dist=True)

    def on_validation_epoch_end(self) -> None:
        for name, module in self.model.tasks.items():
            metric: Metric | None = getattr(module, "epoch_metric", None)
            if metric is None:
                continue
            values = {f"val/{name}/{k}": v for k, v in metric.compute().items()}
            metric.reset()
            self._validated.update(values)
            # They are the same in every process; without sync_dist, Lightning warns about each.
            self.log_dict(values, sync_dist=True)

    def on_train_start(self) -> None:
        """Lightning would notice a monitor that is never logged only after the first epoch.

        The names of the ``val/`` values are known from the validation before training, so without
        it only the prefix is checked. Of ``train/`` names, only the prefix is ever checked.
        """
        trainer = self.cfg["trainer"]
        if trainer.get("limit_val_batches") == 0 or not trainer.get("enable_checkpointing", True):
            return  # it is not used
        monitor = trainer.get("monitor")
        if monitor is None or monitor in LOGGED or monitor.startswith("train/"):
            return
        if monitor in self._validated or (monitor.startswith("val/") and not self._validated):
            return
        raise ConfigError(
            f"trainer.monitor is '{monitor}', which is never logged. Available: "
            f"{', '.join(sorted(self._validated | set(LOGGED)))}"
        )

    def param_groups(self) -> list[dict[str, Any]]:
        """Backbone at ``optim.backbone_lr``; neck, heads and loss weighting at ``optim.lr``.

        Frozen parameters are left out, and so is a group without parameters.
        """
        o = self.cfg["optim"]
        backbone = [p for p in self.model.encoders[IMAGE].parameters() if p.requires_grad]
        ids = {id(p) for p in backbone}
        rest = [
            p
            for p in itertools.chain(self.model.parameters(), self.weighting.parameters())
            if p.requires_grad and id(p) not in ids
        ]
        groups = [
            {"params": backbone, "lr": float(o["backbone_lr"]), "name": "backbone"},
            {"params": rest, "lr": float(o["lr"]), "name": "heads"},
        ]
        groups = [g for g in groups if g["params"]]
        if not groups:
            raise ConfigError("nothing to train: freeze covers every module with parameters")
        return groups

    def build_optimizer(self, total_steps: int) -> dict[str, Any]:
        o = self.cfg["optim"]
        if o.get("name") != "adamw":
            raise ConfigError(f"optim.name '{o.get('name')}' is not supported. Available: adamw")
        opt = torch.optim.AdamW(
            self.param_groups(), weight_decay=float(o["weight_decay"]), betas=tuple(o["betas"])
        )
        warmup, min_ratio = int(o["warmup_steps"]), float(o["min_lr_ratio"])
        sched = LambdaLR(
            opt, lambda s: warmup_cosine(s, warmup=warmup, total=total_steps, min_ratio=min_ratio)
        )
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sched, "interval": "step"}}

    def configure_optimizers(self) -> Any:
        return self.build_optimizer(int(self.trainer.estimated_stepping_batches))

    def _check_same_modules(self, state: Mapping[str, Any]) -> None:
        """Name what was added to or removed from the model since the checkpoint was written."""

        def parts(keys: Iterable[str]) -> set[str]:
            split = [k.split(".") for k in keys]
            names = [n[1:] for n in split if n[0] == "model"]
            found = {".".join(n[:2]) if n[0] in ("tasks", "encoders") else n[0] for n in names}
            return found | {"model.loss_weighting" for n in split if n[0] == "weighting"}

        ours, theirs = parts(self.state_dict()), parts(state)
        if new := sorted(ours - theirs):
            how = [
                "data.history=[]" if name == "temporal" else f"~{name}"
                for name in new
                if name == "temporal" or name.startswith("tasks.")
            ]
            raise ConfigError(
                f"the checkpoint has no weights for {', '.join(new)}, so this run cannot resume "
                "it. " + (f"Resume without: {' '.join(how)}" if how else "Use the same model")
            )
        if gone := sorted(theirs - ours):
            raise ConfigError(
                f"the checkpoint was trained with {', '.join(gone)}, which this run does not have; "
                "resume with the same model and tasks"
            )

    def on_load_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        """Resume only with the same modules, of which the same are frozen.

        The optimizer matches its state to the parameters by position, so it could end up on
        another module's weights without an error.
        """
        self._check_same_modules(checkpoint["state_dict"])
        theirs, ours = (
            sorted((c.get("model", {}).get("temporal") or {}).get("history") or [])
            for c in (checkpoint.get("hyper_parameters", {}), self.cfg)
        )
        if theirs != ours:  # the same shapes, but another time between the frames
            raise ConfigError(
                f"the checkpoint was trained with data.history={theirs}, and this run has {ours}; "
                "resume with the same"
            )
        saved = sorted(checkpoint.get("hyper_parameters", {}).get("freeze") or [])
        if saved != sorted(self.cfg.get("freeze") or []):
            raise ConfigError(
                f"the checkpoint was trained with freeze=[{', '.join(saved)}]; resume with the "
                "same value, or start a new run from its weights with init.ckpt"
            )
        history = data_history(checkpoint)
        check_cameras(self.model, ["bev_encoder"], self.cfg["data"], history[-1]["data"])
        if history[-1] == data_record(self.cfg):  # not with other data, which is another run
            del history[-1]
        self.data_history = history

    def on_save_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        """Drop frozen teacher weights: they are pinned in config and reloaded from source."""
        sd = checkpoint["state_dict"]
        for k in [k for k in sd if k.startswith(TEACHERS_PREFIX)]:
            del sd[k]
        checkpoint[DATA_HISTORY] = [*self.data_history, data_record(self.cfg)]
        checkpoint[TEACHER_DIMS] = dict(self.teacher_dims)  # lets load_student skip the teachers
