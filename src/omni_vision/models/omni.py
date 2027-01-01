"""``OmniModel``: dict of modalities in, dict of task outputs out (the exported network)."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from typing import Any, Self, cast

from omegaconf import DictConfig, OmegaConf
from torch import Tensor, nn

from omni_vision.components import build
from omni_vision.core.contracts import (
    BEV_ENCODER,
    ENCODER,
    EXTRA_ENCODER,
    IMAGE_ENCODER,
    MULTILEVEL_NECK,
    NECK,
    TASK,
    check_contract,
)
from omni_vision.core.errors import ConfigError, MissingModalityError
from omni_vision.core.geometry import focal_length
from omni_vision.core.registry import REGISTRY
from omni_vision.core.types import (
    EGO2IMG,
    IMAGE,
    LIST_KEYS,
    Features,
    ModelOutput,
    ViewGeometry,
)
from omni_vision.models.encoders import ModalityEncoder
from omni_vision.models.select import select_modules
from omni_vision.tasks.base import Task

STRIDE = 32


def _present(inputs: Mapping[str, Any]) -> list[str]:
    return [k for k in inputs if k not in LIST_KEYS and not k.startswith("teacher/")]


class OmniModel(nn.Module):
    """Encoders -> neck (on the image pyramid) -> fusion (other modalities) -> task heads.

    With a ``bev_encoder``, the images come from several cameras and it follows the neck.
    """

    def __init__(
        self,
        encoders: nn.ModuleDict,
        neck: nn.Module,
        fusion: nn.Module,
        tasks: nn.ModuleDict,
        bev_encoder: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.encoders, self.neck, self.fusion, self.tasks = encoders, neck, fusion, tasks
        self.bev_encoder = bev_encoder
        self._frozen: tuple[str, ...] = ()

    def freeze(self, names: Sequence[str]) -> None:
        """Keep the modules at ``names`` fixed: no gradients, and always in eval mode.

        Gradients still pass through them, so freezing the neck does not cut off the encoder.
        A frozen encoder records no graph at all, because the images need no gradient either.
        Eval mode is held when ``train()`` is called on this model or a parent of it, not when it
        is called on a part of the model.
        """
        for module in select_modules(self, names, key="freeze").values():
            module.requires_grad_(False)
        self._frozen = tuple(names)
        self.train(self.training)

    def train(self, mode: bool = True) -> Self:
        """Frozen modules stay in eval mode: no drop-path, no new batch norm statistics."""
        super().train(mode)
        for name in self._frozen:
            self.get_submodule(name).eval()
        return self

    def features(self, inputs: Mapping[str, Tensor]) -> Features:
        if IMAGE not in inputs:
            raise MissingModalityError("omni_model", IMAGE, _present(inputs))
        image = inputs[IMAGE]
        h, w = image.shape[-2:]
        if h % STRIDE or w % STRIDE:
            raise ValueError(
                f"input H,W must be divisible by {STRIDE} (the backbone stride), got {h}x{w}"
            )
        if self.bev_encoder is not None:
            return self._bev_features(image, inputs)
        if image.ndim != 4:
            raise ValueError(
                "the model has no bev_encoder, so it needs images [B,3,H,W], "
                f"got {list(image.shape)}"
            )
        f: Features = self.neck(self.encoders[IMAGE](image))
        extra = {
            m: enc(inputs[m]) for m, enc in self.encoders.items() if m != IMAGE and m in inputs
        }
        if extra:
            f.dense = self.fusion(f.dense, extra)
        return f

    def _bev_features(self, image: Tensor, inputs: Mapping[str, Tensor]) -> Features:
        if image.ndim != 6:
            raise ValueError(
                "the model has a bev_encoder, so it needs images [B,T,N,3,H,W], "
                f"got {list(image.shape)}"
            )
        if EGO2IMG not in inputs:
            raise MissingModalityError("bev_encoder", EGO2IMG, _present(inputs))
        expected = [*image.shape[:3], 4, 4]
        if list(inputs[EGO2IMG].shape) != expected:
            raise ValueError(
                f"{EGO2IMG} must be [B,T,N,4,4] like the images, {expected}, "
                f"got {list(inputs[EGO2IMG].shape)}"
            )
        current, ego2img = image[:, -1], inputs[EGO2IMG][:, -1]
        h, w = image.shape[-2:]
        f: Features = self.neck(self.encoders[IMAGE](current.flatten(0, 1)))
        f.views = ViewGeometry(ego2img, focal_length(ego2img), (h, w))
        f.bev = cast(nn.Module, self.bev_encoder)(f.levels, f.views)
        return f

    def forward(
        self, inputs: Mapping[str, Tensor], tasks: Collection[str] | None = None
    ) -> ModelOutput:
        """Run the heads named in ``tasks`` (default: all); only their modalities are needed."""
        heads = {n: t for n, t in self.tasks.items() if tasks is None or n in tasks}
        present = _present(inputs)
        for name, task in heads.items():
            for modality in cast(Task, task).requires:
                if modality not in inputs:
                    raise MissingModalityError(name, modality, present)
        f = self.features(inputs)
        return {name: task(f) for name, task in heads.items()}


def _plain(cfg: Any) -> Any:
    return OmegaConf.to_container(cfg, resolve=True) if isinstance(cfg, DictConfig) else cfg


def _build_bev_encoder(
    model_cfg: Mapping[str, Any], neck: Any, extra: Sequence[str]
) -> nn.Module | None:
    cfg = model_cfg.get("bev_encoder")  # older checkpoints have no such key
    if cfg is None:
        return None
    if extra:
        raise ConfigError(
            f"model.bev_encoder reads only camera images; remove model.encoders.{extra[0]}"
        )
    check_contract(neck, MULTILEVEL_NECK, path="model.neck", name=model_cfg["neck"]["name"])
    path = "model.bev_encoder"
    encoder: nn.Module = build(
        "bev_encoder",
        cfg,
        path=path,
        in_channels=neck.out_channels,
        level_strides=tuple(neck.level_strides),
    )
    check_contract(encoder, BEV_ENCODER, path=path, name=cfg["name"])
    return encoder


def _task_inputs(
    key: str, cfg: Mapping[str, Any], neck: Any, neck_name: str, bev_encoder: nn.Module | None
) -> dict[str, Any]:
    """The sizes that a task is built with."""
    path = f"tasks.{key}"
    # build() reports a missing name.
    task = REGISTRY.get("task", str(cfg["name"]), path=path) if "name" in cfg else None
    if getattr(task, "reads_levels", False):
        check_contract(neck, MULTILEVEL_NECK, path="model.neck", name=neck_name)
        return {"in_channels": neck.out_channels, "level_strides": tuple(neck.level_strides)}
    if not getattr(task, "reads_bev", False):
        channels = {"dense_channels": neck.out_channels, "summary_channels": neck.summary_channels}
        return dict(channels)
    if bev_encoder is None:
        raise ConfigError(f"{path}: '{cfg['name']}' needs model.bev_encoder, which is not set")
    bev: Any = bev_encoder
    return {
        "in_channels": bev.out_channels,
        "bev_size": bev.bev_size,
        "pc_range": bev.pc_range,
    }


def build_model(
    model_cfg: Mapping[str, Any], tasks_cfg: Mapping[str, Any], teacher_dims: Mapping[str, int]
) -> OmniModel:
    """Build ``OmniModel`` from ``cfg.model`` and ``cfg.tasks``.

    ``teacher_dims`` maps teacher name -> embedding size, for the distillation adaptors.
    """
    model_cfg, tasks_cfg = _plain(model_cfg), _plain(tasks_cfg)
    encoders: dict[str, ModalityEncoder] = {}
    for key, ecfg in model_cfg["encoders"].items():
        path = f"model.encoders.{key}"
        enc = build("modality", ecfg, path=path)
        check_contract(enc, ENCODER, path=path, name=ecfg["name"])
        if enc.modality != key:
            raise ConfigError(
                f"model.encoders.{key}: encoder '{ecfg['name']}' reads modality "
                f"'{enc.modality}'; put it under model.encoders.{enc.modality}"
            )
        contract = IMAGE_ENCODER if key == IMAGE else EXTRA_ENCODER
        check_contract(enc, contract, path=path, name=ecfg["name"])
        encoders[key] = enc
    image = encoders.get(IMAGE)
    if image is None:
        raise ConfigError("model.encoders.image is required: the neck runs on the image pyramid")

    neck = build("neck", model_cfg["neck"], path="model.neck", in_channels=image.channels)
    check_contract(neck, NECK, path="model.neck", name=model_cfg["neck"]["name"])
    fusion = build(
        "fusion",
        model_cfg["fusion"],
        path="model.fusion",
        out_channels=neck.out_channels,
        in_channels={m: e.out_channels for m, e in encoders.items() if m != IMAGE},
    )
    bev_encoder = _build_bev_encoder(model_cfg, neck, extra=sorted(set(encoders) - {IMAGE}))
    tasks: dict[str, Task] = {}
    for key, tcfg in tasks_cfg.items():
        inputs = _task_inputs(key, tcfg, neck, model_cfg["neck"]["name"], bev_encoder)
        extra = {"task_name": key, **inputs}
        if "teacher" in tcfg:
            if tcfg["teacher"] not in teacher_dims:
                raise ConfigError(
                    f"tasks.{key}.teacher '{tcfg['teacher']}' has no known embedding size; "
                    f"known teachers: {', '.join(sorted(teacher_dims)) or '<none>'}"
                )
            extra["teacher_dim"] = teacher_dims[tcfg["teacher"]]
        task = build("task", tcfg, path=f"tasks.{key}", **extra)
        check_contract(task, TASK, path=f"tasks.{key}", name=tcfg["name"])
        for method in ("forward", "loss", "metrics", "targets"):
            # Looked up on the instance: a task may set its loss in __init__, e.g. as a submodule.
            function = getattr(getattr(task, method), "__func__", None)
            undefined = function in {getattr(c, method, Task) for c in (Task, nn.Module)}
            if undefined and not (method == "targets" and task.teacher):
                why = " because it has no teacher" if method == "targets" else ""
                raise ConfigError(f"tasks.{key}: '{tcfg['name']}' must define {method}(){why}")
        tasks[key] = task
    return OmniModel(nn.ModuleDict(encoders), neck, fusion, nn.ModuleDict(tasks), bev_encoder)
