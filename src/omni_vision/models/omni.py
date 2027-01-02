"""``OmniModel``: dict of modalities in, dict of task outputs out (the exported network)."""

from __future__ import annotations

import copy
from collections.abc import Collection, Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import Any, Self, cast

import torch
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
    TEMPORAL,
    check_contract,
)
from omni_vision.core.errors import ConfigError, MissingModalityError
from omni_vision.core.geometry import focal_length
from omni_vision.core.registry import REGISTRY
from omni_vision.core.types import (
    EGO2IMG,
    EGO_MOTION,
    HISTORY_VALID,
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

    With a ``bev_encoder``, the images come from several cameras and it follows the neck. With
    ``temporal``, it also runs on the earlier frames, without gradients, and the maps are fused.
    """

    def __init__(
        self,
        encoders: nn.ModuleDict,
        neck: nn.Module,
        fusion: nn.Module,
        tasks: nn.ModuleDict,
        bev_encoder: nn.Module | None = None,
        temporal: nn.Module | None = None,
        history: int = 0,
    ) -> None:
        super().__init__()
        self.encoders, self.neck, self.fusion, self.tasks = encoders, neck, fusion, tasks
        self.bev_encoder, self.temporal = bev_encoder, temporal
        self.history = history  # the number of earlier frames that temporal was built for
        self._frozen: tuple[str, ...] = ()
        self._frozen_encoder_fp16: bool = False
        self._fp16_encoder: tuple[torch.device, nn.Module] | None = None

    def set_frozen_encoder_fp16(self, enabled: bool) -> None:
        """Enable or disable the MPS fp16 shadow-copy fast path for a frozen image encoder.

        When enabled, a non-registered fp16 copy of ``encoders.image`` is kept alongside the fp32
        original on MPS (doubling encoder weight memory) and outputs are cast back to fp32.
        """
        self._frozen_encoder_fp16 = bool(enabled)
        if not self._frozen_encoder_fp16:
            self._fp16_encoder = None

    def _image_encoder_frozen(self) -> bool:
        return "encoders.image" in self._frozen or "encoders" in self._frozen

    def _encode_image(self, image: Tensor) -> Any:
        if not self._image_encoder_frozen():
            return self.encoders[IMAGE](image)
        with torch.no_grad():
            if (
                self._frozen_encoder_fp16
                and image.device.type == "mps"
                and image.dtype == torch.float32
                and not torch.compiler.is_compiling()
                and not bool(torch.jit.is_tracing())  # type: ignore[attr-defined,no-untyped-call]
            ):
                cached = self._fp16_encoder
                if cached is None or cached[0] != image.device:
                    half_enc = copy.deepcopy(self.encoders[IMAGE]).eval()
                    half_enc = half_enc.to(device=image.device, dtype=torch.float16)
                    self._fp16_encoder = (image.device, half_enc)
                    cached = self._fp16_encoder
                out = cached[1](image.to(torch.float16))
                if isinstance(out, (list, tuple)):
                    return [t.float() for t in out]
                return out.float()
            return self.encoders[IMAGE](image)

    def _apply(self, fn: Any, recurse: bool = True) -> Self:
        self._fp16_encoder = None
        return cast(Self, super()._apply(fn, recurse=recurse))  # type: ignore[no-untyped-call]

    def _load_from_state_dict(self, *args: Any, **kwargs: Any) -> None:
        self._fp16_encoder = None
        super()._load_from_state_dict(*args, **kwargs)

    def invalidate_frozen_cache(self) -> None:
        """Drop the cached fp16 copy of a frozen image encoder after in-place weight loads."""
        self._fp16_encoder = None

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
        self._fp16_encoder = None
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
        f: Features = self.neck(self._encode_image(image))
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
        # The current frame first: autocast keeps the weights it has cast, and those of a pass
        # without gradients would cut off the gradients of the next one.
        f = self._frame_features(image[:, -1], inputs[EGO2IMG][:, -1])
        if self.temporal is not None:
            f.bev = self._fuse(
                cast(Tensor, f.bev),
                image[:, :-1].flatten(0, 1),
                inputs[EGO2IMG][:, :-1].flatten(0, 1),
                inputs,
            )
        return f

    def sample_features(self, inputs: Mapping[str, Tensor]) -> Features:
        """:meth:`features` of one detector sample without a batch axis, for export.

        The images stay at 5 dimensions, the most that CoreML allows (ADR-0007).
        """
        image, ego2img = inputs[IMAGE], inputs[EGO2IMG]
        f = self._frame_features(image[-1:], ego2img[-1:])
        if self.temporal is not None:
            motion = {k: inputs[k][None] for k in (EGO_MOTION, HISTORY_VALID)}
            f.bev = self._fuse(cast(Tensor, f.bev), image[:-1], ego2img[:-1], motion)
        return f

    def _frame_features(self, image: Tensor, ego2img: Tensor) -> Features:
        """Features of one frame: images ``[B, N, 3, H, W]`` and cameras ``[B, N, 4, 4]``."""
        h, w = image.shape[-2:]
        f: Features = self.neck(self._encode_image(image.flatten(0, 1)))
        f.views = ViewGeometry(ego2img, focal_length(ego2img), (h, w))
        f.bev = cast(nn.Module, self.bev_encoder)(f.levels, f.views)
        return f

    @contextmanager
    def _noise_free(self) -> Iterator[None]:
        """Eval mode for all but the fusion and the tasks: no dropout, as when the detector is used,
        and no batch norm statistics, which the current frame already updates."""
        parts = (self.encoders, self.neck, cast(nn.Module, self.bev_encoder))
        modes = [(m, m.training) for part in parts for m in part.modules()]
        for module, _ in modes:
            module.training = False
        try:
            yield
        finally:
            for module, mode in modes:
                module.training = mode

    def _fuse(
        self, bev: Tensor, earlier: Tensor, ego2img: Tensor, inputs: Mapping[str, Tensor]
    ) -> Tensor:
        """``earlier`` ``[B*K,N,3,H,W]`` and ``ego2img`` ``[B*K,N,4,4]``: the history frames."""
        for key in (EGO_MOTION, HISTORY_VALID):
            if key not in inputs:
                raise MissingModalityError("temporal", key, _present(inputs))
        b = bev.shape[0]
        k = earlier.shape[0] // b
        if k != self.history:
            raise ValueError(
                f"model.temporal was built for {self.history} earlier frames, but the images have "
                f"{k}; data.history must be the same as in training"
            )
        with torch.no_grad(), self._noise_free():
            frames = self._frame_features(earlier, ego2img)
        maps = cast(Tensor, frames.bev)
        history = maps.view(b, k, *maps.shape[1:])
        fused: Tensor = cast(nn.Module, self.temporal)(
            bev, history, inputs[EGO_MOTION], inputs[HISTORY_VALID]
        )
        return fused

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


def _build_temporal(model_cfg: Mapping[str, Any], bev_encoder: Any) -> tuple[nn.Module | None, int]:
    """The fusion and its number of earlier frames. Without any, there is nothing to fuse."""
    cfg = model_cfg.get("temporal")
    if cfg is None or not cfg.get("history"):
        return None, 0
    path = "model.temporal"
    if bev_encoder is None:
        raise ConfigError(f"{path} fuses BEV maps, so it needs model.bev_encoder, which is not set")
    temporal: nn.Module = build(
        "temporal",
        cfg,
        path=path,
        in_channels=bev_encoder.out_channels,
        pc_range=tuple(bev_encoder.pc_range),
    )
    check_contract(temporal, TEMPORAL, path=path, name=cfg["name"])
    return temporal, len(cfg["history"])


def _task_inputs(
    key: str,
    cfg: Mapping[str, Any],
    neck: Any,
    neck_name: str,
    bev_encoder: nn.Module | None,
    temporal: nn.Module | None,
) -> dict[str, Any]:
    """The sizes that a task is built with."""
    path = f"tasks.{key}"
    # build() reports a missing name.
    task = REGISTRY.get("task", str(cfg["name"]), path=path) if "name" in cfg else None
    reads_bev, reads_levels = (getattr(task, k, False) for k in ("reads_bev", "reads_levels"))
    if (reads_bev or reads_levels) and bev_encoder is None:  # only it takes several cameras
        raise ConfigError(f"{path}: '{cfg['name']}' needs model.bev_encoder, which is not set")
    if reads_levels:
        check_contract(neck, MULTILEVEL_NECK, path="model.neck", name=neck_name)
        return {"in_channels": neck.out_channels, "level_strides": tuple(neck.level_strides)}
    if not reads_bev:
        channels = {"dense_channels": neck.out_channels, "summary_channels": neck.summary_channels}
        return dict(channels)
    bev: Any = bev_encoder
    last: Any = temporal or bev_encoder
    return {
        "in_channels": last.out_channels,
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
    temporal, history = _build_temporal(model_cfg, bev_encoder)
    tasks: dict[str, Task] = {}
    for key, tcfg in tasks_cfg.items():
        neck_name = model_cfg["neck"]["name"]
        inputs = _task_inputs(key, tcfg, neck, neck_name, bev_encoder, temporal)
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
    return OmniModel(
        nn.ModuleDict(encoders),
        neck,
        fusion,
        nn.ModuleDict(tasks),
        bev_encoder,
        temporal,
        history,
    )
