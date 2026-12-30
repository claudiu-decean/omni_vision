"""Shared loading and pre-processing for Hugging Face teachers."""

from __future__ import annotations

from typing import Any

import torch
from huggingface_hub.errors import (
    GatedRepoError,
    LocalEntryNotFoundError,
    OfflineModeIsEnabled,
    RepositoryNotFoundError,
)
from torch import Tensor

from omni_vision.core.errors import TeacherAccessError

# Hugging Face reports a private or gated repo as "not found" when the token has no access.
_ACCESS_ERRORS = (
    GatedRepoError,
    RepositoryNotFoundError,
    LocalEntryNotFoundError,
    OfflineModeIsEnabled,
)


def _access_cause(err: BaseException | None) -> BaseException | None:
    """The access error behind ``err``: transformers wraps it in a plain ``OSError``."""
    while err is not None:
        if isinstance(err, _ACCESS_ERRORS):
            return err
        err = err.__cause__ or err.__context__
    return None


def load_hf(cls: Any, model_id: str, revision: str, **kwargs: Any) -> Any:
    """``cls.from_pretrained`` at a pinned revision, never running code from the repo.

    Access problems become a :class:`TeacherAccessError` that says how to fix them (AC10.3);
    any other error is left as it is.
    """
    try:
        return cls.from_pretrained(model_id, revision=revision, trust_remote_code=False, **kwargs)
    except OSError as err:
        cause = _access_cause(err)
        if cause is None:
            raise
        raise TeacherAccessError(
            f"cannot load teacher '{model_id}' ({type(cause).__name__}). If the model is gated, "
            f"accept its licence at https://huggingface.co/{model_id}, then run "
            "`export HF_TOKEN=<your token>`. If this machine is offline, download the model "
            "first while online."
        ) from err


def normalize(image01: Tensor, mean: tuple[float, ...], std: tuple[float, ...]) -> Tensor:
    """Normalize RGB in [0, 1] with per-channel statistics."""
    m = torch.tensor(mean, device=image01.device, dtype=image01.dtype).view(1, 3, 1, 1)
    s = torch.tensor(std, device=image01.device, dtype=image01.dtype).view(1, 3, 1, 1)
    return (image01 - m) / s


def to_grid(tokens: Tensor, image: Tensor, patch_size: int) -> Tensor:
    """Row-major patch tokens ``[B, h*w, D]`` -> ``[B, D, h, w]``."""
    h, w = image.shape[-2] // patch_size, image.shape[-1] // patch_size
    return tokens.transpose(1, 2).reshape(tokens.shape[0], tokens.shape[2], h, w)
