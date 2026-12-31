"""Remove secrets from a config before it reaches a tracker or a checkpoint (NFR security)."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

MASK = "***"
_SECRET_KEY = re.compile(r"token|key|secret|password", re.IGNORECASE)
_SECRET_IN_TEXT = re.compile(
    r"""(\w*(?:token|key|secret|password)\w*['"]?\s*:\s*)('[^']*'|"[^"]*"|[^,}\]]+)""",
    re.IGNORECASE,
)
_URL_CREDENTIALS = re.compile(r"(\w+://)[^/@\s]+@")


def redact(cfg: Any) -> Any:
    """A copy of ``cfg`` with secret-looking keys masked and credentials removed from URLs."""
    if isinstance(cfg, Mapping):
        return {
            k: MASK if v is not None and _SECRET_KEY.search(str(k)) else redact(v)
            for k, v in cfg.items()
        }
    if isinstance(cfg, (list, tuple)):
        return [redact(v) for v in cfg]
    if isinstance(cfg, str):
        return _URL_CREDENTIALS.sub(rf"\1{MASK}@", cfg)
    return cfg


def redact_override(text: str) -> str:
    """A Hydra override (``key=value``), or any other argument, without its secrets."""
    key, separator, _ = text.partition("=")
    if separator and _SECRET_KEY.search(key):
        return f"{key}={MASK}"
    return str(redact(_SECRET_IN_TEXT.sub(rf"\1{MASK}", text)))
