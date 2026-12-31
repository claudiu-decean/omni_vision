"""Remove secrets from a config before it reaches a tracker or a checkpoint (NFR security)."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

MASK = "***"
_SENSITIVE = r"token|key|secret|passw|pwd|credential|auth(?!or)"
_SECRET_KEY = re.compile(_SENSITIVE, re.IGNORECASE)
_URL_CREDENTIALS = re.compile(r"(\w+://)[^/\s]+@")  # up to the last @
_URL_SECRET = re.compile(rf"([?&][^=&\s]*(?:{_SENSITIVE})[^=&\s]*=)[^&\s]+", re.IGNORECASE)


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
        return _URL_SECRET.sub(rf"\1{MASK}", _URL_CREDENTIALS.sub(rf"\1{MASK}@", cfg))
    return cfg
