"""Remove secrets from a config before it reaches a tracker or a checkpoint (NFR security)."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

MASK = "***"
_SENSITIVE = r"token|key|secret|passw|pwd|credential|auth(?!or)"
_SECRET_KEY = re.compile(_SENSITIVE, re.IGNORECASE)
# A number under another sensitive name is a setting, such as num_tokens or key_dim.
_SECRET_NUMBER = re.compile(
    r"(token|key)$|(api|access|private)_?(key|token)|token_?(id|value)"
    r"|secret|passw|pwd|credential|auth(?!or)",
    re.IGNORECASE,
)
_URL_CREDENTIALS = re.compile(r"(\w+://)[^/\s]+@")  # up to the last @
_URL_SECRET = re.compile(rf"([?&][^=&\s]*(?:{_SENSITIVE})[^=&\s]*=)[^&\s]+", re.IGNORECASE)


def _is_secret(key: str, value: Any) -> bool:
    if value is None or not _SECRET_KEY.search(key):
        return False
    values = value if isinstance(value, (list, tuple)) else [value]
    numbers = all(isinstance(v, (int, float)) for v in values)
    return not numbers or _SECRET_NUMBER.search(key) is not None


def redact(cfg: Any) -> Any:
    """A copy of ``cfg`` with secret-looking keys masked and credentials removed from URLs."""
    if isinstance(cfg, Mapping):
        return {k: MASK if _is_secret(str(k), v) else redact(v) for k, v in cfg.items()}
    if isinstance(cfg, (list, tuple)):
        return [redact(v) for v in cfg]
    if isinstance(cfg, str):
        return _URL_SECRET.sub(rf"\1{MASK}", _URL_CREDENTIALS.sub(rf"\1{MASK}@", cfg))
    return cfg
