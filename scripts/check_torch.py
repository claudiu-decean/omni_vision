"""Fail if the installed torch build does not match the selected TORCH variant (Linux only).

On macOS the PyPI wheel (with MPS) is used for every variant, so there is nothing to check.
"""

from __future__ import annotations

import sys

import torch

EXPECTED_SUFFIX = {"cpu": "+cpu", "cu132": "+cu132"}


def main(variant: str) -> int:
    if not sys.platform.startswith("linux"):
        print(f"torch {torch.__version__} ({sys.platform}): variant check skipped")
        return 0
    suffix = EXPECTED_SUFFIX.get(variant)
    if suffix is None:
        print(f"unknown TORCH variant {variant!r}; expected one of {sorted(EXPECTED_SUFFIX)}")
        return 2
    if not torch.__version__.endswith(suffix):
        print(f"torch {torch.__version__} does not match TORCH={variant} (expected *{suffix}).")
        print(f"Run `make setup TORCH={variant}` and use `uv run --extra {variant}`.")
        return 1
    print(f"torch {torch.__version__} matches TORCH={variant}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1] if len(sys.argv) > 1 else "cpu"))
