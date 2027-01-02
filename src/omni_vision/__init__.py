"""omni-vision: configurable multi-modal, multi-task vision module."""

from importlib.metadata import PackageNotFoundError, version

__all__ = ["__version__"]

try:
    __version__ = version("omni-vision")
except PackageNotFoundError:  # pragma: no cover - only when run from a raw checkout
    __version__ = "0.5.0"
