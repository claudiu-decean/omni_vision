"""Cache teacher features: ``python -m omni_vision.cli.cache_teachers [overrides]
teacher_provider.cache_dir=<dir>``.

Takes the same config as training. Then train with ``teacher_provider.mode=offline``,
the same ``cache_dir`` and ``data.augment=false``.
"""

from __future__ import annotations

from pathlib import Path

import hydra
import torch
from omegaconf import DictConfig

from omni_vision.cache.writer import write_cache
from omni_vision.cli.train import resolve_run_config
from omni_vision.config import CONFIG_DIR
from omni_vision.core.errors import ConfigError


def cache_teachers(cfg: DictConfig, shard_size: int = 256) -> Path:
    plain, device = resolve_run_config(cfg)
    cache_dir = plain["teacher_provider"]["cache_dir"]
    if not cache_dir:
        raise ConfigError("set teacher_provider.cache_dir to the folder to write")
    return write_cache(plain, Path(cache_dir), torch.device(device.accelerator), shard_size)


@hydra.main(config_path=str(CONFIG_DIR), config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:  # pragma: no cover - thin entry point
    cache_teachers(cfg)


if __name__ == "__main__":  # pragma: no cover
    main()
