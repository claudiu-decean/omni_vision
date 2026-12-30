"""Train: ``python -m omni_vision.cli.train [experiment=poc_distill] [key=value ...]``.

Hydra writes the resolved config and the overrides to ``<run dir>/.hydra`` (AC1.3);
checkpoints go to ``<run dir>/checkpoints``.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import hydra
import lightning as pl
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from omni_vision.config import CONFIG_DIR, validate
from omni_vision.data.datamodule import OmniDataModule
from omni_vision.training.module import OmniLightningModule
from omni_vision.training.trainer import build_trainer


def train(
    cfg: DictConfig, out_dir: Path, callbacks: Sequence[pl.Callback] = ()
) -> tuple[OmniLightningModule, pl.Trainer]:
    validate(cfg)
    plain: dict[str, Any] = OmegaConf.to_container(cfg, resolve=True)  # type: ignore[assignment]
    trainer = build_trainer(plain["trainer"], plain["logger"], out_dir, callbacks)
    pl.seed_everything(int(plain["seed"]), workers=True, verbose=False)
    module = OmniLightningModule(plain)
    trainer.fit(module, datamodule=OmniDataModule(plain["data"], seed=int(plain["seed"])))
    return module, trainer


@hydra.main(config_path=str(CONFIG_DIR), config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:  # pragma: no cover - run in a subprocess by TC6
    train(cfg, Path(HydraConfig.get().runtime.output_dir))


if __name__ == "__main__":  # pragma: no cover
    main()
