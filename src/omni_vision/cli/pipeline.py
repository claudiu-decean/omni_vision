"""Train in stages: ``python -m omni_vision.cli.pipeline pipeline=<name> [key=value ...]``.

Each stage is a normal training run in ``<run dir>/<stage>``. The whole plan is checked before
the first stage starts.
"""

from __future__ import annotations

import logging
import os
import signal
import sys
from functools import partial
from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig

from omni_vision.config import CONFIG_DIR
from omni_vision.core.errors import OmniVisionError
from omni_vision.pipeline.plan import load_plan
from omni_vision.pipeline.runner import run_pipeline, run_stage

log = logging.getLogger("omni_vision.pipeline")

STOP_SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)  # Ctrl-C, kill, closed terminal


def handle_stop_signals() -> None:
    """Exit on the first stop signal, which also stops the stage that is training.

    Later ones are ignored, so that they cannot interrupt stopping the stage; that takes
    a limited time.
    """

    def stop(number: int, _: object) -> None:
        for each in STOP_SIGNALS:
            signal.signal(each, signal.SIG_IGN)
        sys.exit(128 + number)

    for number in STOP_SIGNALS:
        if signal.getsignal(number) != signal.SIG_IGN:  # such as SIGHUP under nohup
            signal.signal(number, stop)


@hydra.main(config_path=str(CONFIG_DIR), config_name="pipeline", version_base="1.3")
def main(cfg: DictConfig) -> None:
    out_dir = Path(HydraConfig.get().runtime.output_dir)
    handle_stop_signals()
    env = dict(os.environ)  # checking the plan builds trainers, which can change it
    try:
        stages = load_plan(cfg)
        for name, ckpt in run_pipeline(stages, out_dir, partial(run_stage, env=env)).items():
            log.info("%s: %s", name, ckpt)
    except OmniVisionError as err:
        log.error("%s", err)
        sys.exit(1)


if __name__ == "__main__":  # pragma: no cover
    main()
