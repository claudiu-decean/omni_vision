"""Train in stages: ``python -m omni_vision.cli.pipeline pipeline=<name> [key=value ...]``.

Each stage is a normal training run in ``<run dir>/<stage>``. The whole plan is checked before
the first stage starts. ``resume=<run dir>`` continues a pipeline that was stopped or failed.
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

from omni_vision.config import CONFIG_DIR, compose
from omni_vision.core.errors import OmniVisionError
from omni_vision.pipeline.plan import load_plan
from omni_vision.pipeline.runner import run_pipeline, run_stage
from omni_vision.pipeline.state import PipelineState, lock, pipeline_folder
from omni_vision.training.loggers import PIPELINE_ID

log = logging.getLogger("omni_vision.pipeline")

# Ctrl-C, kill, closed terminal, Ctrl-\
STOP_SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP, signal.SIGQUIT)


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
    out_dir = Path(HydraConfig.get().runtime.output_dir).resolve()
    resume = cfg.get("resume")
    handle_stop_signals()
    env = dict(os.environ)  # checking the plan builds trainers, which can change it
    try:
        if resume:
            out_dir = pipeline_folder(resume)
        with lock(out_dir) as held:
            state = PipelineState.load(out_dir) if resume else PipelineState(out_dir)
            state.overrides.extend(HydraConfig.get().overrides.task)
            stages = load_plan(compose(state.overrides, "pipeline") if resume else cfg)
            run = partial(run_stage, env={**env, PIPELINE_ID: state.id}, keep_open=(held,))
            for name, ckpt in run_pipeline(stages, out_dir, run, state).items():
                log.info("%s: %s", name, ckpt)
    except OmniVisionError as err:
        log.error("%s", err)
        sys.exit(1)


if __name__ == "__main__":  # pragma: no cover
    main()
