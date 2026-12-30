import os
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.integration
ROOT = Path(__file__).parents[2]


def _tool(folder: Path, name: str, body: str) -> None:
    folder.mkdir(exist_ok=True)
    path = folder / name
    path.write_text(f"#!/bin/bash\n{body}\n")
    path.chmod(0o755)


def _run(tmp_path: Path, *args: str, **env: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603 - fixed script from this repo
        ["/bin/bash", str(ROOT / "scripts" / "cloud_gpu_run.sh"), *args],
        capture_output=True,
        text=True,
        env={"PATH": f"{tmp_path / 'bin'}:/usr/bin:/bin", "HOME": os.environ["HOME"], **env},
        timeout=30,
    )


def test_cloud_script_lists_everything_that_is_missing(tmp_path: Path) -> None:
    _tool(tmp_path / "bin", "nvidia-smi", "echo 570.86.15")
    out = _run(tmp_path, NUSCENES_ROOT=str(tmp_path / "none"))
    assert out.returncode != 0
    for part in ("uv is missing", "570.86.15 is too old", "HF_TOKEN", "download_nuscenes_mini.sh"):
        assert part in out.stderr


def test_cloud_script_runs_the_poc_on_cuda(tmp_path: Path, fake_nuscenes: Path) -> None:
    calls = tmp_path / "calls"
    _tool(tmp_path / "bin", "nvidia-smi", "echo 580.65.06")
    _tool(tmp_path / "bin", "uv", "exit 0")
    _tool(tmp_path / "bin", "make", f'echo "$TORCH $*" >> {calls}')
    args = ("~teachers.dinov3", "~tasks.distill_dinov3", "trainer.max_epochs=1")  # needs no token
    out = _run(tmp_path, *args, NUSCENES_ROOT=str(fake_nuscenes))
    assert out.returncode == 0, out.stderr
    assert calls.read_text().splitlines() == [
        "cu132 setup",
        f"cu132 train-poc ARGS=trainer=cuda {' '.join(args)}",
    ]
