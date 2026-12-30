import os
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.integration
SCRIPT = Path(__file__).parents[2] / "scripts" / "download_nuscenes_mini.sh"


def _run(tmp_path: Path, **env: str) -> subprocess.CompletedProcess[str]:
    base = {k: v for k, v in os.environ.items() if k != "NUSCENES_MINI_URL"}
    return subprocess.run(  # noqa: S603 - fixed script from this repo
        ["/bin/bash", str(SCRIPT), str(tmp_path / "nuscenes")],
        capture_output=True,
        text=True,
        env={**base, **env},
        timeout=30,
    )


def test_download_script_without_creds_exits_nonzero_with_instructions(  # TC36
    tmp_path: Path,
) -> None:
    out = _run(tmp_path)
    assert out.returncode != 0
    for part in ("https://www.nuscenes.org/nuscenes#download", "v1.0-mini.tgz", "tar -xzf"):
        assert part in out.stderr
    assert not (tmp_path / "nuscenes").exists()


def test_download_script_refuses_plain_http(tmp_path: Path) -> None:
    out = _run(tmp_path, NUSCENES_MINI_URL="http://example.invalid/v1.0-mini.tgz")
    assert out.returncode != 0
    assert "https" in out.stderr
    assert not (tmp_path / "nuscenes").exists()
