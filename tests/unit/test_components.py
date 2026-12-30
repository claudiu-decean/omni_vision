import subprocess
import sys


def test_components_module_registers_every_builtin() -> None:
    # Fresh interpreter: importing omni_vision.components alone makes every built-in buildable.
    code = (
        "from omni_vision.components import available, build\n"
        "assert build('teacher', {'name': 'tiny_vit', 'embed_dim': 8}).embed_dim == 8\n"
        "for g, n in [('dataset', 'synthetic'), ('modality', 'timm_image'),\n"
        "             ('modality', 'dummy_lidar'), ('neck', 'fpn_lite'), ('fusion', 'sum'),\n"
        "             ('task', 'distill_feature'), ('loss', 'fixed'), ('loss', 'uncertainty')]:\n"
        "    assert n in available(g), (g, n)\n"
    )
    proc = subprocess.run(  # noqa: S603 - fixed argv
        [sys.executable, "-c", code], capture_output=True, text=True, check=False, timeout=120
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
