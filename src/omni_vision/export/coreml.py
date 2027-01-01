"""CoreML export through ``torch.export`` (macOS only), checked by running it (AC8.2)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from omni_vision.core.types import IMAGE
from omni_vision.export.wrapper import ExportWrapper, Parity, check_parity

# fp16 rounding error grows with the size of the outputs, so its limit is relative (D15).
FP16_RTOL = 0.02
FP32_ATOL = 1e-2


def export_coreml(
    wrapper: ExportWrapper, image: Tensor, path: Path, *, fp16: bool
) -> dict[str, Parity]:
    import coremltools as ct  # optional extra `export`, macOS only

    ref = wrapper.reference(image)  # first: it names the outputs, which tracing does not keep
    program = torch.export.export(wrapper, (image,)).run_decompositions({})
    model = ct.convert(
        program,
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16 if fp16 else ct.precision.FLOAT32,
        minimum_deployment_target=ct.target.macOS14,
        # Without a dtype, fp16 conversion would also change the type of the input.
        inputs=[ct.TensorType(name=IMAGE, shape=image.shape, dtype=np.float32)],
        # CoreML names must be identifiers, so `<task>.dense` becomes `<task>_dense`.
        outputs=[ct.TensorType(name=n.replace(".", "_")) for n in wrapper.output_names],
    )
    model.save(str(path))
    raw = model.predict({IMAGE: image.numpy()})
    got = {n: raw[n.replace(".", "_")] for n in wrapper.output_names}
    if fp16:
        return check_parity(ref, got, relative=FP16_RTOL)
    return check_parity(ref, got, absolute=FP32_ATOL)
