"""ONNX export through ``torch.export``, checked with onnxruntime (AC8.1)."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import Tensor

from omni_vision.core.types import IMAGE
from omni_vision.export.wrapper import ExportWrapper, Parity, check_parity

OPSET = 18
ATOL = 1e-3


def export_onnx(wrapper: ExportWrapper, image: Tensor, path: Path) -> dict[str, Parity]:
    import onnxruntime as ort  # optional extra `export`

    program = torch.export.export(wrapper, (image,))
    torch.onnx.export(
        program,
        (),
        path,
        dynamo=True,
        opset_version=OPSET,
        input_names=[IMAGE],
        output_names=wrapper.output_names,
        external_data=False,  # one self-contained file
        verbose=False,
    )
    session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    outputs = session.run(wrapper.output_names, {IMAGE: image.numpy()})
    got = dict(zip(wrapper.output_names, outputs, strict=True))
    return check_parity(wrapper.reference(image), got, absolute=ATOL)
