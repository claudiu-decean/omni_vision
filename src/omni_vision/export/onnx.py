"""ONNX export through ``torch.export``, checked with onnxruntime (AC8.1)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import torch
from torch import Tensor

from omni_vision.export.wrapper import ExportWrapper, Parity, check_parity

OPSET = 18
ATOL = 1e-3


def export_onnx(
    wrapper: ExportWrapper, examples: Sequence[Mapping[str, Tensor]], path: Path
) -> dict[str, Parity]:
    """Trace with the first of ``examples`` (inputs by name) and compare the file on all of them.

    Returns the largest error of each output.
    """
    import onnxruntime as ort  # optional extra `export`

    names = wrapper.input_names
    references = [wrapper.reference(*(example[n] for n in names)) for example in examples]
    with torch.no_grad():
        program = torch.export.export(wrapper, tuple(examples[0][n] for n in names))
        torch.onnx.export(
            program,
            (),
            path,
            dynamo=True,
            opset_version=OPSET,
            input_names=names,
            output_names=wrapper.output_names,
            external_data=False,  # one self-contained file
            verbose=False,
        )
    session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    worst: dict[str, Parity] = {}
    for example, reference in zip(examples, references, strict=True):
        feed = {n: example[n].numpy() for n in names}  # fails if the file lost an input
        outputs = session.run(wrapper.output_names, feed)
        got = dict(zip(wrapper.output_names, outputs, strict=True))
        parity = check_parity(reference, got, absolute=ATOL, angles=wrapper.angles)
        for name, p in parity.items():
            if name not in worst or p.absolute > worst[name].absolute:
                worst[name] = p
    return worst
