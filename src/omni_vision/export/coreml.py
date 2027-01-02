"""CoreML export through ``torch.export`` (macOS only), checked by running it (AC8.2)."""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from omni_vision.export.wrapper import Array, ExportWrapper, Parity, check_parity, keep_worst

# fp16 rounding error grows with the size of the outputs, so its limit is relative (D15).
FP16_RTOL = 0.02
FP32_ATOL = 1e-2  # of a student
DETECTOR_ATOL = 1e-3  # boxes are in meters
# A detector is checked on both, because each has faults that the other does not show (ADR-0007).
UNITS = ("CPU_ONLY", "ALL")


def _register_operations() -> None:
    """Name operations that coremltools has under another name."""
    from coremltools.converters.mil import register_torch_op
    from coremltools.converters.mil.frontend.torch import ops

    # override: `where` itself is registered already, and this may run more than once
    register_torch_op(torch_alias=["where.scalarother"], override=True)(ops.where)


def _addcmul(self: Tensor, tensor1: Tensor, tensor2: Tensor, *, value: int | float = 1) -> Tensor:
    # coremltools does not translate aten.addcmul (used by ConvNeXt V2 GlobalResponseNorm).
    return self + value * (tensor1 * tensor2)


def output_name(output: str) -> str:
    return output.replace(".", "_")  # CoreML names must be identifiers


def convert(
    module: nn.Module,
    example: Sequence[Tensor],
    input_names: Sequence[str],
    output_names: Sequence[str],
    path: Path,
    *,
    fp16: bool,
) -> None:
    """Trace ``module`` with ``example`` and save it as an ``.mlpackage``.

    A boolean input becomes ``int32`` there, 0 or 1: CoreML has no boolean inputs.
    """
    import coremltools as ct  # optional extra `export`, macOS only

    _register_operations()
    with torch.no_grad():
        decompositions = {torch.ops.aten.addcmul.default: _addcmul}
        program = torch.export.export(module, tuple(example)).run_decompositions(decompositions)
    for node in program.graph.nodes:  # the converter cannot register a name like `__and__`
        # Only of booleans: on integers it is bitwise, and should fail rather than be mapped.
        if node.target is torch.ops.aten.__and__.Tensor and node.meta["val"].dtype == torch.bool:
            node.target = torch.ops.aten.logical_and.default
    model = ct.convert(
        program,
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16 if fp16 else ct.precision.FLOAT32,
        minimum_deployment_target=ct.target.macOS14,
        # Without a dtype, fp16 conversion would also change the type of the inputs.
        inputs=[
            ct.TensorType(
                name=name, shape=x.shape, dtype=np.float32 if x.is_floating_point() else np.int32
            )
            for name, x in zip(input_names, example, strict=True)
        ],
        outputs=[ct.TensorType(name=output_name(n)) for n in output_names],
    )
    model.save(str(path))


def load(path: Path, units: str) -> Any:
    import coremltools as ct

    return ct.models.MLModel(str(path), compute_units=ct.ComputeUnit[units])


def predict(
    model: Any, inputs: Mapping[str, Tensor], output_names: Sequence[str]
) -> dict[str, Array]:
    """Outputs of a loaded model by their names here, from inputs by name."""
    feed = {
        name: x.numpy().astype(np.float32 if x.is_floating_point() else np.int32)
        for name, x in inputs.items()
    }
    raw = model.predict(feed)
    return {n: raw[output_name(n)] for n in output_names}


def export_coreml(
    wrapper: ExportWrapper, examples: Sequence[Mapping[str, Tensor]], path: Path, *, fp16: bool
) -> dict[str, Parity]:
    """Trace with the first of ``examples`` (inputs by name) and compare the file on all of them.

    A detector is compared on the CPU alone and on all compute units. Returns the largest errors.
    """
    names = wrapper.input_names
    references = [wrapper.reference(*(example[n] for n in names)) for example in examples]
    outputs = wrapper.output_names  # the references name them, which tracing does not keep
    absolute: float | None = DETECTOR_ATOL if wrapper.sample else FP32_ATOL
    relative, units = None, UNITS if wrapper.sample else UNITS[-1:]
    if fp16:
        absolute, relative = None, FP16_RTOL
    if wrapper.sample:
        wrapper = copy.deepcopy(wrapper)  # CoreML needs sizes that do not depend on the data
        wrapper.model.bev_encoder.static_shapes = True  # type: ignore[union-attr]
    convert(wrapper, [examples[0][n] for n in names], names, outputs, path, fp16=fp16)
    worst: dict[str, Parity] = {}
    for unit in units:
        model = load(path, unit)
        for example, reference in zip(examples, references, strict=True):
            got = predict(model, {n: example[n] for n in names}, outputs)
            keep_worst(
                worst,
                check_parity(
                    reference, got, absolute=absolute, relative=relative, angles=wrapper.angles
                ),
            )
    return worst
