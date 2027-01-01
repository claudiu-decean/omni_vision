# Add or swap a component

Every part of the model is chosen by `name` in YAML, so a new one needs no change to the code that
uses it. This adds a BEV encoder; the other groups work the same way.

1. **Write the module** and register it. Any `nn.Module` with the attributes of the contract works;
   the base class is optional, but checks them for you. Type annotations are left out here, but
   `make typecheck` needs them.
   ```python
   # src/omni_vision/models/bev/my_encoder.py
   from omni_vision.core.registry import register
   from omni_vision.models.bev.base import BevEncoder

   @register("bev_encoder", "my_encoder")
   class MyEncoder(BevEncoder):
       def __init__(self, in_channels, level_strides, out_channels=256,
                    bev_size=(50, 50), pc_range=(-51.2, -51.2, -3.0, 51.2, 51.2, 5.0), depth=2):
           super().__init__(out_channels, bev_size, pc_range)
           ...
       def forward(self, levels, views):  # -> [B, out_channels, Hb, Wb]
           ...
   ```
2. **Make it known:** add the class to `BUILTINS` in `src/omni_vision/components.py`.
3. **Add a config** `configs/model/bev_encoder/my_encoder.yaml` with `name: my_encoder` and its
   settings. `in_channels` and `level_strides` come from the neck, so leave them out.
4. **Add a case** to `CASES` in `tests/contracts/test_components.py`. The shared tests then run on
   your component, and fail for a registered component without a case. They also check what it does:
   a BEV cell must depend most on the camera that sees it, for example.
5. **Use it:** `make train ARGS="experiment=bevformer_v2 model/bev_encoder=my_encoder"`.

## It must export
Every neck, BEV encoder, temporal fusion and head must export to ONNX and CoreML
([ADR-0007](adr/0007-components-must-be-exportable.md)). The tests in
`tests/contracts/test_components.py` export each one, and `tests/integration/test_export.py`
exports the model of every file in `configs/experiment/`.

- Do not turn a tensor value into a Python number with `int()`: the export fixes it. For a size that
  depends on the data, use `torch.sym_max(1, x.item())`.
- Do not use a stable sort. Make the keys unequal instead.
- CoreML allows at most 5 dimensions, and needs sizes that do not depend on the data: a BEV encoder
  must give them when `static_shapes` is true.
- Apply an attention's softmax to 3 dimensions. With 4, CoreML gave wrong values on the CPU.
- The CoreML tests run only on macOS, and CI runs on Linux: run `make test` on a Mac too.

A module that lacks an attribute stops the run while the model is built. The error names the config
key and the attribute.

| Group | Config key | Contract |
|---|---|---|
| `modality` (image encoder) | `model.encoders.image` | `IMAGE_ENCODER` in `core/contracts.py` |
| `neck` | `model.neck` | `NECK`; `MULTILEVEL_NECK` for a detector |
| `bev_encoder` | `model.bev_encoder` | `BEV_ENCODER`, `models/bev/base.py` |
| `temporal` | `model.temporal` | `TEMPORAL`, `models/bev/temporal.py` |
| `head`, `matcher`, `metric` | `tasks.detect_3d.*` | the shared tests, `models/detection/`, `metrics/` |
| `task` | `tasks.<name>` | `tasks/base.py` |
| `dataset` | `data` | `core/types.py` (`Batch`) |
