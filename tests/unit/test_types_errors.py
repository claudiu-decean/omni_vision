import pytest
import torch

from omni_vision.core.errors import MissingModalityError, UnknownComponentError
from omni_vision.core.types import Features, teacher_key


def test_teacher_key_formats_and_validates() -> None:
    assert teacher_key("dinov3", "dense") == "teacher/dinov3/dense"
    with pytest.raises(ValueError, match="summary"):
        teacher_key("dinov3", "logits")


def test_features_defaults_empty_pyramid() -> None:
    f = Features(dense=torch.zeros(1, 4, 2, 2), summary=torch.zeros(1, 4))
    assert f.pyramid == []


def test_missing_modality_message_names_task_and_modality() -> None:
    err = MissingModalityError("distill_dinov3", "lidar", ["image", "meta"])
    assert str(err) == (
        "task 'distill_dinov3' requires modality 'lidar', but the batch only has: image, meta"
    )


def test_unknown_component_is_key_error_with_readable_str() -> None:
    err = UnknownComponentError("task", "foo", [])
    assert isinstance(err, KeyError)
    assert str(err) == "unknown task component 'foo'. Available: <none registered>"


@pytest.mark.parametrize(
    "err",
    [
        UnknownComponentError("task", "foo", ["a"], path="tasks.x"),
        UnknownComponentError("nope", "", ["task"], group_known=False),
        MissingModalityError("distill_dinov3", "lidar", ["image"]),
    ],
)
def test_errors_survive_pickle(err: Exception) -> None:
    import pickle

    clone = pickle.loads(pickle.dumps(err))  # noqa: S301 - round-trip of our own object
    assert type(clone) is type(err)
    assert str(clone) == str(err)
