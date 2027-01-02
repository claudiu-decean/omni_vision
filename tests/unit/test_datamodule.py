import pytest
import torch

from omni_vision.core.errors import ConfigError
from omni_vision.data.datamodule import OmniDataModule, collate
from omni_vision.data.synthetic import SyntheticDataset

CFG = {
    "name": "synthetic",
    "num_train": 6,
    "num_val": 3,
    "image_size": [64, 96],
    "augment": False,
    "batch_size": 4,
    "num_workers": 0,
}


def test_synthetic_dataset_contract_and_determinism() -> None:
    ds = SyntheticDataset(split="train", num_train=6, num_val=3, image_size=(64, 96))
    assert len(ds) == 6
    s = ds[2]
    assert s["image"].shape == (3, 64, 96)
    assert s["image"].dtype == torch.float32
    assert 0.0 <= s["image"].min().item() <= s["image"].max().item() <= 1.0
    assert s["meta"] == {"sample_token": "synthetic-train-2", "camera": "CAM_SYNTHETIC"}
    assert torch.equal(ds[2]["image"], s["image"])
    val = SyntheticDataset(split="val", num_train=6, num_val=3, image_size=(64, 96))
    assert len(val) == 3
    assert not torch.equal(val[0]["image"], ds[0]["image"])


def test_synthetic_dataset_optional_lidar_and_bad_split() -> None:
    ds = SyntheticDataset(split="val", num_val=1, image_size=(64, 64), lidar_channels=5)
    assert ds[0]["lidar"].shape == (5, 4, 4)
    with pytest.raises(ValueError, match="split"):
        SyntheticDataset(split="test")


def test_collate_stacks_tensors_and_lists_meta() -> None:
    batch = collate([{"image": torch.zeros(3, 2, 2), "meta": {"i": i}} for i in range(3)])
    assert batch["image"].shape == (3, 3, 2, 2)
    assert batch["meta"] == [{"i": 0}, {"i": 1}, {"i": 2}]


def test_datamodule_builds_loaders_from_config() -> None:
    dm = OmniDataModule(CFG, seed=0)
    dm.setup("fit")
    train = list(dm.train_dataloader())
    assert [b["image"].shape[0] for b in train] == [4, 2]
    assert len(list(dm.val_dataloader())) == 1
    assert dm.batch_size == 4


def test_datamodule_batch_size_override() -> None:
    dm = OmniDataModule(CFG, batch_size=2)
    dm.setup("fit")
    assert len(list(dm.train_dataloader())) == 3


def test_datamodule_rejects_bad_config() -> None:
    with pytest.raises(ConfigError, match="batch_size"):
        OmniDataModule({**CFG, "batch_size": 0})
    with pytest.raises(ConfigError, match="val_batch_size"):
        OmniDataModule({**CFG, "val_batch_size": 0})


def test_datamodule_val_batch_size() -> None:
    dm_default = OmniDataModule(CFG, seed=0)
    assert dm_default.val_batch_size == 4

    dm = OmniDataModule({**CFG, "val_batch_size": 2}, seed=0)
    dm.setup("fit")
    assert dm.batch_size == 4
    assert dm.val_batch_size == 2
    assert [b["image"].shape[0] for b in dm.val_dataloader()] == [2, 1]

    dm_override = OmniDataModule({**CFG, "val_batch_size": 8}, batch_size=2, seed=0)
    assert dm_override.batch_size == 2
    assert dm_override.val_batch_size == 2


def test_collate_keeps_box_lists_of_different_lengths() -> None:
    samples = [{"boxes_3d": torch.zeros(n, 9), "labels_3d": torch.zeros(n)} for n in (2, 0)]
    batch = collate(samples)
    assert [len(b) for b in batch["boxes_3d"]] == [2, 0]
    assert [len(b) for b in batch["labels_3d"]] == [2, 0]
