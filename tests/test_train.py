import json
import math
import random
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

import compare as compare_module
import train as train_module
import utils as utils_module
from train import build_summary, resolve_run_dir, validate, validate_split, validate_train_args


@pytest.fixture
def valid_train_args():
    return Namespace(
        data_root="data/processed",
        model="unet",
        checkpoint_dir=None,
        output_dir=None,
        img_size=512,
        batch_size=8,
        epochs=100,
        lr=1e-4,
        patience=15,
        num_workers=4,
        seed=42,
    )


def test_unet_default_keeps_existing_paths():
    assert resolve_run_dir(None, "checkpoints", "unet") == Path("checkpoints")


def test_new_model_default_gets_a_private_path():
    assert resolve_run_dir(None, "checkpoints", "segformer_b0") == Path("checkpoints/segformer_b0")


def test_explicit_path_wins_for_any_model():
    assert resolve_run_dir("runs/custom", "checkpoints", "segformer_b0") == Path("runs/custom")


def test_validate_train_args_rejects_epochs_less_than_one(valid_train_args):
    valid_train_args.epochs = 0

    with pytest.raises(ValueError, match="epochs must be at least 1"):
        validate_train_args(valid_train_args)


def test_validate_train_args_rejects_negative_patience(valid_train_args):
    valid_train_args.patience = -1

    with pytest.raises(ValueError, match="patience must be non-negative"):
        validate_train_args(valid_train_args)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("batch_size", 0, "batch_size must be at least 1"),
        ("img_size", 0, "img_size must be at least 1"),
    ],
)
def test_validate_train_args_rejects_non_positive_dimensions(field, value, message, valid_train_args):
    setattr(valid_train_args, field, value)

    with pytest.raises(ValueError, match=message):
        validate_train_args(valid_train_args)


@pytest.mark.parametrize("lr", [0.0, -1e-4, float("inf"), float("-inf"), float("nan")])
def test_validate_train_args_rejects_non_finite_or_non_positive_learning_rate(lr, valid_train_args):
    valid_train_args.lr = lr

    with pytest.raises(ValueError, match="lr must be finite and greater than 0"):
        validate_train_args(valid_train_args)


def test_validate_train_args_rejects_negative_num_workers(valid_train_args):
    valid_train_args.num_workers = -1

    with pytest.raises(ValueError, match="num_workers must be non-negative"):
        validate_train_args(valid_train_args)


@pytest.mark.parametrize("field", ["epochs", "patience", "batch_size", "img_size", "num_workers"])
@pytest.mark.parametrize("value", [1.5, 512.0, True])
def test_validate_train_args_rejects_non_integer_fields(field, value, valid_train_args):
    setattr(valid_train_args, field, value)

    with pytest.raises(ValueError, match=f"{field} must be an integer"):
        validate_train_args(valid_train_args)


@pytest.mark.parametrize("seed", [1.5, True])
def test_validate_train_args_rejects_non_integer_seed(seed, valid_train_args):
    valid_train_args.seed = seed

    with pytest.raises(ValueError, match="seed must be an integer"):
        validate_train_args(valid_train_args)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("epochs", 1),
        ("batch_size", 1),
        ("img_size", 1),
        ("patience", 0),
        ("num_workers", 0),
    ],
)
def test_validate_train_args_accepts_integer_boundaries(field, value, valid_train_args):
    setattr(valid_train_args, field, value)
    validate_train_args(valid_train_args)


@pytest.mark.parametrize("seed", [0, 2**32 - 1])
def test_validate_train_args_accepts_numpy_seed_boundaries(seed, valid_train_args):
    valid_train_args.seed = seed
    validate_train_args(valid_train_args)


@pytest.mark.parametrize("seed", [-1, 2**32])
def test_validate_train_args_rejects_seed_outside_numpy_range(seed, valid_train_args):
    valid_train_args.seed = seed

    with pytest.raises(ValueError, match="seed"):
        validate_train_args(valid_train_args)


def test_validate_int_range_accepts_inclusive_boundaries():
    utils_module.validate_int_range(0, "value", 0, 10)
    utils_module.validate_int_range(10, "value", 0, 10)


@pytest.mark.parametrize("value", [True, 1.5, "1"])
def test_validate_int_range_rejects_non_integer_types(value):
    with pytest.raises(ValueError, match="value must be an integer"):
        utils_module.validate_int_range(value, "value", 0, 10)


def test_validate_real_range_accepts_inclusive_boundaries():
    utils_module.validate_real_range(0.0, "value", 0.0, 1.0)
    utils_module.validate_real_range(1.0, "value", 0.0, 1.0)


@pytest.mark.parametrize("value", [True, float("nan"), float("inf"), "0.5"])
def test_validate_real_range_rejects_non_finite_or_non_real_types(value):
    with pytest.raises(ValueError, match="value"):
        utils_module.validate_real_range(value, "value", 0.0, 1.0)


def test_train_rejects_empty_validation_split_before_loading_data(tmp_path, valid_train_args, monkeypatch):
    data_root = tmp_path / "data"
    data_root.mkdir()
    (data_root / "splits.json").write_text(json.dumps({"train": ["train-image"], "valid": []}))
    checkpoint_dir = tmp_path / "checkpoints"
    output_dir = tmp_path / "outputs"
    valid_train_args.data_root = str(data_root)
    valid_train_args.checkpoint_dir = str(checkpoint_dir)
    valid_train_args.output_dir = str(output_dir)
    valid_train_args.epochs = 1
    valid_train_args.num_workers = 0
    seed_calls = []
    monkeypatch.setattr(train_module, "seed_everything", seed_calls.append)

    with pytest.raises(ValueError, match="validation split must not be empty"):
        train_module.train(valid_train_args)

    assert seed_calls == []
    assert not (checkpoint_dir / "best.pt").exists()
    assert not (checkpoint_dir / "last.pt").exists()
    assert not (output_dir / "summary.json").exists()
    assert not (output_dir / "training_curves.png").exists()
    assert not checkpoint_dir.exists()
    assert not output_dir.exists()


def test_train_rejects_empty_train_split_before_loading_data(tmp_path, valid_train_args):
    data_root = tmp_path / "data"
    data_root.mkdir()
    (data_root / "splits.json").write_text(json.dumps({"train": [], "valid": ["valid-image"]}))
    checkpoint_dir = tmp_path / "checkpoints"
    output_dir = tmp_path / "outputs"
    valid_train_args.data_root = str(data_root)
    valid_train_args.checkpoint_dir = str(checkpoint_dir)
    valid_train_args.output_dir = str(output_dir)
    valid_train_args.epochs = 1
    valid_train_args.num_workers = 0

    with pytest.raises(ValueError, match="training split must not be empty"):
        train_module.train(valid_train_args)

    assert not checkpoint_dir.exists()
    assert not output_dir.exists()


@pytest.mark.parametrize(
    "splits",
    [
        [],
        {"train": ["train"]},
        {"valid": ["valid"]},
    ],
)
def test_train_rejects_invalid_split_structure_before_seeding_or_outputs(
    tmp_path, valid_train_args, monkeypatch, splits
):
    data_root = tmp_path / "data"
    data_root.mkdir()
    (data_root / "splits.json").write_text(json.dumps(splits))
    checkpoint_dir = tmp_path / "checkpoints"
    output_dir = tmp_path / "outputs"
    valid_train_args.data_root = str(data_root)
    valid_train_args.checkpoint_dir = str(checkpoint_dir)
    valid_train_args.output_dir = str(output_dir)
    seed_calls = []
    monkeypatch.setattr(train_module, "seed_everything", seed_calls.append)

    with pytest.raises(ValueError, match="split"):
        train_module.train(valid_train_args)

    assert seed_calls == []
    assert not checkpoint_dir.exists()
    assert not output_dir.exists()


@pytest.mark.parametrize("names", [("train",), {"train"}, "train"])
def test_validate_split_requires_lists(names):
    with pytest.raises(ValueError, match="list"):
        validate_split(names, ["valid"])


@pytest.mark.parametrize(
    "names",
    [
        ["train name"],
        ["folder/train"],
        ["train.jpg"],
        ["train", "train"],
    ],
)
def test_validate_split_rejects_invalid_dataset_names(names):
    with pytest.raises(ValueError):
        validate_split(names, ["valid"])


def test_validate_split_rejects_train_validation_overlap():
    with pytest.raises(ValueError, match="overlap"):
        validate_split(["same"], ["same"])


def test_compare_reuses_shared_dataset_name_validator(monkeypatch):
    calls = []

    def fake_validate_dataset_names(names, split_name):
        calls.append((names, split_name))
        return names

    monkeypatch.setattr(compare_module, "validate_dataset_names", fake_validate_dataset_names, raising=False)

    assert compare_module._validate_names(["sample"]) == ["sample"]
    assert calls == [(["sample"], "validation split")]


def test_train_rejects_overlap_before_seeding_or_output_creation(tmp_path, valid_train_args, monkeypatch):
    data_root = tmp_path / "data"
    data_root.mkdir()
    (data_root / "splits.json").write_text(json.dumps({"train": ["same"], "valid": ["same"]}))
    checkpoint_dir = tmp_path / "checkpoints"
    output_dir = tmp_path / "outputs"
    valid_train_args.data_root = str(data_root)
    valid_train_args.checkpoint_dir = str(checkpoint_dir)
    valid_train_args.output_dir = str(output_dir)
    seed_calls = []
    monkeypatch.setattr(train_module, "seed_everything", seed_calls.append)

    with pytest.raises(ValueError, match="overlap"):
        train_module.train(valid_train_args)

    assert seed_calls == []
    assert not checkpoint_dir.exists()
    assert not output_dir.exists()


def test_train_validates_data_files_before_seeding_or_outputs(tmp_path, valid_train_args, monkeypatch):
    data_root = tmp_path / "data"
    data_root.mkdir()
    (data_root / "splits.json").write_text(
        json.dumps({"train": ["train"], "valid": ["valid"]})
    )
    checkpoint_dir = tmp_path / "checkpoints"
    output_dir = tmp_path / "outputs"
    valid_train_args.data_root = str(data_root)
    valid_train_args.checkpoint_dir = str(checkpoint_dir)
    valid_train_args.output_dir = str(output_dir)
    seed_calls = []
    monkeypatch.setattr(train_module, "seed_everything", seed_calls.append)

    with pytest.raises(FileNotFoundError, match="not found"):
        train_module.train(valid_train_args)

    assert seed_calls == []
    assert not checkpoint_dir.exists()
    assert not output_dir.exists()


def test_validate_rejects_empty_loader():
    empty_dataset = TensorDataset(torch.empty((0, 1)), torch.empty((0, 1)))
    loader = DataLoader(empty_dataset, batch_size=1)

    with pytest.raises(ValueError, match="validation loader must not be empty"):
        validate(None, loader, None, torch.device("cpu"))


def test_validate_averages_over_samples_yielded_by_loader():
    dataset = TensorDataset(torch.zeros((3, 1, 1, 1)), torch.ones((3, 1, 1, 1)))
    loader = DataLoader(dataset, batch_size=1, sampler=[0, 1])

    class ConstantModel(torch.nn.Module):
        def forward(self, images):
            return torch.full((images.size(0), 1, 1, 1), 10.0)

    class ConstantCriterion:
        def __call__(self, _logits, _masks):
            return torch.tensor(2.0)

    loss, dice, iou = validate(
        ConstantModel(), loader, ConstantCriterion(), torch.device("cpu")
    )

    assert loss == pytest.approx(2.0)
    assert dice == pytest.approx(1.0)
    assert iou == pytest.approx(1.0)


def test_validate_rejects_nonempty_dataset_with_zero_yielding_loader():
    dataset = TensorDataset(torch.zeros((1, 1)), torch.zeros((1, 1)))
    loader = DataLoader(dataset, batch_size=1, sampler=[])

    with pytest.raises(ValueError, match="validation loader yielded no samples"):
        validate(torch.nn.Identity(), loader, None, torch.device("cpu"))


def test_build_summary_is_json_serializable(tmp_path):
    summary = build_summary(
        model="segformer_b0",
        training_seconds=1.25,
        best_epoch=3,
        best_val_dice=0.875,
        config={"checkpoint_dir": "checkpoints/segformer_b0"},
        history={"train_loss": [0.5], "val_dice": [0.875]},
    )

    summary_path = tmp_path / "summary.json"
    train_module.write_summary(summary, summary_path)
    assert json.loads(summary_path.read_text()) == summary
    assert summary["model"] == "segformer_b0"
    assert math.isfinite(summary["training_seconds"])
    assert summary["best_epoch"] == 3
    assert summary["best_val_dice"] == 0.875
    assert summary["config"] == {"checkpoint_dir": "checkpoints/segformer_b0"}
    assert summary["history"] == {"train_loss": [0.5], "val_dice": [0.875]}


@pytest.mark.parametrize("field", ["training_seconds", "best_val_dice"])
def test_build_summary_rejects_non_finite_values(field):
    values = {
        "model": "segformer_b0",
        "training_seconds": 1.25,
        "best_epoch": 3,
        "best_val_dice": 0.875,
        "config": {},
        "history": {},
    }
    values[field] = float("nan")

    with pytest.raises(ValueError, match=f"{field} must be finite"):
        build_summary(**values)


def test_write_summary_rejects_nested_non_finite_values(tmp_path):
    summary = build_summary(
        model="segformer_b0",
        training_seconds=1.25,
        best_epoch=3,
        best_val_dice=0.875,
        config={"nested": {"invalid": float("nan")}},
        history={"val_dice": [float("inf")]},
    )
    summary_path = tmp_path / "summary.json"

    with pytest.raises(ValueError, match="Out of range float values are not JSON compliant"):
        train_module.write_summary(summary, summary_path)

    assert not summary_path.exists()


def test_train_writes_artifacts_for_one_epoch_with_patched_components(tmp_path, monkeypatch):
    python_rng_state = random.getstate()
    numpy_rng_state = np.random.get_state()
    numpy_rng_state = (numpy_rng_state[0], numpy_rng_state[1].copy(), *numpy_rng_state[2:])
    torch_rng_state = torch.get_rng_state().clone()
    cuda_rng_state = (
        [state.clone() for state in torch.cuda.get_rng_state_all()]
        if torch.cuda.is_available()
        else None
    )

    data_root = tmp_path / "data"
    data_root.mkdir()
    (data_root / "splits.json").write_text(
        json.dumps({"train": ["train_a", "train_b", "train_c"], "valid": ["valid"]})
    )
    checkpoint_dir = tmp_path / "checkpoints"
    output_dir = tmp_path / "outputs"
    args = Namespace(
        data_root=str(data_root),
        model="unet",
        checkpoint_dir=str(checkpoint_dir),
        output_dir=str(output_dir),
        img_size=4,
        batch_size=1,
        epochs=1,
        lr=1e-4,
        patience=15,
        num_workers=0,
        seed=42,
    )

    train_indices = []

    class TinyDataset(torch.utils.data.Dataset):
        def __init__(self, _root, names, _transform):
            self.names = names
            self.is_train = len(names) == 3

        def __len__(self):
            return len(self.names)

        def __getitem__(self, _index):
            if self.is_train:
                train_indices.append(_index)
            return torch.zeros((3, 4, 4)), torch.ones((1, 4, 4))

    class TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.bias = torch.nn.Parameter(torch.tensor(0.0))

        def forward(self, images):
            return self.bias.expand(images.size(0), 1, images.size(2), images.size(3))

    monkeypatch.setattr(train_module, "MushroomSegDataset", TinyDataset)
    monkeypatch.setattr(train_module, "validate_dataset_files", lambda *_args: None, raising=False)
    monkeypatch.setattr(train_module, "get_train_transform", lambda _img_size: None)
    monkeypatch.setattr(train_module, "get_val_transform", lambda _img_size: None)
    monkeypatch.setattr(train_module, "build_model", lambda model_name: TinyModel())
    loader_options = []
    real_data_loader = train_module.DataLoader

    def recording_data_loader(dataset, **kwargs):
        loader_options.append(kwargs.copy())
        return real_data_loader(dataset, **kwargs)

    monkeypatch.setattr(train_module, "DataLoader", recording_data_loader)

    try:
        train_module.train(args)
    finally:
        random.setstate(python_rng_state)
        np.random.set_state(numpy_rng_state)
        torch.set_rng_state(torch_rng_state)
        if cuda_rng_state is not None:
            torch.cuda.set_rng_state_all(cuda_rng_state)

    assert random.getstate() == python_rng_state
    current_numpy_state = np.random.get_state()
    assert current_numpy_state[0] == numpy_rng_state[0]
    assert np.array_equal(current_numpy_state[1], numpy_rng_state[1])
    assert current_numpy_state[2:] == numpy_rng_state[2:]
    assert torch.equal(torch.get_rng_state(), torch_rng_state)
    if cuda_rng_state is not None:
        current_cuda_state = torch.cuda.get_rng_state_all()
        assert len(current_cuda_state) == len(cuda_rng_state)
        assert all(torch.equal(current, expected) for current, expected in zip(current_cuda_state, cuda_rng_state))
    assert loader_options[0]["shuffle"] is True
    assert len(train_indices) == 3

    assert (checkpoint_dir / "best.pt").exists()
    assert (checkpoint_dir / "last.pt").exists()
    assert (output_dir / "summary.json").exists()
    assert (output_dir / "training_curves.png").exists()

    summary = json.loads((output_dir / "summary.json").read_text())
    assert summary["model"] == "unet"
    assert math.isfinite(summary["training_seconds"])
    assert summary["best_epoch"] == 1
    assert math.isfinite(summary["best_val_dice"])
    assert summary["config"]["model"] == "unet"
    assert summary["config"]["checkpoint_dir"] == str(checkpoint_dir)
    assert summary["config"]["output_dir"] == str(output_dir)
    assert len(summary["history"]["train_loss"]) == 1


def test_train_loss_uses_samples_processed_when_drop_last_discards_a_batch(tmp_path, monkeypatch):
    python_rng_state = random.getstate()
    numpy_rng_state = np.random.get_state()
    numpy_rng_state = (numpy_rng_state[0], numpy_rng_state[1].copy(), *numpy_rng_state[2:])
    torch_rng_state = torch.get_rng_state().clone()
    cuda_rng_state = (
        [state.clone() for state in torch.cuda.get_rng_state_all()]
        if torch.cuda.is_available()
        else None
    )

    data_root = tmp_path / "data"
    data_root.mkdir()
    train_names = [f"train_{index}" for index in range(5)]
    (data_root / "splits.json").write_text(
        json.dumps({"train": train_names, "valid": ["valid"]})
    )
    args = Namespace(
        data_root=str(data_root),
        model="unet",
        checkpoint_dir=str(tmp_path / "checkpoints"),
        output_dir=str(tmp_path / "outputs"),
        img_size=2,
        batch_size=4,
        epochs=1,
        lr=1e-4,
        patience=15,
        num_workers=0,
        seed=42,
    )

    class TinyDataset(torch.utils.data.Dataset):
        def __init__(self, _root, names, _transform):
            self.names = names

        def __len__(self):
            return len(self.names)

        def __getitem__(self, _index):
            if len(self.names) == 5:
                processed_indices.append(_index)
            return torch.zeros((3, 2, 2)), torch.zeros((1, 2, 2))

    class TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.bias = torch.nn.Parameter(torch.tensor(0.0))

        def forward(self, images):
            return self.bias.expand(images.size(0), 1, images.size(2), images.size(3))

    processed_indices = []
    batch_sizes = []

    class FixedLoss(torch.nn.Module):
        def forward(self, logits, _masks):
            batch_size = logits.size(0)
            batch_sizes.append(batch_size)
            return logits.mean() * 0 + float(batch_size)

    monkeypatch.setattr(train_module, "MushroomSegDataset", TinyDataset)
    monkeypatch.setattr(train_module, "validate_dataset_files", lambda *_args: None, raising=False)
    monkeypatch.setattr(train_module, "get_train_transform", lambda _img_size: None)
    monkeypatch.setattr(train_module, "get_val_transform", lambda _img_size: None)
    monkeypatch.setattr(train_module, "build_model", lambda _model_name: TinyModel())
    monkeypatch.setattr(train_module, "DiceBCELoss", FixedLoss)
    monkeypatch.setattr(train_module, "validate", lambda *_args: (0.0, 0.0, 0.0))
    monkeypatch.setattr(train_module, "plot_history", lambda *_args: None)

    try:
        train_module.train(args)
    finally:
        random.setstate(python_rng_state)
        np.random.set_state(numpy_rng_state)
        torch.set_rng_state(torch_rng_state)
        if cuda_rng_state is not None:
            torch.cuda.set_rng_state_all(cuda_rng_state)

    assert random.getstate() == python_rng_state
    current_numpy_state = np.random.get_state()
    assert current_numpy_state[0] == numpy_rng_state[0]
    assert np.array_equal(current_numpy_state[1], numpy_rng_state[1])
    assert current_numpy_state[2:] == numpy_rng_state[2:]
    assert torch.equal(torch.get_rng_state(), torch_rng_state)
    if cuda_rng_state is not None:
        current_cuda_state = torch.cuda.get_rng_state_all()
        assert len(current_cuda_state) == len(cuda_rng_state)
        assert all(torch.equal(current, expected) for current, expected in zip(current_cuda_state, cuda_rng_state))

    summary = json.loads((tmp_path / "outputs" / "summary.json").read_text())
    assert batch_sizes == [4]
    assert len(processed_indices) == 4
    assert len(set(processed_indices)) == 4
    assert set(processed_indices) < set(range(5))
    assert summary["history"]["train_loss"] == [pytest.approx(4.0)]


def test_train_processes_partial_batch_when_dataset_is_smaller_than_batch_size(tmp_path, monkeypatch):
    python_rng_state = random.getstate()
    numpy_rng_state = np.random.get_state()
    numpy_rng_state = (numpy_rng_state[0], numpy_rng_state[1].copy(), *numpy_rng_state[2:])
    torch_rng_state = torch.get_rng_state().clone()
    cuda_rng_state = (
        [state.clone() for state in torch.cuda.get_rng_state_all()]
        if torch.cuda.is_available()
        else None
    )

    data_root = tmp_path / "data"
    data_root.mkdir()
    train_names = [f"train_{index}" for index in range(3)]
    (data_root / "splits.json").write_text(
        json.dumps({"train": train_names, "valid": ["valid"]})
    )
    args = Namespace(
        data_root=str(data_root),
        model="unet",
        checkpoint_dir=str(tmp_path / "checkpoints"),
        output_dir=str(tmp_path / "outputs"),
        img_size=2,
        batch_size=4,
        epochs=1,
        lr=1e-4,
        patience=15,
        num_workers=0,
        seed=42,
    )

    processed_indices = []
    batch_sizes = []

    class TinyDataset(torch.utils.data.Dataset):
        def __init__(self, _root, names, _transform):
            self.names = names

        def __len__(self):
            return len(self.names)

        def __getitem__(self, _index):
            if len(self.names) == 3:
                processed_indices.append(_index)
            return torch.zeros((3, 2, 2)), torch.zeros((1, 2, 2))

    class TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.bias = torch.nn.Parameter(torch.tensor(0.0))

        def forward(self, images):
            return self.bias.expand(images.size(0), 1, images.size(2), images.size(3))

    class FixedLoss(torch.nn.Module):
        def forward(self, logits, _masks):
            batch_size = logits.size(0)
            batch_sizes.append(batch_size)
            return logits.mean() * 0 + float(batch_size)

    monkeypatch.setattr(train_module, "MushroomSegDataset", TinyDataset)
    monkeypatch.setattr(train_module, "validate_dataset_files", lambda *_args: None, raising=False)
    monkeypatch.setattr(train_module, "get_train_transform", lambda _img_size: None)
    monkeypatch.setattr(train_module, "get_val_transform", lambda _img_size: None)
    monkeypatch.setattr(train_module, "build_model", lambda _model_name: TinyModel())
    monkeypatch.setattr(train_module, "DiceBCELoss", FixedLoss)
    monkeypatch.setattr(train_module, "validate", lambda *_args: (0.0, 0.0, 0.0))
    monkeypatch.setattr(train_module, "plot_history", lambda *_args: None)
    loader_options = []
    real_data_loader = train_module.DataLoader

    def recording_data_loader(dataset, **kwargs):
        loader_options.append(kwargs.copy())
        return real_data_loader(dataset, **kwargs)

    monkeypatch.setattr(train_module, "DataLoader", recording_data_loader)

    try:
        train_module.train(args)
    finally:
        random.setstate(python_rng_state)
        np.random.set_state(numpy_rng_state)
        torch.set_rng_state(torch_rng_state)
        if cuda_rng_state is not None:
            torch.cuda.set_rng_state_all(cuda_rng_state)

    assert random.getstate() == python_rng_state
    current_numpy_state = np.random.get_state()
    assert current_numpy_state[0] == numpy_rng_state[0]
    assert np.array_equal(current_numpy_state[1], numpy_rng_state[1])
    assert current_numpy_state[2:] == numpy_rng_state[2:]
    assert torch.equal(torch.get_rng_state(), torch_rng_state)
    if cuda_rng_state is not None:
        current_cuda_state = torch.cuda.get_rng_state_all()
        assert len(current_cuda_state) == len(cuda_rng_state)
        assert all(torch.equal(current, expected) for current, expected in zip(current_cuda_state, cuda_rng_state))

    summary = json.loads((tmp_path / "outputs" / "summary.json").read_text())
    assert loader_options[0]["drop_last"] is False
    assert batch_sizes == [3]
    assert sorted(processed_indices) == [0, 1, 2]
    assert summary["history"]["train_loss"] == [pytest.approx(3.0)]


def test_train_raises_when_training_loader_yields_no_samples(tmp_path, valid_train_args, monkeypatch):
    data_root = tmp_path / "data"
    data_root.mkdir()
    (data_root / "splits.json").write_text(
        json.dumps({"train": ["train"], "valid": ["valid"]})
    )
    valid_train_args.data_root = str(data_root)
    valid_train_args.checkpoint_dir = str(tmp_path / "checkpoints")
    valid_train_args.output_dir = str(tmp_path / "outputs")
    valid_train_args.epochs = 1
    valid_train_args.num_workers = 0

    class TinyDataset(torch.utils.data.Dataset):
        def __init__(self, _root, names, _transform):
            self.names = names

        def __len__(self):
            return len(self.names)

        def __getitem__(self, _index):
            return torch.zeros((3, 2, 2)), torch.zeros((1, 2, 2))

    class TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.bias = torch.nn.Parameter(torch.tensor(0.0))

        def forward(self, images):
            return self.bias.expand(images.size(0), 1, images.size(2), images.size(3))

    monkeypatch.setattr(train_module, "MushroomSegDataset", TinyDataset)
    monkeypatch.setattr(train_module, "validate_dataset_files", lambda *_args: None, raising=False)
    monkeypatch.setattr(train_module, "get_train_transform", lambda _img_size: None)
    monkeypatch.setattr(train_module, "get_val_transform", lambda _img_size: None)
    monkeypatch.setattr(train_module, "build_model", lambda _model_name: TinyModel())
    monkeypatch.setattr(train_module, "seed_everything", lambda _seed: None)

    monkeypatch.setattr(train_module, "DataLoader", lambda *_args, **_kwargs: [])

    validation_calls = []
    checkpoint_calls = []
    summary_calls = []
    plot_calls = []

    def unexpected_validate(*_args):
        validation_calls.append(True)
        pytest.fail("validation should not be reached")

    monkeypatch.setattr(train_module, "validate", unexpected_validate)
    monkeypatch.setattr(train_module.torch, "save", lambda *args: checkpoint_calls.append(args))
    monkeypatch.setattr(train_module, "write_summary", lambda *args: summary_calls.append(args))
    monkeypatch.setattr(train_module, "plot_history", lambda *args: plot_calls.append(args))

    with pytest.raises(ValueError, match="training loader yielded no samples"):
        train_module.train(valid_train_args)

    assert validation_calls == []
    assert checkpoint_calls == []
    assert summary_calls == []
    assert plot_calls == []
    checkpoint_dir = Path(valid_train_args.checkpoint_dir)
    output_dir = Path(valid_train_args.output_dir)
    assert not (checkpoint_dir / "best.pt").exists()
    assert not (checkpoint_dir / "last.pt").exists()
    assert not (output_dir / "summary.json").exists()
