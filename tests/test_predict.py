import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

import predict as predict_module
import utils as utils_module
from predict import load_model


def test_load_model_rejects_checkpoint_for_a_different_architecture(tmp_path):
    checkpoint = tmp_path / "wrong.pt"
    torch.save(
        {
            "model": {},
            "config": {"model": "segformer_b0"},
        },
        checkpoint,
    )

    with pytest.raises(ValueError, match="contains model"):
        load_model(checkpoint, torch.device("cpu"), "unet")


def _patch_main_dependencies(monkeypatch, loaded_checkpoints):
    def fake_load_model(checkpoint_path, _device, model_name="unet"):
        loaded_checkpoints.append((checkpoint_path, model_name))
        return object()

    monkeypatch.setattr(predict_module, "load_model", fake_load_model)
    monkeypatch.setattr(
        predict_module,
        "predict_image",
        lambda *_args: (
            np.zeros((2, 2, 3), dtype=np.uint8),
            np.zeros((2, 2), dtype=np.uint8),
        ),
    )
    monkeypatch.setattr(predict_module, "overlay_mask", lambda rgb, _mask: rgb)
    monkeypatch.setattr(predict_module.cv2, "imwrite", lambda *_args: True)


@pytest.mark.parametrize(
    ("model_name", "expected_checkpoint"),
    [
        ("unet", Path("checkpoints/best.pt")),
        ("segformer_b0", Path("checkpoints/segformer_b0/best.pt")),
    ],
)
def test_main_uses_model_specific_default_checkpoint(
    tmp_path, monkeypatch, model_name, expected_checkpoint
):
    input_path = tmp_path / "input.jpg"
    input_path.touch()
    loaded_checkpoints = []
    _patch_main_dependencies(monkeypatch, loaded_checkpoints)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "predict.py",
            "--input",
            str(input_path),
            "--model",
            model_name,
            "--output-dir",
            str(tmp_path / "outputs"),
        ],
    )

    predict_module.main()

    assert len(loaded_checkpoints) == 1
    checkpoint_path, loaded_model_name = loaded_checkpoints[0]
    assert Path(checkpoint_path) == expected_checkpoint
    assert loaded_model_name == model_name


def test_main_explicit_checkpoint_overrides_model_default(tmp_path, monkeypatch):
    input_path = tmp_path / "input.jpg"
    input_path.touch()
    checkpoint = tmp_path / "custom.pt"
    loaded_checkpoints = []
    _patch_main_dependencies(monkeypatch, loaded_checkpoints)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "predict.py",
            "--input",
            str(input_path),
            "--model",
            "segformer_b0",
            "--checkpoint",
            str(checkpoint),
            "--output-dir",
            str(tmp_path / "outputs"),
        ],
    )

    predict_module.main()

    assert loaded_checkpoints == [(str(checkpoint), "segformer_b0")]


def test_validate_prediction_inputs_rejects_output_stem_collisions():
    with pytest.raises(ValueError, match="output stem collision"):
        predict_module.validate_prediction_inputs(
            [Path("mushroom.jpg"), Path("mushroom.png")]
        )


def test_legacy_two_argument_load_model_uses_unet_without_downloading(monkeypatch):
    device = torch.device("cpu")
    loaded = torch.nn.Identity()
    state = {"epoch": 2, "val_dice": 0.75}
    calls = []

    def fake_load_checkpoint(checkpoint_path, model_name, requested_device):
        calls.append((checkpoint_path, model_name, requested_device))
        return loaded, state

    monkeypatch.setattr(predict_module, "load_checkpoint", fake_load_checkpoint)

    assert load_model("legacy.pt", device) is loaded
    assert calls == [("legacy.pt", "unet", device)]


def test_predict_image_sets_model_to_eval(tmp_path):
    image_path = tmp_path / "input.jpg"
    image = np.full((3, 4, 3), 127, dtype=np.uint8)
    assert cv2.imwrite(str(image_path), image)

    class TinyModel(torch.nn.Module):
        def forward(self, images):
            return torch.zeros(
                (images.size(0), 1, images.size(2), images.size(3)),
                device=images.device,
            )

    model = TinyModel().train()

    _, mask = predict_module.predict_image(model, image_path, 4, 0.5, torch.device("cpu"))

    assert not model.training
    assert mask.shape == image.shape[:2]


@pytest.mark.parametrize(
    ("img_size", "threshold", "message"),
    [
        (0, 0.5, "img_size"),
        (-1, 0.5, "img_size"),
        (float("inf"), 0.5, "img_size"),
        (float("nan"), 0.5, "img_size"),
        (512, -0.01, "threshold"),
        (512, 1.01, "threshold"),
        (512, float("inf"), "threshold"),
        (512, float("nan"), "threshold"),
    ],
)
def test_validate_predict_args_rejects_invalid_values(img_size, threshold, message):
    with pytest.raises(ValueError, match=message):
        predict_module.validate_predict_args(img_size, threshold)


@pytest.mark.parametrize("img_size", [512.5, 512.0, True])
def test_validate_predict_args_rejects_non_integer_img_size(img_size):
    with pytest.raises(ValueError, match="img_size must be a positive integer"):
        predict_module.validate_predict_args(img_size, 0.5)


@pytest.mark.parametrize("img_size", [1])
@pytest.mark.parametrize("threshold", [0.0, 1.0])
def test_validate_predict_args_accepts_inclusive_boundaries(img_size, threshold):
    predict_module.validate_predict_args(img_size, threshold)


def test_predict_image_rejects_fractional_img_size_before_io(tmp_path):
    with pytest.raises(ValueError, match="img_size must be a positive integer"):
        predict_module.predict_image(
            object(), tmp_path / "missing.jpg", 512.5, 0.5, torch.device("cpu")
        )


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


@pytest.mark.parametrize(
    ("write_results", "message"),
    [
        ([False, False], "mask"),
        ([True, False], "overlay"),
    ],
)
def test_main_raises_when_prediction_output_write_fails(
    tmp_path, monkeypatch, capsys, write_results, message
):
    input_path = tmp_path / "input.jpg"
    input_path.touch()
    loaded_checkpoints = []
    _patch_main_dependencies(monkeypatch, loaded_checkpoints)
    writes = iter(write_results)
    monkeypatch.setattr(predict_module.cv2, "imwrite", lambda *_args: next(writes))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "predict.py",
            "--input",
            str(input_path),
            "--output-dir",
            str(tmp_path / "outputs"),
        ],
    )

    with pytest.raises(OSError, match=f"write.*{message}"):
        predict_module.main()

    assert "saved" not in capsys.readouterr().out
