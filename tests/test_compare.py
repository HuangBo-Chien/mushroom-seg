import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

import compare as compare_module
from compare import evaluate_model, render_report, write_comparison_panels


def _report_metrics() -> dict:
    return {
        "dataset": {
            "validation_count": 20,
            "threshold": 0.5,
            "img_size": 4,
            "device": "cuda",
        },
        "models": {
            "unet": {
                "mean_loss": 0.123456,
                "mean_dice": 0.876543,
                "mean_iou": 0.765432,
                "parameter_count": 24_436_369,
                "best_epoch": 17,
                "checkpoint_val_dice": 0.889901,
                "training_seconds": None,
                "inference_ms_per_image": 3.23456,
            },
            "segformer_b0": {
                "mean_loss": 0.234567,
                "mean_dice": 0.812345,
                "mean_iou": 0.701234,
                "parameter_count": 3_700_000,
                "best_epoch": 12,
                "checkpoint_val_dice": 0.823456,
                "training_seconds": 42.34567,
                "inference_ms_per_image": 2.12345,
            },
        },
    }


def test_report_contains_all_metrics_and_mean_per_image_note():
    report = render_report(_report_metrics())

    assert (
        "| Model | Dice | IoU | Loss | Checkpoint Dice | Parameters | Best epoch | "
        "Epoch-loop duration (s) | Inference (ms/image) |"
    ) in report
    for value in (
        "0.8765",
        "0.7654",
        "0.1235",
        "0.8899",
        "24,436,369",
        "3,700,000",
        "0.8123",
        "0.7012",
        "0.2346",
        "0.8235",
        "42.3457",
        "3.2346",
        "2.1235",
    ):
        assert value in report
    assert "not recorded" in report
    assert "Validation images: 20" in report
    assert "small sample" in report
    assert (
        "Timing is a device-synchronized model-forward measurement on cuda, excluding preprocessing, "
        "host/device transfer, postprocessing, and file I/O."
    ) in report
    assert "Evaluation device: cuda" in report
    assert "Threshold: 0.5000" in report
    assert "Comparison metrics are mean per-image scores" in report
    assert "may differ from training's batch-weighted aggregation" in report
    assert "Epoch-loop duration includes validation and checkpoint I/O" in report
    assert "validation split only" in report
    assert "historical UNet training duration was not recorded" in report
    assert "None" not in report


def test_report_uses_supplied_cpu_device_and_declares_timing_scope():
    metrics = _report_metrics()
    metrics["dataset"]["device"] = "cpu"

    report = render_report(metrics)

    assert "Evaluation device: cpu" in report
    assert (
        "Timing is a device-synchronized model-forward measurement on cpu, "
        "excluding preprocessing, host/device transfer, postprocessing, and file I/O."
    ) in report


@pytest.mark.parametrize(
    "names",
    [
        [],
        [""],
        ["  "],
        ["same", "same"],
        ["A", "a"],
        ["sample.jpg"],
        ["folder/sample"],
        [r"folder\sample"],
        ["/absolute"],
        [".."],
    ],
)
def test_validation_names_reject_invalid_values(names):
    with pytest.raises(ValueError):
        compare_module._validate_names(names)


def test_validation_name_errors_identify_duplicate_and_stem_collisions():
    with pytest.raises(ValueError, match="duplicate"):
        compare_module._validate_names(["sample", "sample"])
    with pytest.raises(ValueError, match="output stem"):
        compare_module._validate_names(["Sample", "sample"])


def test_validation_names_accept_simple_stems():
    assert compare_module._validate_names(["sample_a", "sample_b"]) == ["sample_a", "sample_b"]


@pytest.mark.parametrize(
    "names",
    [
        ("sample",),
        {"sample"},
        iter(["sample"]),
        {"valid": ["sample"]},
    ],
)
def test_validation_names_require_an_actual_list(names):
    with pytest.raises(ValueError, match="list"):
        compare_module._validate_names(names)


@pytest.mark.parametrize("img_size", [0, -1, 512.0, float("nan"), float("inf")])
def test_compare_args_reject_invalid_image_sizes(img_size):
    with pytest.raises(ValueError, match="img_size"):
        compare_module._validate_compare_args(img_size, 0.5)


@pytest.mark.parametrize("threshold", [-0.01, 1.01, float("nan"), float("inf")])
def test_compare_args_reject_invalid_thresholds(threshold):
    with pytest.raises(ValueError, match="threshold"):
        compare_module._validate_compare_args(512, threshold)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("mean_loss", -0.01),
        ("mean_loss", float("nan")),
        ("mean_dice", -0.01),
        ("mean_dice", 1.01),
        ("mean_iou", -0.01),
        ("mean_iou", 1.01),
        ("checkpoint_val_dice", -0.01),
        ("checkpoint_val_dice", 1.01),
        ("parameter_count", -1),
        ("best_epoch", 0),
        ("training_seconds", -1.0),
        ("inference_ms_per_image", -1.0),
    ],
)
def test_report_rejects_invalid_metric_ranges(field, value):
    metrics = _report_metrics()
    metrics["models"]["unet"][field] = value

    with pytest.raises(ValueError, match=field):
        render_report(metrics)


@pytest.mark.parametrize("value", [True, 1.5, "17"])
def test_report_rejects_non_integer_parameter_count(value):
    metrics = _report_metrics()
    metrics["models"]["unet"]["parameter_count"] = value

    with pytest.raises(ValueError, match="parameter_count"):
        render_report(metrics)


def test_checkpoint_metadata_requires_positive_epoch_and_bounded_dice():
    for state, field in (
        ({"epoch": 0, "val_dice": 0.5}, "epoch"),
        ({"epoch": 1, "val_dice": -0.1}, "val_dice"),
        ({"epoch": 1, "val_dice": 1.1}, "val_dice"),
    ):
        with pytest.raises(ValueError, match=field):
            compare_module._checkpoint_metadata(state, Path("checkpoint.pt"))


@pytest.mark.parametrize("config", [["unet"], "unet", None])
def test_compare_preflight_rejects_non_mapping_checkpoint_config(tmp_path, config):
    checkpoint = _write_checkpoint(tmp_path)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state["config"] = config
    torch.save(state, checkpoint)

    with pytest.raises(ValueError, match="config"):
        compare_module._validate_checkpoint_for_comparison(checkpoint, "unet")


@pytest.mark.parametrize("model_metadata", [None, 1, "unsupported"])
def test_compare_preflight_rejects_invalid_checkpoint_model_metadata(tmp_path, model_metadata):
    checkpoint = _write_checkpoint(tmp_path)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state["config"]["model"] = model_metadata
    torch.save(state, checkpoint)

    with pytest.raises(ValueError, match="config model"):
        compare_module._validate_checkpoint_for_comparison(checkpoint, "unet")


def test_compare_preflight_accepts_legacy_mapping_without_model(tmp_path):
    checkpoint = _write_checkpoint(tmp_path)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state["config"] = {"epochs": 20}
    torch.save(state, checkpoint)

    validated = compare_module._validate_checkpoint_for_comparison(checkpoint, "unet")

    assert validated["epoch"] == 3


def test_missing_checkpoint_config_keeps_legacy_unet_fallback(tmp_path):
    checkpoint = _write_checkpoint(tmp_path)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state.pop("config")
    torch.save(state, checkpoint)

    validated = compare_module._validate_checkpoint_for_comparison(checkpoint, "unet")

    assert validated["epoch"] == 3


def test_explicit_checkpoint_model_mismatch_is_rejected(tmp_path):
    checkpoint = _write_checkpoint(tmp_path, "segformer_b0")

    with pytest.raises(ValueError, match="contains model"):
        compare_module._validate_checkpoint_for_comparison(checkpoint, "unet")


def _write_data_root(tmp_path, names=("sample",), image_shape=(2, 3), mask_value=255):
    data_root = tmp_path / "data"
    (data_root / "images").mkdir(parents=True)
    (data_root / "masks").mkdir()
    for index, name in enumerate(names):
        image = np.full((*image_shape, 3), 80 + index, dtype=np.uint8)
        mask = np.full(image_shape, mask_value, dtype=np.uint8)
        assert cv2.imwrite(str(data_root / "images" / f"{name}.jpg"), image)
        assert cv2.imwrite(str(data_root / "masks" / f"{name}_mask.png"), mask)
    (data_root / "splits.json").write_text(json.dumps({"valid": list(names)}))
    return data_root


def _write_checkpoint(tmp_path, model_name="unet", name="model.pt", epoch=3, val_dice=0.9):
    checkpoint = tmp_path / name
    torch.save(
        {
            "model": {},
            "config": {"model": model_name},
            "epoch": epoch,
            "val_dice": val_dice,
        },
        checkpoint,
    )
    return checkpoint


class _ConstantModel(torch.nn.Module):
    def __init__(self, logit=10.0, shape=None):
        super().__init__()
        self.logit = logit
        self.shape = shape
        self.forward_calls = 0

    def forward(self, images):
        self.forward_calls += 1
        if self.shape is not None:
            return torch.zeros(self.shape, device=images.device)
        return torch.full(
            (images.size(0), 1, images.size(2), images.size(3)),
            self.logit,
            device=images.device,
        )


def _patch_checkpoint_loader(monkeypatch, model, model_name="unet", state=None, received_states=None):
    calls = []
    default_state = state or {"epoch": 3, "val_dice": 0.9}

    def fake_load_checkpoint(checkpoint_path, requested_model, device, checkpoint_state=None):
        calls.append((checkpoint_path, requested_model, device))
        if received_states is not None:
            received_states.append(checkpoint_state)
        assert requested_model == model_name
        return model, default_state if checkpoint_state is None else checkpoint_state

    monkeypatch.setattr(compare_module, "load_checkpoint", fake_load_checkpoint)
    return calls


def test_evaluate_model_computes_per_image_metrics_and_writes_original_size_outputs(tmp_path, monkeypatch):
    names = ["first", "second"]
    data_root = _write_data_root(tmp_path, names)
    checkpoint = _write_checkpoint(tmp_path)
    output_dir = tmp_path / "comparison"
    model = _ConstantModel()
    calls = _patch_checkpoint_loader(monkeypatch, model)
    monkeypatch.setattr(compare_module, "count_parameters", lambda _model: 123)

    real_data_loader = compare_module.DataLoader
    loader_options = []

    def recording_data_loader(dataset, **kwargs):
        loader_options.append(kwargs)
        return real_data_loader(dataset, **kwargs)

    monkeypatch.setattr(compare_module, "DataLoader", recording_data_loader)
    metrics, masks = evaluate_model(
        "unet",
        checkpoint,
        data_root,
        names,
        4,
        0.5,
        output_dir,
        torch.device("cpu"),
    )

    assert calls == [(checkpoint, "unet", torch.device("cpu"))]
    assert loader_options == [{"batch_size": 1, "shuffle": False, "num_workers": 0}]
    assert model.forward_calls == len(names) + 1
    assert metrics["parameter_count"] == 123
    assert metrics["best_epoch"] == 3
    assert metrics["checkpoint_val_dice"] == 0.9
    assert metrics["mean_dice"] == pytest.approx(1.0)
    assert metrics["mean_iou"] == pytest.approx(1.0)
    assert math.isfinite(metrics["mean_loss"])
    assert metrics["mean_loss"] >= 0
    assert math.isfinite(metrics["inference_ms_per_image"])
    for name in names:
        assert masks[name].shape == (2, 3)
        assert set(np.unique(masks[name])).issubset({0, 255})
        mask_path = output_dir / "unet" / f"{name}_mask.png"
        overlay_path = output_dir / "unet" / f"{name}_overlay.jpg"
        saved_mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        saved_overlay = cv2.imread(str(overlay_path), cv2.IMREAD_COLOR)
        assert saved_mask.shape == (2, 3)
    assert saved_overlay.shape == (2, 3, 3)


def test_evaluate_model_uses_preloaded_state_without_checkpoint_read(tmp_path, monkeypatch):
    data_root = _write_data_root(tmp_path)
    checkpoint = _write_checkpoint(tmp_path)
    checkpoint_state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    received_states = []
    _patch_checkpoint_loader(monkeypatch, _ConstantModel(), received_states=received_states)
    monkeypatch.setattr(
        compare_module,
        "_validate_checkpoint_for_comparison",
        lambda *_args: pytest.fail("preloaded state should skip preflight read"),
    )
    monkeypatch.setattr(
        compare_module,
        "_load_checkpoint_state",
        lambda *_args: pytest.fail("preloaded state should skip checkpoint read"),
    )
    monkeypatch.setattr(compare_module, "count_parameters", lambda _model: 1)

    evaluate_model(
        "unet",
        checkpoint,
        data_root,
        ["sample"],
        4,
        0.5,
        tmp_path / "comparison",
        torch.device("cpu"),
        checkpoint_state=checkpoint_state,
    )

    assert received_states == [checkpoint_state]


def test_evaluate_model_averages_distinct_per_image_scores(tmp_path, monkeypatch):
    names = ["full", "checker"]
    data_root = _write_data_root(tmp_path, names, image_shape=(4, 4))
    checkerboard = (np.indices((4, 4)).sum(axis=0) % 2).astype(np.uint8) * 255
    assert cv2.imwrite(str(data_root / "masks" / "checker_mask.png"), checkerboard)
    checkpoint = _write_checkpoint(tmp_path)

    class SequenceModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.forward_calls = 0

        def forward(self, images):
            self.forward_calls += 1
            logit = 10.0 if self.forward_calls <= 2 else -10.0
            return torch.full(
                (images.size(0), 1, images.size(2), images.size(3)),
                logit,
                device=images.device,
            )

    model = SequenceModel()
    _patch_checkpoint_loader(monkeypatch, model)
    monkeypatch.setattr(compare_module, "count_parameters", lambda _model: 2)

    metrics, masks = evaluate_model(
        "unet",
        checkpoint,
        data_root,
        names,
        4,
        0.5,
        tmp_path / "comparison",
        torch.device("cpu"),
    )

    assert model.forward_calls == 3
    assert metrics["mean_dice"] == pytest.approx(0.5, abs=1e-5)
    assert metrics["mean_iou"] == pytest.approx(0.5, abs=1e-5)
    assert np.all(masks["full"] == 255)
    assert np.all(masks["checker"] == 0)


def test_evaluate_model_rejects_original_image_mask_dimension_mismatch(tmp_path, monkeypatch):
    data_root = _write_data_root(tmp_path, image_shape=(3, 5))
    mismatched_mask = np.zeros((2, 5), dtype=np.uint8)
    assert cv2.imwrite(str(data_root / "masks" / "sample_mask.png"), mismatched_mask)
    checkpoint = _write_checkpoint(tmp_path)
    monkeypatch.setattr(
        compare_module,
        "load_checkpoint",
        lambda *_args: pytest.fail("dimension mismatch should fail before model loading"),
    )

    with pytest.raises(ValueError, match="dimensions"):
        evaluate_model(
            "unet",
            checkpoint,
            data_root,
            ["sample"],
            4,
            0.5,
            tmp_path / "comparison",
            torch.device("cpu"),
        )


def test_panels_reject_original_image_mask_dimension_mismatch(tmp_path):
    data_root = _write_data_root(tmp_path, image_shape=(3, 5))
    mismatched_mask = np.zeros((2, 5), dtype=np.uint8)
    assert cv2.imwrite(str(data_root / "masks" / "sample_mask.png"), mismatched_mask)
    output_dir = tmp_path / "comparison"
    mask = np.zeros((3, 5), dtype=np.uint8)

    with pytest.raises(ValueError, match="dimensions"):
        write_comparison_panels(data_root, ["sample"], {"sample": mask}, {"sample": mask}, output_dir)

    assert not output_dir.exists()


@pytest.mark.parametrize("write_results, message", [([False], "mask"), ([True, False], "overlay")])
def test_evaluate_model_reports_image_write_failures(tmp_path, monkeypatch, write_results, message):
    data_root = _write_data_root(tmp_path)
    checkpoint = _write_checkpoint(tmp_path)
    model = _ConstantModel()
    _patch_checkpoint_loader(monkeypatch, model)
    monkeypatch.setattr(compare_module, "count_parameters", lambda _model: 1)
    writes = iter(write_results)
    monkeypatch.setattr(compare_module.cv2, "imwrite", lambda *_args: next(writes))

    with pytest.raises(OSError, match=f"write {message}"):
        evaluate_model(
            "unet",
            checkpoint,
            data_root,
            ["sample"],
            4,
            0.5,
            tmp_path / "comparison",
            torch.device("cpu"),
        )


@pytest.mark.parametrize(
    ("output_shape", "message"),
    [
        ((2, 1, 4, 4), "batch"),
        ((1, 2, 4, 4), "channel"),
        ((1, 1, 2, 4), "spatial"),
    ],
)
def test_evaluate_model_rejects_invalid_logits_shape(tmp_path, monkeypatch, output_shape, message):
    data_root = _write_data_root(tmp_path)
    checkpoint = _write_checkpoint(tmp_path)
    model = _ConstantModel(shape=output_shape)
    _patch_checkpoint_loader(monkeypatch, model)
    monkeypatch.setattr(compare_module, "count_parameters", lambda _model: 1)

    with pytest.raises(ValueError, match=message):
        evaluate_model(
            "unet",
            checkpoint,
            data_root,
            ["sample"],
            4,
            0.5,
            tmp_path / "comparison",
            torch.device("cpu"),
        )


def test_evaluate_model_rejects_missing_checkpoint_before_loading(tmp_path, monkeypatch):
    data_root = _write_data_root(tmp_path)
    monkeypatch.setattr(
        compare_module,
        "load_checkpoint",
        lambda *_args: pytest.fail("checkpoint loader should not be called"),
    )

    with pytest.raises(FileNotFoundError, match="missing.pt"):
        evaluate_model(
            "unet",
            tmp_path / "missing.pt",
            data_root,
            ["sample"],
            4,
            0.5,
            tmp_path / "comparison",
            torch.device("cpu"),
        )


@pytest.mark.parametrize(
    ("invalid_file", "message"),
    [("image", "Could not read validation image"), ("mask", "Could not read validation mask")],
)
def test_evaluate_model_rejects_unreadable_validation_files(tmp_path, monkeypatch, invalid_file, message):
    data_root = _write_data_root(tmp_path)
    invalid_path = (
        data_root / "images" / "sample.jpg"
        if invalid_file == "image"
        else data_root / "masks" / "sample_mask.png"
    )
    invalid_path.write_bytes(b"not an image")
    checkpoint = _write_checkpoint(tmp_path)
    monkeypatch.setattr(
        compare_module,
        "load_checkpoint",
        lambda *_args: pytest.fail("unreadable data should fail before loading"),
    )

    with pytest.raises(ValueError, match=message):
        evaluate_model(
            "unet",
            checkpoint,
            data_root,
            ["sample"],
            4,
            0.5,
            tmp_path / "comparison",
            torch.device("cpu"),
        )


def test_cuda_synchronization_uses_requested_device(monkeypatch):
    calls = []
    monkeypatch.setattr(compare_module.torch.cuda, "synchronize", lambda device: calls.append(device))

    compare_module._synchronize_cuda(torch.device("cuda:2"))

    assert calls == [torch.device("cuda:2")]


def test_panels_have_labeled_equal_height_columns(tmp_path):
    names = ["sample"]
    data_root = _write_data_root(tmp_path, names, image_shape=(3, 5))
    output_dir = tmp_path / "comparison"
    mask = np.zeros((3, 5), dtype=np.uint8)
    mask[:, :2] = 255

    write_comparison_panels(data_root, names, {"sample": mask}, {"sample": mask}, output_dir)

    panel_path = output_dir / "panels" / "sample.jpg"
    panel = cv2.imread(str(panel_path), cv2.IMREAD_COLOR)
    assert panel.shape == (3 + 32, 5 * 4, 3)
    assert not np.all(panel[:32] == 255)
    column_heights = [panel[:, index * 5 : (index + 1) * 5].shape[0] for index in range(4)]
    assert column_heights == [35, 35, 35, 35]


@pytest.mark.parametrize("unet_seconds, segformer_seconds", [(None, 42.0), (1.0, None), (1.0, 42.0)])
def test_report_training_notes_are_model_specific(unet_seconds, segformer_seconds):
    metrics = _report_metrics()
    metrics["models"]["unet"]["training_seconds"] = unet_seconds
    metrics["models"]["segformer_b0"]["training_seconds"] = segformer_seconds

    report = render_report(metrics)

    unet_note = "historical UNet training duration was not recorded"
    segformer_note = "SegFormer training duration was not recorded because its summary was unavailable"
    assert (unet_note in report) is (unet_seconds is None)
    assert (segformer_note in report) is (segformer_seconds is None)


def _set_main_argv(monkeypatch, data_root, unet_checkpoint, segformer_checkpoint, summary, output_dir):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "compare.py",
            "--data-root",
            str(data_root),
            "--unet-checkpoint",
            str(unet_checkpoint),
            "--segformer-checkpoint",
            str(segformer_checkpoint),
            "--segformer-summary",
            str(summary),
            "--output-dir",
            str(output_dir),
            "--img-size",
            "4",
            "--threshold",
            "0.5",
        ],
    )


def _main_model_metrics(model_name):
    metrics = _report_metrics()["models"][model_name].copy()
    metrics["training_seconds"] = None if model_name == "unet" else 42.0
    return metrics


def _patch_main_evaluation(
    monkeypatch,
    names,
    written_output_dirs,
    fail_model=None,
    received_states=None,
):
    def fake_evaluate_model(
        model_name,
        _checkpoint_path,
        _data_root,
        _names,
        _img_size,
        _threshold,
        output_dir,
        _device,
        checkpoint_state=None,
    ):
        output_dir = Path(output_dir)
        written_output_dirs.append(output_dir)
        if received_states is not None:
            received_states.append((model_name, checkpoint_state))
        model_dir = output_dir / model_name
        model_dir.mkdir(parents=True, exist_ok=True)
        if fail_model == model_name:
            (model_dir / "partial.txt").write_text("partial")
            raise RuntimeError("synthetic evaluation failure")
        for name in names:
            assert cv2.imwrite(str(model_dir / f"{name}_mask.png"), np.zeros((2, 3), dtype=np.uint8))
            assert cv2.imwrite(str(model_dir / f"{name}_overlay.jpg"), np.zeros((2, 3, 3), dtype=np.uint8))
        return _main_model_metrics(model_name), {
            name: np.zeros((2, 3), dtype=np.uint8) for name in names
        }

    monkeypatch.setattr(compare_module, "evaluate_model", fake_evaluate_model)


def _patch_main_panels(monkeypatch, names):
    def fake_write_panels(_data_root, _names, _unet_masks, _segformer_masks, output_dir):
        panels_dir = Path(output_dir) / "panels"
        panels_dir.mkdir(parents=True, exist_ok=True)
        for name in names:
            assert cv2.imwrite(str(panels_dir / f"{name}.jpg"), np.zeros((35, 20, 3), dtype=np.uint8))

    monkeypatch.setattr(compare_module, "write_comparison_panels", fake_write_panels)


def _prepare_main_inputs(tmp_path, output_name="comparison"):
    data_root = _write_data_root(tmp_path, ["sample"])
    unet_checkpoint = _write_checkpoint(tmp_path, "unet", "unet.pt")
    segformer_checkpoint = _write_checkpoint(tmp_path, "segformer_b0", "segformer.pt")
    for checkpoint in (unet_checkpoint, segformer_checkpoint):
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        state["config"].update(
            {
                "data_root": str(data_root),
                "checkpoint_dir": str(checkpoint.parent),
                "img_size": 4,
            }
        )
        torch.save(state, checkpoint)
    summary = tmp_path / "summary.json"
    summary.write_text(
        json.dumps(
            {
                "model": "segformer_b0",
                "training_seconds": 42.0,
                "best_epoch": 3,
                "best_val_dice": 0.9,
                "config": {
                    "model": "segformer_b0",
                    "data_root": str(data_root),
                    "checkpoint_dir": str(segformer_checkpoint.parent),
                    "img_size": 4,
                },
            }
        )
    )
    output_dir = tmp_path / output_name
    return data_root, unet_checkpoint, segformer_checkpoint, summary, output_dir


def test_main_publishes_clean_transactional_output(tmp_path, monkeypatch):
    data_root, unet_checkpoint, segformer_checkpoint, summary, output_dir = _prepare_main_inputs(tmp_path)
    output_dir.mkdir()
    (output_dir / "stale.txt").write_text("old split")
    (output_dir / "unet").mkdir()
    (output_dir / "unet" / "old.txt").write_text("old")
    written_output_dirs = []
    _patch_main_evaluation(monkeypatch, ["sample"], written_output_dirs)
    _patch_main_panels(monkeypatch, ["sample"])
    _set_main_argv(monkeypatch, data_root, unet_checkpoint, segformer_checkpoint, summary, output_dir)

    compare_module.main()

    assert written_output_dirs
    assert all(path.parent == output_dir.parent and path != output_dir for path in written_output_dirs)
    assert not (output_dir / "stale.txt").exists()
    assert not (output_dir / "unet" / "old.txt").exists()
    assert (output_dir / "unet" / "sample_mask.png").exists()
    assert (output_dir / "segformer_b0" / "sample_overlay.jpg").exists()
    assert (output_dir / "panels" / "sample.jpg").exists()
    assert json.loads((output_dir / "metrics.json").read_text())["models"]["unet"]["training_seconds"] is None
    assert "not recorded" in (output_dir / "report.md").read_text()


def test_main_passes_preflight_states_to_evaluation(tmp_path, monkeypatch):
    data_root, unet_checkpoint, segformer_checkpoint, summary, output_dir = _prepare_main_inputs(tmp_path)
    written_output_dirs = []
    received_states = []
    _patch_main_evaluation(
        monkeypatch,
        ["sample"],
        written_output_dirs,
        received_states=received_states,
    )
    _patch_main_panels(monkeypatch, ["sample"])
    _set_main_argv(monkeypatch, data_root, unet_checkpoint, segformer_checkpoint, summary, output_dir)

    compare_module.main()

    assert [model_name for model_name, _state in received_states] == ["unet", "segformer_b0"]
    assert [state["config"]["model"] for _model_name, state in received_states] == [
        "unet",
        "segformer_b0",
    ]


def test_main_rejects_segformer_summary_for_a_different_checkpoint(
    tmp_path, monkeypatch
):
    data_root, unet_checkpoint, segformer_checkpoint, summary, output_dir = _prepare_main_inputs(
        tmp_path
    )
    payload = json.loads(summary.read_text())
    payload["best_epoch"] = 2
    summary.write_text(json.dumps(payload))
    evaluate_calls = []
    monkeypatch.setattr(
        compare_module,
        "evaluate_model",
        lambda *args, **kwargs: evaluate_calls.append((args, kwargs)),
    )
    _set_main_argv(monkeypatch, data_root, unet_checkpoint, segformer_checkpoint, summary, output_dir)

    with pytest.raises(ValueError, match="best_epoch"):
        compare_module.main()

    assert evaluate_calls == []


def _staging_directory(tmp_path, name="staging"):
    staging_dir = tmp_path / name
    staging_dir.mkdir()
    (staging_dir / "new.txt").write_text("new")
    return staging_dir


def test_publish_staging_unlinks_existing_output_symlink_without_deleting_target(tmp_path):
    target = tmp_path / "target"
    target.mkdir()
    (target / "old.txt").write_text("old")
    output_dir = tmp_path / "comparison"
    output_dir.symlink_to(target, target_is_directory=True)
    staging_dir = _staging_directory(tmp_path)

    compare_module._publish_staging(staging_dir, output_dir)

    assert output_dir.is_dir()
    assert not output_dir.is_symlink()
    assert (output_dir / "new.txt").read_text() == "new"
    assert (target / "old.txt").read_text() == "old"
    assert not any(path.name.startswith(".comparison.backup-") for path in tmp_path.iterdir())


def test_publish_staging_replaces_dangling_output_symlink(tmp_path):
    output_dir = tmp_path / "comparison"
    output_dir.symlink_to(tmp_path / "missing-target", target_is_directory=True)
    staging_dir = _staging_directory(tmp_path)

    compare_module._publish_staging(staging_dir, output_dir)

    assert output_dir.is_dir()
    assert not output_dir.is_symlink()
    assert (output_dir / "new.txt").exists()


def test_publish_staging_recovers_existing_symlink_when_publish_fails(tmp_path, monkeypatch):
    target = tmp_path / "target"
    target.mkdir()
    sentinel = target / "sentinel.txt"
    sentinel.write_text("keep")
    output_dir = tmp_path / "comparison"
    output_dir.symlink_to(target, target_is_directory=True)
    staging_dir = _staging_directory(tmp_path)
    real_replace = compare_module.os.replace

    def fail_final_replace(source, destination):
        if Path(source) == staging_dir:
            raise OSError("publish failed")
        return real_replace(source, destination)

    monkeypatch.setattr(compare_module.os, "replace", fail_final_replace)

    with pytest.raises(OSError, match="publish failed"):
        compare_module._publish_staging(staging_dir, output_dir)

    assert output_dir.is_symlink()
    assert output_dir.resolve() == target
    assert sentinel.read_text() == "keep"


def test_publish_staging_recovers_when_final_replace_fails(tmp_path, monkeypatch):
    output_dir = tmp_path / "comparison"
    output_dir.mkdir()
    sentinel = output_dir / "sentinel.txt"
    sentinel.write_text("keep")
    staging_dir = _staging_directory(tmp_path)
    real_replace = compare_module.os.replace

    def fail_final_replace(source, destination):
        if Path(source) == staging_dir:
            raise OSError("publish failed")
        return real_replace(source, destination)

    monkeypatch.setattr(compare_module.os, "replace", fail_final_replace)

    with pytest.raises(OSError, match="publish failed"):
        compare_module._publish_staging(staging_dir, output_dir)

    assert sentinel.read_text() == "keep"
    assert not (output_dir / "new.txt").exists()


def test_publish_staging_rolls_back_when_backup_cleanup_fails(tmp_path, monkeypatch):
    output_dir = tmp_path / "comparison"
    output_dir.mkdir()
    sentinel = output_dir / "sentinel.txt"
    sentinel.write_text("keep")
    staging_dir = _staging_directory(tmp_path)
    real_remove_path = compare_module._remove_path

    def fail_backup_cleanup(path):
        if path.name.startswith(".comparison.backup-"):
            raise OSError("cleanup failed")
        return real_remove_path(path)

    monkeypatch.setattr(compare_module, "_remove_path", fail_backup_cleanup)

    with pytest.raises(OSError, match="cleanup failed"):
        compare_module._publish_staging(staging_dir, output_dir)

    assert sentinel.read_text() == "keep"
    assert not (output_dir / "new.txt").exists()
    assert (staging_dir / "new.txt").read_text() == "new"


def test_main_preserves_existing_output_when_model_evaluation_fails(tmp_path, monkeypatch):
    data_root, unet_checkpoint, segformer_checkpoint, summary, output_dir = _prepare_main_inputs(tmp_path)
    output_dir.mkdir()
    sentinel = output_dir / "sentinel.txt"
    sentinel.write_text("must survive")
    written_output_dirs = []
    _patch_main_evaluation(monkeypatch, ["sample"], written_output_dirs, fail_model="segformer_b0")
    _patch_main_panels(monkeypatch, ["sample"])
    _set_main_argv(monkeypatch, data_root, unet_checkpoint, segformer_checkpoint, summary, output_dir)

    with pytest.raises(RuntimeError, match="synthetic evaluation failure"):
        compare_module.main()

    assert sentinel.read_text() == "must survive"
    assert sorted(path.name for path in output_dir.iterdir()) == ["sentinel.txt"]


def test_main_preserves_existing_output_when_report_fails(tmp_path, monkeypatch):
    data_root, unet_checkpoint, segformer_checkpoint, summary, output_dir = _prepare_main_inputs(tmp_path)
    output_dir.mkdir()
    sentinel = output_dir / "sentinel.txt"
    sentinel.write_text("must survive")
    written_output_dirs = []
    _patch_main_evaluation(monkeypatch, ["sample"], written_output_dirs)
    _patch_main_panels(monkeypatch, ["sample"])
    monkeypatch.setattr(compare_module, "render_report", lambda _metrics: (_ for _ in ()).throw(RuntimeError("report failed")))
    _set_main_argv(monkeypatch, data_root, unet_checkpoint, segformer_checkpoint, summary, output_dir)

    with pytest.raises(RuntimeError, match="report failed"):
        compare_module.main()

    assert sentinel.read_text() == "must survive"
    assert sorted(path.name for path in output_dir.iterdir()) == ["sentinel.txt"]


def test_main_validates_checkpoint_existence_and_architecture_before_evaluation(tmp_path, monkeypatch):
    data_root = _write_data_root(tmp_path, ["sample"])
    unet_checkpoint = _write_checkpoint(tmp_path, "unet", "unet.pt")
    missing_segformer = tmp_path / "missing-segformer.pt"
    summary = tmp_path / "summary.json"
    summary.write_text(json.dumps({"model": "segformer_b0", "training_seconds": 1.0}))
    output_dir = tmp_path / "comparison"
    output_dir.mkdir()
    sentinel = output_dir / "sentinel.txt"
    sentinel.write_text("must survive")
    evaluate_calls = []
    monkeypatch.setattr(
        compare_module,
        "evaluate_model",
        lambda *args, **kwargs: evaluate_calls.append((args, kwargs)),
    )
    _set_main_argv(monkeypatch, data_root, unet_checkpoint, missing_segformer, summary, output_dir)

    with pytest.raises(FileNotFoundError, match="missing-segformer.pt"):
        compare_module.main()

    assert evaluate_calls == []
    assert sentinel.read_text() == "must survive"

    mismatched_segformer = _write_checkpoint(tmp_path, "unet", "mismatched-segformer.pt")
    _set_main_argv(monkeypatch, data_root, unet_checkpoint, mismatched_segformer, summary, output_dir)
    with pytest.raises(ValueError, match="contains model"):
        compare_module.main()

    assert evaluate_calls == []
    assert sentinel.read_text() == "must survive"


def test_missing_segformer_summary_is_optional(tmp_path):
    assert compare_module._read_segformer_training_seconds(tmp_path / "missing.json") is None


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [("best_epoch", 2, "best_epoch"), ("best_val_dice", 0.8, "best_val_dice")],
)
def test_segformer_summary_must_match_checkpoint_metadata(
    tmp_path, field, value, message
):
    data_root = _write_data_root(tmp_path)
    checkpoint = _write_checkpoint(tmp_path, "segformer_b0", epoch=3, val_dice=0.9)
    checkpoint_state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    summary_path = tmp_path / "summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "model": "segformer_b0",
                "training_seconds": 42.0,
                "best_epoch": 3,
                "best_val_dice": 0.9,
                "config": {
                    "model": "segformer_b0",
                    "data_root": str(data_root),
                    "checkpoint_dir": str(checkpoint.parent),
                    "img_size": 4,
                },
            }
        )
    )
    payload = json.loads(summary_path.read_text())
    payload[field] = value
    summary_path.write_text(json.dumps(payload))

    with pytest.raises(ValueError, match=message):
        compare_module._read_segformer_training_seconds(
            summary_path,
            checkpoint_state=checkpoint_state,
            checkpoint_path=checkpoint,
            data_root=data_root,
            img_size=4,
        )


def test_segformer_summary_must_match_checkpoint_dataset_and_image_size(tmp_path):
    data_root = _write_data_root(tmp_path)
    checkpoint = _write_checkpoint(tmp_path, "segformer_b0", epoch=3, val_dice=0.9)
    checkpoint_state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    summary_path = tmp_path / "summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "model": "segformer_b0",
                "training_seconds": 42.0,
                "best_epoch": 3,
                "best_val_dice": 0.9,
                "config": {
                    "model": "segformer_b0",
                    "data_root": str(tmp_path / "different-data"),
                    "checkpoint_dir": str(checkpoint.parent),
                    "img_size": 8,
                },
            }
        )
    )

    with pytest.raises(ValueError, match="data_root"):
        compare_module._read_segformer_training_seconds(
            summary_path,
            checkpoint_state=checkpoint_state,
            checkpoint_path=checkpoint,
            data_root=data_root,
            img_size=4,
        )


def test_segformer_summary_must_match_checkpoint_run_configuration(tmp_path):
    data_root = _write_data_root(tmp_path)
    checkpoint = _write_checkpoint(tmp_path, "segformer_b0", epoch=3, val_dice=0.9)
    checkpoint_state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    checkpoint_state["config"].update(
        {
            "data_root": str(data_root),
            "checkpoint_dir": str(checkpoint.parent),
            "img_size": 4,
            "batch_size": 8,
        }
    )
    torch.save(checkpoint_state, checkpoint)
    summary_path = tmp_path / "summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "model": "segformer_b0",
                "training_seconds": 42.0,
                "best_epoch": 3,
                "best_val_dice": 0.9,
                "config": {
                    "model": "segformer_b0",
                    "data_root": str(data_root),
                    "checkpoint_dir": str(checkpoint.parent),
                    "img_size": 4,
                    "batch_size": 2,
                },
            }
        )
    )

    with pytest.raises(ValueError, match="batch_size"):
        compare_module._read_segformer_training_seconds(
            summary_path,
            checkpoint_state=checkpoint_state,
            checkpoint_path=checkpoint,
            data_root=data_root,
            img_size=4,
        )


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ({"model": "unet", "training_seconds": 1.0}, "model"),
        ({"model": "segformer_b0", "training_seconds": -1.0}, "training_seconds"),
        ({"model": "segformer_b0", "training_seconds": float("nan")}, "training_seconds"),
        ({"model": "segformer_b0"}, "training_seconds"),
    ],
)
def test_segformer_summary_requires_model_and_finite_nonnegative_duration(tmp_path, payload, message):
    summary_path = tmp_path / "summary.json"
    summary_path.write_text(json.dumps(payload))

    with pytest.raises(ValueError, match=message):
        compare_module._read_segformer_training_seconds(summary_path)
