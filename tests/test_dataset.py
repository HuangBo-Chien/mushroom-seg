import albumentations as A
import cv2
import numpy as np
import pytest
from albumentations.pytorch import ToTensorV2

import dataset as dataset_module
import utils as utils_module
from dataset import MushroomSegDataset


def _write_data_root(tmp_path, image_shape=(3, 4), mask_shape=None, mask_value=255):
    data_root = tmp_path / "data"
    (data_root / "images").mkdir(parents=True)
    (data_root / "masks").mkdir()
    image = np.full((*image_shape, 3), 80, dtype=np.uint8)
    mask = np.full(mask_shape or image_shape, mask_value, dtype=np.uint8)
    assert cv2.imwrite(str(data_root / "images" / "sample.jpg"), image)
    assert cv2.imwrite(str(data_root / "masks" / "sample_mask.png"), mask)
    return data_root


@pytest.mark.parametrize(
    "names",
    [
        (),
        {"sample"},
        iter(["sample"]),
        [],
        [""],
        ["sample name"],
        ["folder/sample"],
        [r"folder\sample"],
        ["/absolute"],
        ["sample.jpg"],
        ["sample", "sample"],
    ],
)
def test_dataset_name_validator_rejects_invalid_values(names):
    with pytest.raises(ValueError):
        utils_module.validate_dataset_names(names, "validation split")


def test_dataset_name_validator_accepts_unique_simple_names():
    names = ["sample_a", "sample_b"]

    assert utils_module.validate_dataset_names(names, "validation split") == names


def test_dataset_name_validator_error_does_not_repeat_names(tmp_path):
    with pytest.raises(ValueError) as error:
        MushroomSegDataset(tmp_path, ["sample name"])

    assert str(error.value) == "dataset names must not contain whitespace: 'sample name'"


def test_dataset_accepts_a_legitimate_all_zero_mask(tmp_path):
    data_root = _write_data_root(tmp_path, mask_value=0)
    transform = A.Compose([ToTensorV2()])
    dataset = MushroomSegDataset(data_root, ["sample"], transform)

    image, mask = dataset[0]

    assert image.shape == (3, 3, 4)
    assert mask.shape == (1, 3, 4)
    assert mask.sum().item() == 0


@pytest.mark.parametrize("invalid_mask", ["missing", "unreadable", "mismatched"])
def test_dataset_rejects_invalid_masks_instead_of_using_zero_targets(tmp_path, invalid_mask):
    data_root = _write_data_root(tmp_path)
    mask_path = data_root / "masks" / "sample_mask.png"
    if invalid_mask == "missing":
        mask_path.unlink()
    elif invalid_mask == "unreadable":
        mask_path.write_bytes(b"not a mask")
    else:
        assert cv2.imwrite(str(mask_path), np.zeros((2, 4), dtype=np.uint8))

    dataset = MushroomSegDataset(data_root, ["sample"], A.Compose([ToTensorV2()]))

    expected_exception = FileNotFoundError if invalid_mask == "missing" else ValueError
    with pytest.raises(expected_exception, match="Mask|mask|dimensions"):
        dataset[0]


def test_validate_dataset_files_accepts_matching_nonempty_all_zero_assets(tmp_path):
    data_root = _write_data_root(tmp_path, mask_value=0)

    dataset_module.validate_dataset_files(data_root, ["sample"], "training split")


@pytest.mark.parametrize("missing_kind", ["image", "mask"])
def test_validate_dataset_files_rejects_missing_assets(tmp_path, missing_kind):
    data_root = _write_data_root(tmp_path)
    path = (
        data_root / "images" / "sample.jpg"
        if missing_kind == "image"
        else data_root / "masks" / "sample_mask.png"
    )
    path.unlink()

    with pytest.raises(FileNotFoundError, match="not found"):
        dataset_module.validate_dataset_files(data_root, ["sample"], "training split")


def test_validate_dataset_files_rejects_unreadable_image(tmp_path):
    data_root = _write_data_root(tmp_path)
    (data_root / "images" / "sample.jpg").write_bytes(b"not an image")

    with pytest.raises(ValueError, match="Could not read image"):
        dataset_module.validate_dataset_files(data_root, ["sample"], "training split")


def test_validate_dataset_files_rejects_empty_image(tmp_path):
    data_root = _write_data_root(tmp_path)
    (data_root / "images" / "sample.jpg").write_bytes(b"")

    with pytest.raises(ValueError, match="Image file is empty"):
        dataset_module.validate_dataset_files(data_root, ["sample"], "training split")


def test_validate_dataset_files_rejects_unreadable_mask(tmp_path):
    data_root = _write_data_root(tmp_path)
    (data_root / "masks" / "sample_mask.png").write_bytes(b"not a mask")

    with pytest.raises(ValueError, match="Could not read mask"):
        dataset_module.validate_dataset_files(data_root, ["sample"], "training split")


def test_validate_dataset_files_rejects_empty_mask(tmp_path):
    data_root = _write_data_root(tmp_path)
    (data_root / "masks" / "sample_mask.png").write_bytes(b"")

    with pytest.raises(ValueError, match="Mask file is empty"):
        dataset_module.validate_dataset_files(data_root, ["sample"], "training split")


def test_validate_dataset_files_rejects_dimension_mismatch(tmp_path):
    data_root = _write_data_root(tmp_path, image_shape=(3, 4), mask_shape=(2, 4))

    with pytest.raises(ValueError, match="dimensions"):
        dataset_module.validate_dataset_files(data_root, ["sample"], "training split")
