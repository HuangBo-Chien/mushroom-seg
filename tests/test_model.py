import pytest
import torch

import model
from model import build_model


@pytest.mark.parametrize(
    ("model_name", "expected_architecture"),
    [("unet", "Unet"), ("segformer_b0", "SegFormerBinary")],
)
def test_model_outputs_finite_logits_with_expected_shape(model_name, expected_architecture):
    model = build_model(model_name, pretrained=False)
    model.eval()
    assert model.__class__.__name__ == expected_architecture

    generator = torch.Generator().manual_seed(0)
    inputs = torch.randn((1, 3, 128, 160), generator=generator)

    with torch.no_grad():
        logits = model(inputs)

    assert logits.shape == (1, 1, 128, 160)
    assert torch.isfinite(logits).all()


def test_unsupported_model_raises_value_error():
    with pytest.raises(ValueError, match="Unsupported model"):
        build_model("unsupported")


def test_load_checkpoint_builds_without_pretrained_weights(tmp_path, monkeypatch):
    calls = []

    class DummyModel(torch.nn.Module):
        pass

    def fake_build_model(model_name, pretrained=True):
        calls.append((model_name, pretrained))
        return DummyModel()

    monkeypatch.setattr(model, "build_model", fake_build_model)
    checkpoint = tmp_path / "model.pt"
    torch.save({"model": {}, "config": {}}, checkpoint)

    loaded, _ = model.load_checkpoint(checkpoint, "unet", torch.device("cpu"))

    assert calls == [("unet", False)]
    assert not loaded.training


def test_load_checkpoint_rejects_non_mapping_model_state(tmp_path, monkeypatch):
    monkeypatch.setattr(model, "build_model", lambda *args, **kwargs: pytest.fail("model was built"))
    checkpoint = tmp_path / "invalid.pt"
    torch.save({"model": []}, checkpoint)

    with pytest.raises(ValueError, match="invalid model state"):
        model.load_checkpoint(checkpoint, "unet", torch.device("cpu"))


@pytest.mark.parametrize("config", [[], "unet", None])
def test_load_checkpoint_rejects_non_mapping_config_before_building(tmp_path, monkeypatch, config):
    monkeypatch.setattr(model, "build_model", lambda *args, **kwargs: pytest.fail("model was built"))
    checkpoint = tmp_path / "invalid-config.pt"
    torch.save({"model": {}, "config": config}, checkpoint)

    with pytest.raises(ValueError, match="config must be a mapping"):
        model.load_checkpoint(checkpoint, "unet", torch.device("cpu"))


def test_checkpoint_model_name_accepts_legacy_mapping_without_model(tmp_path):
    checkpoint = tmp_path / "legacy.pt"
    state = {"model": {}, "config": {"epochs": 20}}

    assert model.checkpoint_model_name(state, checkpoint) == "unet"


@pytest.mark.parametrize("config", [[], "unet", None])
def test_checkpoint_model_name_rejects_non_mapping_config(tmp_path, config):
    checkpoint = tmp_path / "invalid-config.pt"

    with pytest.raises(ValueError, match="config must be a mapping"):
        model.checkpoint_model_name({"config": config}, checkpoint)


@pytest.mark.parametrize("model_metadata", [None, 1, "unsupported"])
def test_checkpoint_model_name_rejects_invalid_model_metadata(tmp_path, model_metadata):
    checkpoint = tmp_path / "invalid-model.pt"

    with pytest.raises(ValueError, match="config model"):
        model.checkpoint_model_name({"config": {"model": model_metadata}}, checkpoint)


@pytest.mark.parametrize("model_metadata", [None, 1, "unsupported"])
def test_load_checkpoint_rejects_invalid_model_metadata_before_building(
    tmp_path,
    monkeypatch,
    model_metadata,
):
    monkeypatch.setattr(model, "build_model", lambda *args, **kwargs: pytest.fail("model was built"))
    checkpoint = tmp_path / "invalid-model.pt"
    torch.save({"model": {}, "config": {"model": model_metadata}}, checkpoint)

    with pytest.raises(ValueError, match="config model"):
        model.load_checkpoint(checkpoint, "unet", torch.device("cpu"))


def test_load_checkpoint_accepts_legacy_mapping_without_model_without_pretrained_build(tmp_path, monkeypatch):
    calls = []

    class DummyModel(torch.nn.Module):
        pass

    def fake_build_model(model_name, pretrained=True):
        calls.append((model_name, pretrained))
        return DummyModel()

    monkeypatch.setattr(model, "build_model", fake_build_model)
    checkpoint = tmp_path / "legacy.pt"
    torch.save({"model": {}, "config": {"epochs": 20}}, checkpoint)

    loaded, _ = model.load_checkpoint(checkpoint, "unet", torch.device("cpu"))

    assert isinstance(loaded, DummyModel)
    assert calls == [("unet", False)]


def test_load_checkpoint_uses_preloaded_state_without_reading(tmp_path, monkeypatch):
    class DummyModel(torch.nn.Module):
        pass

    checkpoint = tmp_path / "preloaded.pt"
    checkpoint.write_bytes(b"not read")
    checkpoint_state = {"model": {}, "config": {"model": "unet"}}
    monkeypatch.setattr(model, "build_model", lambda *args, **kwargs: DummyModel())
    monkeypatch.setattr(model.torch, "load", lambda *args, **kwargs: pytest.fail("checkpoint was read"))

    loaded, state = model.load_checkpoint(
        checkpoint,
        "unet",
        torch.device("cpu"),
        checkpoint_state=checkpoint_state,
    )

    assert isinstance(loaded, DummyModel)
    assert state is checkpoint_state


def test_load_checkpoint_wraps_torch_load_errors(tmp_path, monkeypatch):
    checkpoint = tmp_path / "corrupt.pt"
    checkpoint.write_bytes(b"corrupt")
    monkeypatch.setattr(
        model.torch,
        "load",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("corrupt checkpoint")),
    )

    with pytest.raises(ValueError, match="Could not read checkpoint"):
        model.load_checkpoint(checkpoint, "unet", torch.device("cpu"))


def test_pretrained_segformer_uses_checkpoint_config(monkeypatch):
    import transformers

    calls = []
    semantic_configs = []
    copied_states = []

    class FakeConfig:
        def __init__(self):
            calls.append("default_config")

        @classmethod
        def from_pretrained(cls, checkpoint):
            calls.append(("config", checkpoint))
            config = cls.__new__(cls)
            config.num_labels = 2
            config.id2label = {0: "background", 1: "foreground"}
            config.label2id = {"background": 0, "foreground": 1}
            return config

    class FakeBackbone:
        def state_dict(self):
            return {"encoder.weight": torch.ones(1)}

        def load_state_dict(self, state):
            copied_states.append(state)

    class FakeClassification:
        def __init__(self):
            self.segformer = FakeBackbone()

        @classmethod
        def from_pretrained(cls, checkpoint):
            calls.append(("classification", checkpoint))
            return cls()

    class FakeSemanticSegmentation:
        def __init__(self, config):
            semantic_configs.append(config)
            self.segformer = FakeBackbone()

    monkeypatch.setattr(transformers, "SegformerConfig", FakeConfig)
    monkeypatch.setattr(transformers, "SegformerForImageClassification", FakeClassification)
    monkeypatch.setattr(transformers, "SegformerForSemanticSegmentation", FakeSemanticSegmentation)

    model.SegFormerBinary(pretrained=True)

    assert calls == [("config", model.SEGFORMER_CHECKPOINT), ("classification", model.SEGFORMER_CHECKPOINT)]
    assert semantic_configs[0].num_labels == 1
    assert semantic_configs[0].id2label == {0: "mushroom_skirt"}
    assert semantic_configs[0].label2id == {"mushroom_skirt": 0}
    assert copied_states == [{"encoder.weight": torch.ones(1)}]
