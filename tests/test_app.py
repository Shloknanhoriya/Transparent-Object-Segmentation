from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from streamlit.testing.v1 import AppTest

from web import app


@pytest.fixture(autouse=True)
def clear_caches():
    app.ImageCache.clear()
    app.CachedModel.clear_cache()
    yield
    app.ImageCache.clear()
    app.CachedModel.clear_cache()


def test_preprocessing_normalizes_rgb_without_mutating_input():
    image = np.full((8, 10, 3), [255, 128, 0], dtype=np.uint8)
    original = image.copy()
    tensor = app.preprocess_image_for_inference(image)

    assert tensor.shape == (1, 3, 512, 512)
    assert tensor.dtype == torch.float32
    np.testing.assert_array_equal(image, original)
    for channel, value in enumerate((255, 128, 0)):
        expected = (value / 255.0 - app.MEAN[channel]) / app.STD[channel]
        assert tensor[0, channel, 0, 0].item() == pytest.approx(expected, rel=1e-5)


def test_image_validation_checks_contents_size_dimensions_and_channels(monkeypatch):
    rgb = np.zeros((4, 6, 3), dtype=np.uint8)
    assert app.validate_image(rgb, 100) == (True, "Valid")
    assert app.validate_image(np.zeros((4, 6, 4), dtype=np.uint8), 100)[0]
    assert not app.validate_image(None, 100)[0]
    assert not app.validate_image(rgb, app.MAX_IMAGE_SIZE + 1)[0]
    assert not app.validate_image(np.zeros((4, 6), dtype=np.uint8), 100)[0]
    monkeypatch.setattr(app, "MAX_DIMENSION", 5)
    assert not app.validate_image(rgb, 100)[0]


def test_inference_cache_separates_mode_and_checkpoint(monkeypatch):
    calls = []

    def fake_predict(image, model, preprocess, mode):
        calls.append(mode)
        return {"mode": mode, "foreground_probability": np.zeros((2, 2))}

    monkeypatch.setattr(app.CachedModel, "get_model", lambda path: object())
    monkeypatch.setattr(app, "predict_with_tta", fake_predict)
    image = np.zeros((4, 6, 3), dtype=np.uint8)

    first = app.run_inference(image, "model-a", "fast")
    assert app.run_inference(image, "model-a", "fast") is first
    app.run_inference(image, "model-a", "precision")
    app.run_inference(image, "model-b", "fast")
    assert calls == ["fast", "precision", "fast"]


def test_model_instance_is_reused(monkeypatch):
    loaded_model = object()
    load = Mock(return_value=loaded_model)
    monkeypatch.setattr(app, "load_model_cpu", load)

    assert app.CachedModel.get_model("model-a") is loaded_model
    assert app.CachedModel.get_model("model-a") is loaded_model
    load.assert_called_once_with(Path("model-a"))


def test_session_state_defaults_and_experimental_tta_label():
    app_path = Path(__file__).parents[1] / "web" / "app.py"
    result = AppTest.from_file(str(app_path), default_timeout=15).run()
    assert not result.exception

    mode = next(radio for radio in result.radio if radio.label == "Inference Mode")
    assert mode.value == "Fast"
    assert list(mode.options) == ["Fast", "Experimental TTA"]
    assert result.session_state["threshold"] == 0.5
    assert result.session_state["alpha"] == 0.5
    assert not result.session_state["refine_mask"]

    mode.set_value("Experimental TTA")
    threshold = next(s for s in result.slider if s.label == "Classification Threshold")
    threshold.set_value(0.75)
    refine = next(c for c in result.checkbox if c.label == "Apply Mask Refinement")
    refine.set_value(True)
    result.run()

    assert not result.exception
    assert result.session_state["threshold"] == 0.75
    assert result.session_state["refine_mask"]
    assert next(r for r in result.radio if r.label == "Inference Mode").value == "Experimental TTA"
