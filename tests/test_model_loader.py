import hashlib
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from huggingface_hub.utils import HfHubHTTPError
from requests import Response

from src.glassseg import model_loader


@pytest.fixture(autouse=True)
def clear_download_cache():
    model_loader.clear_download_cache()
    yield
    model_loader.clear_download_cache()


def test_existing_local_weights_skip_token_and_download(monkeypatch, tmp_path):
    weights = tmp_path / "local.pth"
    weights.write_bytes(b"local weights")
    download = Mock()
    monkeypatch.setattr(model_loader, "hf_hub_download", download)
    monkeypatch.setattr(
        model_loader, "_read_streamlit_token",
        Mock(side_effect=AssertionError("must not read secrets")),
    )

    assert model_loader.resolve_model_path(weights) == weights
    download.assert_not_called()


def test_download_verifies_checksum_and_reuses_verified_path(monkeypatch, tmp_path):
    payload = b"verified test weights"
    downloaded = tmp_path / "cached.pth"
    downloaded.write_bytes(payload)
    missing_local = tmp_path / "missing.pth"
    monkeypatch.setenv("HF_TOKEN", "unit-test-token")
    monkeypatch.setattr(model_loader, "HF_SHA256", hashlib.sha256(payload).hexdigest())
    download = Mock(return_value=str(downloaded))
    monkeypatch.setattr(model_loader, "hf_hub_download", download)

    first = model_loader.resolve_model_path(missing_local)
    second = model_loader.resolve_model_path(missing_local)

    assert first == second == downloaded
    download.assert_called_once_with(
        repo_id="shloknanhoriya/GlassSeg-AI",
        filename="glassseg_corrected_v1.pth",
        repo_type="model",
        token="unit-test-token",
    )


def test_environment_token_precedes_streamlit_secrets(monkeypatch):
    fake_streamlit = SimpleNamespace(secrets={"HF_TOKEN": "secret-test-token"})
    monkeypatch.setitem(sys.modules, "streamlit", fake_streamlit)
    monkeypatch.setenv("HF_TOKEN", "environment-test-token")
    assert model_loader.get_hf_token() == "environment-test-token"
    monkeypatch.delenv("HF_TOKEN")
    assert model_loader.get_hf_token() == "secret-test-token"


def test_missing_token_is_graceful_and_does_not_download(monkeypatch, tmp_path):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr(model_loader, "_read_streamlit_token", lambda: None)
    download = Mock()
    monkeypatch.setattr(model_loader, "hf_hub_download", download)

    with pytest.raises(model_loader.ModelLoadError, match="HF_TOKEN"):
        model_loader.resolve_model_path(tmp_path / "missing.pth")
    download.assert_not_called()


def test_authentication_error_is_safe(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_TOKEN", "private-test-token")
    response = Response()
    response.status_code = 401
    error = HfHubHTTPError("denied", response=response)
    monkeypatch.setattr(model_loader, "hf_hub_download", Mock(side_effect=error))

    with pytest.raises(model_loader.ModelAuthenticationError) as caught:
        model_loader.resolve_model_path(tmp_path / "missing.pth")
    assert "private-test-token" not in str(caught.value)


def test_network_error_does_not_leak_token(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_TOKEN", "private-test-token")
    error = ConnectionError("network failed for private-test-token")
    monkeypatch.setattr(model_loader, "hf_hub_download", Mock(side_effect=error))

    with pytest.raises(model_loader.ModelDownloadError) as caught:
        model_loader.resolve_model_path(tmp_path / "missing.pth")
    assert "private-test-token" not in str(caught.value)


def test_checksum_mismatch_blocks_torch_load(monkeypatch, tmp_path):
    downloaded = tmp_path / "cached.pth"
    downloaded.write_bytes(b"corrupt")
    monkeypatch.setenv("HF_TOKEN", "unit-test-token")
    monkeypatch.setattr(model_loader, "hf_hub_download", Mock(return_value=downloaded))
    torch_load = Mock()
    monkeypatch.setattr(model_loader.torch, "load", torch_load)

    with pytest.raises(model_loader.ChecksumMismatchError):
        model_loader.load_model_cpu(tmp_path / "missing.pth")
    torch_load.assert_not_called()


def test_cpu_model_load_disables_pretrained_download(monkeypatch, tmp_path):
    weights = tmp_path / "local.pth"
    weights.write_bytes(b"local")
    model = Mock()
    constructor = Mock(return_value=model)
    torch_load = Mock(return_value={"model_state_dict": {"weight": "value"}})
    monkeypatch.setattr(model_loader.smp, "DeepLabV3Plus", constructor)
    monkeypatch.setattr(model_loader.torch, "load", torch_load)

    assert model_loader.load_model_cpu(weights) is model
    constructor.assert_called_once_with(
        encoder_name="resnet50", encoder_weights=None, in_channels=3, classes=2
    )
    assert torch_load.call_args.kwargs == {"map_location": "cpu", "weights_only": True}
    model.load_state_dict.assert_called_once_with({"weight": "value"}, strict=True)
    model.to.assert_called_once_with("cpu")
    model.eval.assert_called_once_with()
