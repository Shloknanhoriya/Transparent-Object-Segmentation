"""Secure local/Hugging Face checkpoint loading for deployment."""

import hashlib
import hmac
import os
from functools import lru_cache
from pathlib import Path
from typing import Optional, Union

import segmentation_models_pytorch as smp
import torch
from huggingface_hub import hf_hub_download

HF_REPO_ID = "shloknanhoriya/GlassSeg-AI"
HF_FILENAME = "glassseg_corrected_v1.pth"
HF_SHA256 = "76d185e3cbce6387407549485c7752297dd10c7fbe1a0bf455cb28e3a796cf49"
DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[2] / "outputs" / "deployment" / HF_FILENAME

PathLike = Union[str, Path]


class ModelLoadError(RuntimeError):
    """A safe, user-presentable model loading error."""


class ModelAuthenticationError(ModelLoadError):
    """Hugging Face authentication or repository access failed."""


class ModelDownloadError(ModelLoadError):
    """Model download failed or returned an unreadable file."""


class ChecksumMismatchError(ModelLoadError):
    """Downloaded weights did not match the pinned checksum."""


def _read_streamlit_token() -> Optional[str]:
    """Read a token without propagating Streamlit configuration errors."""
    try:
        import streamlit as st

        token = st.secrets.get("HF_TOKEN")
    except Exception:
        return None
    return token.strip() if isinstance(token, str) and token.strip() else None


def get_hf_token() -> Optional[str]:
    """Get HF_TOKEN from the environment, then Streamlit secrets."""
    token = os.environ.get("HF_TOKEN")
    if token and token.strip():
        return token.strip()
    return _read_streamlit_token()


def file_sha256(path: PathLike) -> str:
    """Hash a file in bounded-size chunks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_checksum(path: PathLike, expected_sha256: str = HF_SHA256) -> None:
    """Raise before model loading if a downloaded file fails verification."""
    actual = file_sha256(path)
    if not hmac.compare_digest(actual, expected_sha256):
        raise ChecksumMismatchError(
            "Downloaded model weights failed SHA256 verification and were not loaded."
        )


def _is_authentication_error(error: Exception) -> bool:
    response = getattr(error, "response", None)
    if getattr(response, "status_code", None) in (401, 403):
        return True
    auth_types = {"GatedRepoError", "RepositoryNotFoundError"}
    return any(cls.__name__ in auth_types for cls in type(error).__mro__)


@lru_cache(maxsize=1)
def _download_and_verify() -> Path:
    """Reuse the verified Hub artifact; Hub also provides persistent file caching."""
    token = get_hf_token()
    if token is None:
        raise ModelLoadError(
            "Model weights are not available locally. Configure HF_TOKEN in the "
            "environment or Streamlit secrets to download the private model."
        )

    try:
        downloaded = hf_hub_download(
            repo_id=HF_REPO_ID,
            filename=HF_FILENAME,
            repo_type="model",
            token=token,
        )
    except Exception as error:
        if _is_authentication_error(error):
            raise ModelAuthenticationError(
                "Hugging Face authentication failed. Check HF_TOKEN access to the "
                "private model repository."
            ) from None
        raise ModelDownloadError(
            "Could not download model weights. Check network access and repository "
            "availability, then try again."
        ) from None

    path = Path(downloaded)
    try:
        verify_checksum(path, HF_SHA256)
    except ChecksumMismatchError:
        raise
    except OSError:
        raise ModelDownloadError("Downloaded model weights could not be read.") from None
    return path


def resolve_model_path(checkpoint_path: Optional[PathLike] = None) -> Path:
    """Prefer an existing local checkpoint, otherwise get verified Hub weights."""
    if checkpoint_path is None:
        configured = os.environ.get("GLASSSEG_MODEL_PATH") or str(DEFAULT_MODEL_PATH)
    else:
        configured = str(checkpoint_path)
    local_path = Path(configured).expanduser()

    if local_path.is_file():
        return local_path
    if local_path.exists():
        raise ModelLoadError(f"Model checkpoint path is not a file: {local_path}")
    return _download_and_verify()


def clear_download_cache() -> None:
    """Clear the in-process path cache, not Hugging Face's persistent files."""
    _download_and_verify.cache_clear()


def load_model_cpu(checkpoint_path: Optional[PathLike] = None):
    """Resolve verified weights and construct the unchanged model on CPU."""
    path = resolve_model_path(checkpoint_path)
    try:
        model = smp.DeepLabV3Plus(
            encoder_name="resnet50",
            encoder_weights=None,
            in_channels=3,
            classes=2,
        )
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        state_dict = (
            checkpoint["model_state_dict"]
            if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint
            else checkpoint
        )
        model.load_state_dict(state_dict, strict=True)
        model.to("cpu")
        model.eval()
    except Exception:
        raise ModelLoadError(
            "The model checkpoint could not be loaded. Check that it contains "
            "compatible GlassSeg weights."
        ) from None
    return model
