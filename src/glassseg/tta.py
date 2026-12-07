"""Sequential test-time augmentation and probability postprocessing."""
from typing import Callable, Dict, Iterator, Tuple

import cv2
import numpy as np
import torch

from .postprocessing import morphological_refine

TTA_TRANSFORMS = ("identity", "horizontal_flip", "rotate_90", "rotate_270")


def apply_tta(image: np.ndarray, transform: str) -> np.ndarray:
    """Transform an RGB image (or any HxW array)."""
    if transform == "identity":
        return image
    if transform == "horizontal_flip":
        return np.ascontiguousarray(np.flip(image, axis=1))
    if transform == "rotate_90":
        return np.ascontiguousarray(np.rot90(image, k=-1))
    if transform == "rotate_270":
        return np.ascontiguousarray(np.rot90(image, k=1))
    raise ValueError(f"Unknown TTA transform: {transform}")


def invert_tta(probability: np.ndarray, transform: str) -> np.ndarray:
    """Restore a foreground probability map to the original orientation."""
    if transform == "identity":
        return probability
    if transform == "horizontal_flip":
        return np.ascontiguousarray(np.flip(probability, axis=1))
    if transform == "rotate_90":
        return np.rot90(probability, k=1)
    if transform == "rotate_270":
        return np.rot90(probability, k=-1)
    raise ValueError(f"Unknown TTA transform: {transform}")


def iter_tta(image: np.ndarray, precision: bool) -> Iterator[Tuple[str, np.ndarray]]:
    """Yield one view at a time; never batch augmented inputs."""
    for name in TTA_TRANSFORMS if precision else TTA_TRANSFORMS[:1]:
        yield name, apply_tta(image, name)


def average_probabilities(probabilities) -> np.ndarray:
    """Fuse probabilities sequentially without retaining individual maps."""
    fused = None
    count = 0
    for probability in probabilities:
        if probability.ndim != 2:
            raise ValueError("Expected a 2D foreground probability map")
        if fused is None:
            fused = np.zeros_like(probability, dtype=np.float32)
        elif probability.shape != fused.shape:
            raise ValueError("All probability maps must have the same shape")
        fused += probability
        count += 1
    if count == 0:
        raise ValueError("At least one probability map is required")
    return fused / count


def postprocess_probability(
    probability: np.ndarray,
    threshold: float = 0.5,
    refine: bool = False,
    refinement_strength: float = 0.5,
    output_size: Tuple[int, int] = None,
) -> np.ndarray:
    """Threshold fused probabilities, then optionally refine and resize.

    output_size is (width, height), matching OpenCV. Nearest-neighbor resizing
    preserves binary values and the original image dimensions.
    """
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1")
    mask = (probability >= threshold).astype(np.uint8)
    if refine and refinement_strength > 0:
        mask = morphological_refine(mask, strength=refinement_strength)
    if output_size is not None and (mask.shape[1], mask.shape[0]) != tuple(output_size):
        mask = cv2.resize(mask, tuple(output_size), interpolation=cv2.INTER_NEAREST)
    return mask


@torch.inference_mode()
def predict_with_tta(
    image: np.ndarray,
    model,
    preprocess: Callable[[np.ndarray], torch.Tensor],
    device: str = "cpu",
    mode: str = "fast",
) -> Dict:
    """Run Fast or four-view Experimental TTA inference with sequential fusion.

    Timing includes preprocessing, model forward passes, inversion and fusion;
    it excludes disk I/O, visualization, thresholding and refinement.
    """
    import time

    if mode not in ("fast", "precision"):
        raise ValueError("mode must be 'fast' or 'precision'")
    start = time.perf_counter()
    probability = average_probabilities(
        invert_tta(
            torch.softmax(model(preprocess(view).to(device))[0], dim=0)[1]
            .detach().cpu().numpy(),
            name,
        )
        for name, view in iter_tta(image, mode == "precision")
    )
    return {
        "foreground_probability": probability,
        "prediction": postprocess_probability(probability),
        "foreground_coverage": float(np.mean(probability >= 0.5) * 100),
        "latency_ms": (time.perf_counter() - start) * 1000,
        "mode": mode,
        "augmentations": TTA_TRANSFORMS if mode == "precision" else TTA_TRANSFORMS[:1],
    }
