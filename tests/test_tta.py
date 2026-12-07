from unittest.mock import patch

import numpy as np
import pytest
import torch

from src.glassseg.tta import (
    TTA_TRANSFORMS, apply_tta, average_probabilities, invert_tta,
    postprocess_probability, predict_with_tta,
)


@pytest.mark.parametrize("transform", TTA_TRANSFORMS)
def test_inverse_transforms_restore_nonsquare_input(transform):
    image = np.arange(3 * 5 * 3, dtype=np.uint8).reshape(3, 5, 3)
    transformed = apply_tta(image, transform)
    probability = transformed[:, :, 0].astype(np.float32)
    restored = invert_tta(probability, transform)
    np.testing.assert_array_equal(restored, image[:, :, 0])
    assert restored.shape == (3, 5)


def test_sequential_probability_fusion_and_threshold():
    maps = [np.full((3, 5), value, dtype=np.float32) for value in (0.2, 0.8, 0.4, 0.6)]
    fused = average_probabilities(iter(maps))
    np.testing.assert_allclose(fused, 0.5)
    assert postprocess_probability(fused, threshold=0.5).all()
    assert not postprocess_probability(fused, threshold=0.55).any()
    with pytest.raises(ValueError):
        average_probabilities([])


def test_refinement_follows_fusion_and_threshold_and_preserves_size():
    probability = np.array([[0.2, 0.8, 0.4], [0.6, 0.1, 0.9]], dtype=np.float32)
    with patch("src.glassseg.tta.morphological_refine", side_effect=lambda mask, strength: mask) as refine:
        mask = postprocess_probability(probability, 0.5, True, 0.5, output_size=(6, 4))
    np.testing.assert_array_equal(refine.call_args.args[0], [[0, 1, 0], [1, 0, 1]])
    assert mask.shape == (4, 6)
    assert set(np.unique(mask)) <= {0, 1}


def test_morphological_refinement_removes_noise_and_stays_binary():
    from src.glassseg.postprocessing import morphological_refine

    mask = np.zeros((32, 32), dtype=np.uint8)
    mask[8:24, 8:24] = 1
    mask[1, 1] = 1
    refined = morphological_refine(mask, strength=0.5)
    assert refined.shape == mask.shape
    assert set(np.unique(refined)) <= {0, 1}
    assert refined[1, 1] == 0
    assert refined[16, 16] == 1


class OrientationModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.shapes = []

    def forward(self, tensor):
        self.shapes.append(tuple(tensor.shape[-2:]))
        return torch.cat((-tensor, tensor), dim=1)


def preprocess(image):
    return torch.from_numpy(image.copy()).permute(2, 0, 1).float().unsqueeze(0)


def test_precision_runs_sequential_views_and_restores_probability_orientation():
    image = np.arange(3 * 5, dtype=np.float32).reshape(3, 5, 1) / 30
    model = OrientationModel()
    fast = predict_with_tta(image, model, preprocess, mode="fast")
    precision = predict_with_tta(image, model, preprocess, mode="precision")
    expected = torch.sigmoid(2 * torch.from_numpy(image[:, :, 0])).numpy()
    np.testing.assert_allclose(fast["foreground_probability"], expected, atol=1e-6)
    np.testing.assert_allclose(precision["foreground_probability"], expected, atol=1e-6)
    assert model.shapes == [(3, 5), (3, 5), (3, 5), (5, 3), (5, 3)]
    assert precision["mode"] == "precision"


def test_invalid_mode_is_rejected():
    with pytest.raises(ValueError):
        predict_with_tta(np.zeros((2, 3, 1)), OrientationModel(), preprocess, mode="unknown")
