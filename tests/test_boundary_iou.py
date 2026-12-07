import numpy as np
import pytest

from scripts.evaluate_tta_validation import aggregate, boundary_iou


def test_boundary_iou_rejects_directed_match_overflow():
    # This shifted-rectangle case scored 12.0 with the old directed-match sum.
    gt = np.zeros((12, 12), dtype=np.uint8)
    gt[2:10, 2:10] = 255
    pred = np.zeros_like(gt)
    pred[2:10, 7:12] = 1
    score = boundary_iou(pred, gt, dilation_ratio=0.2)
    assert 0.0 <= score < 1.0


def test_boundary_iou_binarizes_masks_and_handles_empty_masks():
    gt = np.zeros((8, 10), dtype=np.uint8)
    gt[2:6, 3:8] = 1
    pred_255 = gt * 255
    assert boundary_iou(pred_255, gt) == pytest.approx(1.0)

    empty = np.zeros_like(gt)
    assert boundary_iou(empty, empty) == 1.0
    assert boundary_iou(gt, empty) == 0.0
    assert boundary_iou(empty, gt) == 0.0


@pytest.mark.parametrize("seed", range(10))
def test_boundary_iou_is_bounded_for_rectangular_random_masks(seed):
    rng = np.random.default_rng(seed)
    pred = rng.integers(0, 256, size=(9, 17), dtype=np.uint8)
    gt = rng.random((9, 17)) > 0.5
    score = boundary_iou(pred, gt, dilation_ratio=0.1)
    assert np.isfinite(score)
    assert 0.0 <= score <= 1.0


def test_boundary_iou_requires_matching_2d_masks():
    with pytest.raises(ValueError):
        boundary_iou(np.zeros((2, 3)), np.zeros((3, 2)))


def test_aggregation_averages_bounded_per_image_scores():
    rows = [
        {"glass_iou": 0.5, "dice": 0.5, "boundary_iou": boundary,
         "precision": 0.5, "recall": 0.5, "latency_ms": 10.0}
        for boundary in (0.25, 0.75)
    ]
    summary = aggregate(rows)
    assert summary["boundary_iou"] == pytest.approx(0.5)
    assert 0.0 <= summary["boundary_iou"] <= 1.0
