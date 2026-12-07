"""
Postprocessing for glass segmentation masks.

Provides optional boundary refinement using morphological operations
and connected-component filtering while preserving thin boundaries
and multiple transparent objects.
"""

import cv2
import numpy as np
from typing import Tuple, Optional


def morphological_refine(
    mask: np.ndarray,
    strength: float = 0.5,
    preserve_boundary: bool = True
) -> np.ndarray:
    """Refine mask using conservative morphological operations.

    Uses opening and closing with kernel size controlled by strength.
    Small connected components can be removed to clean up noise.

    Args:
        mask: Binary mask (0/1 or 0/255) at 512x512 or original size
        strength: Refinement strength (0.0 = no refinement, 1.0 = aggressive)
        preserve_boundary: If True, uses smaller kernels to preserve thin edges

    Returns:
        Refined binary mask at same size as input
    """
    if strength <= 0:
        return mask.copy()

    # Ensure binary mask
    mask_bin = (mask > 0).astype(np.uint8)

    # Kernel size: 1, 3, 5, 7 for strength 0.1, 0.3, 0.5, 0.7, 0.9
    if preserve_boundary:
        # Smaller kernels to preserve thin boundaries
        kernel_size = int(1 + strength * 6)
    else:
        kernel_size = int(1 + strength * 10)

    # Ensure odd kernel size
    if kernel_size % 2 == 0:
        kernel_size += 1

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))

    # Morphological opening (erode then dilate) - removes small noise
    opened = cv2.morphologyEx(mask_bin, cv2.MORPH_OPEN, kernel, iterations=1)

    # Morphological closing (dilate then erode) - fills small holes
    refined = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel, iterations=1)

    return refined


def filter_small_components(
    mask: np.ndarray,
    min_area: int = 100,
    keep_largest: bool = False
) -> np.ndarray:
    """Filter small connected components from a binary mask.

    Args:
        mask: Binary mask (0/1 or 0/255)
        min_area: Minimum component area to keep (in pixels)
        keep_largest: If True, keep only the largest component

    Returns:
        Filtered binary mask
    """
    # Ensure binary mask (0/1)
    mask_bin = (mask > 0).astype(np.uint8)

    # Find connected components
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask_bin, connectivity=8)

    if num_labels <= 1:
        return mask_bin

    # Sort components by area (descending)
    areas = stats[1:, cv2.CC_STAT_AREA]  # Skip background

    if keep_largest and len(areas) > 0:
        # Keep only largest component
        largest_label = np.argmax(areas) + 1
        result = (labels == largest_label).astype(np.uint8)
        return result

    # Filter by minimum area
    result = np.zeros_like(mask_bin)
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            result[labels == i] = 1

    return result


def refine_mask(
    mask: np.ndarray,
    probability: Optional[np.ndarray] = None,
    strength: float = 0.5,
    min_component_area: Optional[int] = None,
    keep_largest: bool = False
) -> np.ndarray:
    """Apply optional mask refinement.

    Combines morphological operations and component filtering.

    Args:
        mask: Binary mask (0/1) at 512x512
        probability: Optional probability map for edge-aware refinement
        strength: Refinement strength (0.0-1.0)
        min_component_area: Remove components smaller than this (auto if None)
        keep_largest: Keep only the largest connected component

    Returns:
        Refined binary mask
    """
    if strength <= 0:
        return mask.copy()

    # Step 1: Morphological refinement
    refined = morphological_refine(mask, strength=strength, preserve_boundary=True)

    # Step 2: Filter small components
    if min_component_area is None:
        # Auto-scale based on strength: stronger refinement removes more noise
        min_component_area = max(10, int(50 * strength))

    if min_component_area > 0:
        refined = filter_small_components(refined, min_area=min_component_area, keep_largest=keep_largest)
    elif keep_largest:
        refined = filter_small_components(refined, min_area=1, keep_largest=True)

    return refined


def compute_boundary_accuracy(
    pred: np.ndarray,
    gt: np.ndarray
) -> Tuple[float, float, float]:
    """Compute boundary-based segmentation metrics.

    Uses the boundary IoU method: computes boundary pixels and
    measures how many predicted boundary pixels fall within
    tolerance of ground truth boundaries.

    Args:
        pred: Binary prediction mask (0/1)
        gt: Binary ground truth mask (0/1)
        tolerance: Distance tolerance in pixels for boundary overlap

    Returns:
        Tuple of (boundary_iou, boundary_precision, boundary_recall)
    """
    # Ensure binary masks
    pred = (pred > 0).astype(np.uint8)
    gt = (gt > 0).astype(np.uint8)

    # Pad to avoid edge effects
    padded_pred = np.pad(pred, 1, mode='constant', constant_values=0)
    padded_gt = np.pad(gt, 1, mode='constant', constant_values=0)

    # Dilate to get boundary pixels (3x3 dilation gives ~1 pixel tolerance)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))

    # Ground truth boundary: pixels in GT that are adjacent to background
    gt_dilated = cv2.dilate(padded_gt, kernel, iterations=1)
    gt_erosion = cv2.erode(padded_gt, kernel, iterations=1)
    gt_boundary = (gt_dilated - gt_erosion) > 0
    gt_boundary = gt_boundary[1:-1, 1:-1]  # Remove padding

    # Same for prediction
    pred_dilated = cv2.dilate(padded_pred, kernel, iterations=1)
    pred_erosion = cv2.erode(padded_pred, kernel, iterations=1)
    pred_boundary = (pred_dilated - pred_erosion) > 0
    pred_boundary = pred_boundary[1:-1, 1:-1]  # Remove padding

    # Compute metrics
    gt_boundary_pixels = np.sum(gt_boundary)
    pred_boundary_pixels = np.sum(pred_boundary)
    boundary_overlap = np.sum(pred_boundary & gt_boundary)

    if gt_boundary_pixels == 0 and pred_boundary_pixels == 0:
        boundary_iou = 1.0
        precision = 1.0
        recall = 1.0
    elif gt_boundary_pixels == 0:
        boundary_iou = 0.0
        precision = 0.0
        recall = 0.0
    else:
        precision = boundary_overlap / pred_boundary_pixels if pred_boundary_pixels > 0 else 0.0
        recall = boundary_overlap / gt_boundary_pixels
        boundary_iou = boundary_overlap / (pred_boundary_pixels + gt_boundary_pixels - boundary_overlap) if (pred_boundary_pixels + gt_boundary_pixels - boundary_overlap) > 0 else 0.0

    return boundary_iou, precision, recall


def compute_refinement_comparison(
    pred: np.ndarray,
    probability: np.ndarray,
    gt: np.ndarray,
    strengths: list = None
) -> dict:
    """Compare raw and refined mask quality against ground truth.

    Args:
        pred: Binary prediction mask (0/1)
        probability: Glass probability map (512x512)
        gt: Ground truth binary mask
        strengths: List of strength values to test

    Returns:
        Dictionary with comparisons for each strength value
    """
    if strengths is None:
        strengths = [0.0, 0.25, 0.5, 0.75, 1.0]

    results = {}

    # Ensure same size
    if pred.shape != gt.shape:
        gt = cv2.resize(gt.astype(np.uint8), (pred.shape[1], pred.shape[0])) > 0

    # Raw metrics
    intersection = np.sum(pred & gt)
    union = np.sum(pred | gt)
    iou = intersection / union if union > 0 else 0.0
    dice = 2 * intersection / (np.sum(pred) + np.sum(gt)) if (np.sum(pred) + np.sum(gt)) > 0 else 0.0

    boundary_iou, _, _ = compute_boundary_accuracy(pred, gt)

    results['raw'] = {
        'iou': float(iou),
        'dice': float(dice),
        'boundary_iou': float(boundary_iou),
        'coverage': float(np.sum(pred) / pred.size)
    }

    # Refined versions
    for strength in strengths:
        if strength == 0:
            refined = pred
        else:
            refined = refine_mask(pred, probability=probability, strength=strength)

        intersection = np.sum(refined & gt)
        union = np.sum(refined | gt)
        iou = intersection / union if union > 0 else 0.0
        dice = 2 * intersection / (np.sum(refined) + np.sum(gt)) if (np.sum(refined) + np.sum(gt)) > 0 else 0.0
        boundary_iou, _, _ = compute_boundary_accuracy(refined, gt)

        results[f'strength_{strength}'] = {
            'iou': float(iou),
            'dice': float(dice),
            'boundary_iou': float(boundary_iou),
            'coverage': float(np.sum(refined) / refined.size)
        }

    return results


def find_optimal_strength(
    pred: np.ndarray,
    probability: np.ndarray,
    gt: np.ndarray,
    strength_range: Tuple[float, float] = (0.0, 1.0),
    n_points: int = 11
) -> Tuple[float, dict]:
    """Find optimal refinement strength for a mask.

    Args:
        pred: Binary prediction mask
        probability: Probability map
        gt: Ground truth mask
        strength_range: (min, max) strength to search
        n_points: Number of strength values to test

    Returns:
        Tuple of (optimal_strength, results_dict)
    """
    strengths = np.linspace(strength_range[0], strength_range[1], n_points)
    results = compute_refinement_comparison(pred, probability, gt, strengths.tolist())

    # Find best by Dice score (balances precision and recall)
    best_strength = 0.0
    best_dice = 0.0

    for s in strengths:
        key = f'strength_{s}'
        if key in results:
            if results[key]['dice'] > best_dice:
                best_dice = results[key]['dice']
                best_strength = s

    return float(best_strength), results