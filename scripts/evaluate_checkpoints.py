#!/usr/bin/env python3
"""Evaluate Kaggle checkpoints on all validation images."""

import torch
import segmentation_models_pytorch as smp
import cv2
import numpy as np
from pathlib import Path
import json
from tqdm import tqdm
import time

# Dataset paths
ROOT = Path("data/raw/trans10k")
EASY_IMAGES = ROOT / "validation/easy/images"
EASY_MASKS = ROOT / "validation/easy/masks"
HARD_IMAGES = ROOT / "validation/hard/images"
HARD_MASKS = ROOT / "validation/hard/masks"

# Preprocessing
MEAN = np.array([0.485, 0.456, 0.406])
STD = np.array([0.229, 0.224, 0.225])

# Mask rotation corrections (from notebook)
ROTATE_MASKS_CW = {
    "150", "1519", "1544", "1557", "2511", "2538",
    "2545", "2642", "2672", "2706", "2707", "3703",
    "3751", "3788", "3808", "467", "964", "981"
}

def get_all_masks(images_dir, masks_dir):
    """Get all image-mask pairs."""
    pairs = []
    for img_path in sorted(images_dir.glob("*.jpg")):
        mask_path = masks_dir / f"{img_path.stem}_mask.png"
        if mask_path.exists():
            pairs.append((img_path, mask_path))
    return pairs

def preprocess(img_path):
    """Preprocess with Albumentations-style normalization."""
    img = cv2.imread(str(img_path))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (512, 512))
    img = img.astype(np.float32) / 255.0
    img = (img - MEAN) / STD
    return torch.from_numpy(img).permute(2, 0, 1).float().unsqueeze(0)

def get_ground_truth(mask_path, img_name):
    """
    Get ground truth mask with correct Trans10K channel decoding.

    Trans10K uses two foreground annotation types:
    - White [255, 255, 255, 255]: All RGB channels have 255 (detected via Ch0=255)
    - Blue [0, 0, 255, 255]: Only blue channel (Ch2) has 255

    Both red (Ch0) and blue (Ch2) channels must be checked using OR logic.
    """
    mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
    # Decode foreground from both red (Ch0) and blue (Ch2) channels
    # Trans10K annotations use white or blue for foreground
    foreground = ((mask[:, :, 0] == 255) | (mask[:, :, 2] == 255)).astype(np.uint8)
    # Apply rotation correction if needed (original Kaggle notebook uses ROTATE_90_CLOCKWISE)
    if img_name in ROTATE_MASKS_CW:
        foreground = cv2.rotate(foreground, cv2.ROTATE_90_CLOCKWISE)
    # Use nearest-neighbor interpolation for mask resizing
    return cv2.resize(foreground, (512, 512), interpolation=cv2.INTER_NEAREST)

def compute_metrics(pred, gt):
    """Compute segmentation metrics."""
    pred_fg = pred == 1
    gt_fg = gt == 1

    intersection = (pred_fg & gt_fg).sum()
    union = (pred_fg | gt_fg).sum()
    pred_sum = pred_fg.sum()
    gt_sum = gt_fg.sum()

    iou = intersection / union if union > 0 else 1.0
    dice = 2 * intersection / (pred_sum + gt_sum) if (pred_sum + gt_sum) > 0 else 1.0
    precision = intersection / pred_sum if pred_sum > 0 else 1.0
    recall = intersection / gt_sum if gt_sum > 0 else 1.0
    pixel_acc = (pred == gt).sum() / pred.size

    return {
        'iou': float(iou),
        'dice': float(dice),
        'precision': float(precision),
        'recall': float(recall),
        'pixel_accuracy': float(pixel_acc),
        'pred_fg': int(pred_sum),
        'gt_fg': int(gt_sum)
    }

def evaluate_checkpoint(ckpt_path, name):
    """Evaluate a checkpoint on all validation images."""
    print(f"\nEvaluating {name}...")

    model = smp.DeepLabV3Plus(encoder_name='resnet50', encoder_weights=None, in_channels=3, classes=2)
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=True)
    model.load_state_dict(ckpt['model_state_dict'], strict=True)
    model.eval()

    # Test on batches
    results = {'easy': [], 'hard': [], 'all': []}
    empty_count = 0
    latencies = []

    for split in ['easy', 'hard']:
        images_dir = EVAL_IMAGES if split == 'easy' else EVAL_HARDS
        masks_dir = VAL_MASKS if split == 'easy' else VAL_MASKS

        pairs = get_all_masks(
            ROOT / f"validation/{split}/images",
            ROOT / f"validation/{split}/masks"
        )

        for img_path, mask_path in tqdm(pairs, desc=f"{split} split", leave=False):
            # Preprocess
            tensor = preprocess(img_path)
            gt = get_ground_truth(mask_path, img_path.name)

            # Inference with timing
            start = time.time()
            with torch.no_grad():
                output = model(tensor)
                pred = torch.argmax(output[0], dim=0).numpy().astype(np.uint8)
            latencies.append((time.time() - start) * 1000)

            # Metrics
            metrics = compute_metrics(pred, gt)
            metrics['image'] = img_path.name
            metrics['split'] = split
            results[split].append(metrics)
            results['all'].append(metrics)

            if metrics['pred_fg'] == 0:
                empty_count += 1

    return results, empty_count, latencies, ckpt

def compute_final_metrics(results):
    """Compute aggregate metrics."""
    all_results = results['all']

    # Micro IoU: aggregate intersection/union
    total_inter = sum(r['iou'] * (min(r['pred_fg'], r['gt_fg']) + max(r['pred_fg'], r['gt_fg']) - min(r['pred_fg'], r['gt_fg'])) for r in all_results)
    total_union = sum(r['pred_fg'] + r['gt_fg'] - min(r['pred_fg'], r['gt_fg']) for r in all_results)
    micro_iou = total_inter / total_union if total_union > 0 else 1.0

    # Mean IoU
    mean_iou = np.mean([r['iou'] for r in all_results])

    # Mean Dice
    mean_dice = np.mean([r['dice'] for r in all_results])

    # Mean Precision/Recall
    mean_precision = np.mean([r['precision'] for r in all_results if r['pred_fg'] > 0]) if any(r['pred_fg'] > 0 for r in all_results) else 1.0
    mean_recall = np.mean([r['recall'] for r in all_results if r['gt_fg'] > 0]) if any(r['gt_fg'] > 0 for r in all_results) else 1.0

    # Pixel accuracy
    mean_pixel_acc = np.mean([r['pixel_accuracy'] for r in all_results])

    return {
        'micro_glass_iou': float(micro_iou),
        'mean_iou': float(mean_iou),
        'mean_dice': float(mean_dice),
        'mean_precision': float(mean_precision),
        'mean_recall': float(mean_recall),
        'mean_pixel_accuracy': float(mean_pixel_acc),
        'empty_prediction_count': sum(1 for r in all_results if r['pred_fg'] == 0)
    }

if __name__ == "__main__":
    # Paths
    best_model = Path("outputs/kaggle_final/checkpoints/deeplabv3plus/best_model.pth")
    last_model = Path("outputs/kaggle_final/checkpoints/deeplabv3plus/last_checkpoint.pth")

    # Evaluate both
    results_best, empty_best, lat_best, ckpt_best = evaluate_checkpoint(best_model, "Epoch 28 (best)")
    results_last, empty_last, lat_last, ckpt_last = evaluate_checkpoint(last_model, "Epoch 33 (last)")

    # Compute metrics
    metrics_best = compute_final_metrics(results_best)
    metrics_last = compute_final_metrics(results_last)

    metrics_best['avg_latency_ms'] = np.mean(lat_best)
    metrics_last['avg_latency_ms'] = np.mean(lat_last)
    metrics_best['empty_prediction_count'] = empty_best
    metrics_last['empty_prediction_count'] = empty_last

    # Compare checkpoints
    print("\n" + "="*60)
    print("CHECKPOINT COMPARISON")
    print("="*60)
    print(f"\nEpoch 28 (best) - Recorded IoU: {ckpt_best['best_iou']:.6f}")
    for k, v in metrics_best.items():
        print(f"  {k}: {v:.6f}" if isinstance(v, float) else f"  {k}: {v}")

    print(f"\nEpoch 33 (last) - Recorded best IoU: {ckpt_last['best_iou']:.6f}")
    for k, v in metrics_last.items():
        print(f"  {k}: {v:.6f}" if isinstance(v, float) else f"  {k}: {v}")

    # Save results
    output = {
        'epoch28_best_model': {
            'recorded_iou': ckpt_best['best_iou'],
            'metrics': metrics_best
        },
        'epoch33_last_checkpoint': {
            'recorded_iou': ckpt_last['best_iou'],
            'metrics': metrics_last
        },
        'recommendation': 'epoch28' if metrics_best['micro_glass_iou'] > metrics_last['micro_glass_iou'] else 'epoch33'
    }

    with open('outputs/checkpoint_evaluation.json', 'w') as f:
        json.dump(output, f, indent=2)

    print(f"\nResults saved to outputs/checkpoint_evaluation.json")