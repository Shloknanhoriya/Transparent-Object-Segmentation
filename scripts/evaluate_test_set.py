#!/usr/bin/env python3
"""Evaluate selected model on all test images."""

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
EASY_IMAGES = ROOT / "test/easy/images"
EASY_MASKS = ROOT / "test/easy/masks"
HARD_IMAGES = ROOT / "test/hard/images"
HARD_MASKS = ROOT / "test/hard/masks"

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

def evaluate_on_test_set():
    """Evaluate on test set."""
    print("Loading model...")
    model = smp.DeepLabV3Plus(encoder_name='resnet50', encoder_weights=None, in_channels=3, classes=2)
    ckpt = torch.load('outputs/deployment/glassseg_deeplabv3plus.pth', map_location='cpu', weights_only=True)
    model.load_state_dict(ckpt['model_state_dict'], strict=True)
    model.eval()

    # Test sets
    for split in ['easy', 'hard']:
        images_dir = ROOT / f"test/{split}/images"
        masks_dir = ROOT / f"test/{split}/masks"
        pairs = get_all_masks(images_dir, masks_dir)

        print(f"\nEvaluating {split} test set ({len(pairs)} images)...")

        results = []
        latencies = []
        empty_gt = 0
        empty_pred = 0

        for img_path, mask_path in tqdm(pairs, desc=f"{split} test"):
            # Check GT
            gt = get_ground_truth(mask_path, img_path.name)
            if gt.sum() == 0:
                empty_gt += 1

            # Inference
            tensor = preprocess(img_path)
            start = time.time()
            with torch.no_grad():
                output = model(tensor)
                pred = torch.argmax(output[0], dim=0).numpy().astype(np.uint8)
            latencies.append((time.time() - start) * 1000)

            if (pred == 1).sum() == 0:
                empty_pred += 1

            # Metrics
            m = compute_metrics(pred, gt)
            m['image'] = img_path.name
            m['split'] = split
            results.append(m)

        # Aggregate
        agg = {
            'images': len(results),
            'glass_iou': np.mean([r['iou'] for r in results]),
            'background_iou': np.mean([r['pixel_accuracy'] for r in results if r['gt_fg'] > 0]),
            'mean_iou': np.mean([r['pixel_accuracy'] for r in results if r['gt_fg'] > 0]) if any(r['gt_fg'] > 0 for r in results) else 0,
            'dice': np.mean([r['dice'] for r in results]),
            'precision': np.mean([r['precision'] for r in results if r['pred_fg'] > 0]),
            'recall': np.mean([r['recall'] for r in results if r['gt_fg'] > 0]),
            'pixel_accuracy': np.mean([r['pixel_accuracy'] for r in results]),
            'empty_gt_predictions': empty_pred,
            'empty_gt_masks': empty_gt,
            'latency_ms': np.mean(latencies)
        }

        # Recompute mean_iou properly
        ious = [r['iou'] for r in results]
        bg_ious = [r['pixel_accuracy'] for r in results if r['gt_fg'] == (512*512) - r['gt_fg']]
        if ious and bg_ious:
            agg['mean_iou'] = (agg['glass_iou'] + np.mean(bg_ious)) / 2

        print(f"  Glass IoU: {agg['glass_iou']:.4f}")
        print(f"  Dice: {agg['dice']:.4f}")
        print(f"  Empty GT masks: {empty_gt}")
        print(f"  Empty predictions: {empty_pred}")

        results_by_split[split] = agg

    # Overall results
    all_results = []
    for s in ['easy', 'hard']:
        for r in results_by_split[s].get('details', []):
            all_results.append(r)

    overall = {
        'images': sum(r['images'] for r in results_by_split.values()),
        'glass_iou': np.mean([r['glass_iou'] for r in results_by_split.values()]),
        'mean_iou': np.mean([r['mean_iou'] for r in results_by_split.values()]),
        'dice': np.mean([r['dice'] for r in results_by_split.values()]),
        'precision': np.mean([r['precision'] for r in results_by_split.values() if r['precision'] > 0]),
        'recall': np.mean([r['recall'] for r in results_by_split.values() if not np.isnan(r['recall'])]),
        'pixel_accuracy': np.mean([r['pixel_accuracy'] for r in results_by_split.values()]),
        'empty_gt_predictions': sum(r['empty_gt_predictions'] for r in results_by_split.values()),
        'empty_gt_masks': sum(r['empty_gt_masks'] for r in results_by_split.values()),
        'latency_ms': np.mean([r['latency_ms'] for r in results_by_split.values()])
    }

    return {'easy': results_by_split['easy'], 'hard': results_by_split['hard'], 'overall': overall}

if __name__ == "__main__":
    # Load model and run inference
    model = smp.DeepLabV3Plus(encoder_name='resnet50', encoder_weights=None, in_channels=3, classes=2)
    ckpt = torch.load('outputs/deployment/glassseg_deeplabv3plus.pth', map_location='cpu', weights_only=True)
    model.load_state_dict(ckpt['model_state_dict'], strict=True)
    model.eval()

    results_by_split = {}

    # Evaluate each split
    for split in ['easy', 'hard']:
        images_dir = ROOT / f"test/{split}/images"
        masks_dir = ROOT / f"test/{split}/masks"
        pairs = get_all_masks(images_dir, masks_dir)

        print(f"\nEvaluating {split} test set ({len(pairs)} images)...")

        split_results = []
        latencies = []
        empty_gt = 0
        empty_pred = 0

        for img_path, mask_path in tqdm(pairs, desc=f"{split} test"):
            # Check GT
            gt = get_ground_truth(mask_path, img_path.name)
            if gt.sum() == 0:
                empty_gt += 1

            # Inference
            tensor = preprocess(img_path)
            start = time.time()
            with torch.no_grad():
                output = model(tensor)
                pred = torch.argmax(output[0], dim=0).numpy().astype(np.uint8)
            latencies.append((time.time() - start) * 1000)

            if (pred == 1).sum() == 0:
                empty_pred += 1

            # Metrics
            m = compute_metrics(pred, gt)
            split_results.append({**m, 'image': str(img_path), 'split': split})

        results_by_split[split] = {
            'images': len(split_results),
            'glass_iou': np.mean([r['iou'] for r in split_results]),
            'dice': np.mean([r['dice'] for r in split_results]),
            'precision': np.mean([r['precision'] for r in split_results if r['pred_fg'] > 0]) if any(r['pred_fg'] > 0 for r in split_results) else 0,
            'recall': np.mean([r['recall'] for r in split_results if r['gt_fg'] > 0]) if any(r['gt_fg'] > 0 for r in split_results) else 0,
            'pixel_accuracy': np.mean([r['pixel_accuracy'] for r in split_results]),
            'empty_gt_predictions': empty_pred,
            'empty_gt_masks': empty_gt,
            'latency_ms': np.mean(latencies),
            'details': split_results
        }

    # Overall
    all_results = []
    for s in ['easy', 'hard']:
        all_results.extend(results_by_split[s]['details'])

    results_by_split['overall'] = {
        'images': len(all_results),
        'glass_iou': np.mean([r['iou'] for r in all_results]),
        'mean_iou': (np.mean([r['iou'] for r in all_results if r['gt_fg'] > 0]) + np.mean([r['pixel_accuracy'] for r in all_results if r['gt_fg'] == (512*512) - r['gt_fg']])) / 2 if all_results else 0,
        'dice': np.mean([r['dice'] for r in all_results]),
        'precision': np.mean([r['precision'] for r in all_results if r['pred_fg'] > 0]) if any(r['pred_fg'] > 0 for r in all_results) else 0,
        'recall': np.mean([r['recall'] for r in all_results if r['gt_fg'] > 0]) if any(r['gt_fg'] > 0 for r in all_results) else 0,
        'pixel_accuracy': np.mean([r['pixel_accuracy'] for r in all_results]),
        'empty_gt_predictions': sum(r['empty_gt_predictions'] for r in results_by_split.values() if 'empty_gt_predictions' in r),
        'empty_gt_masks': sum(r['empty_gt_masks'] for r in results_by_split.values() if 'empty_gt_masks' in r),
        'latency_ms': np.mean([r['latency_ms'] for r in results_by_split.values() if 'latency_ms' in r])
    }

    # Save results
    output = {
        'selected_model': 'epoch28',
        'recorded_glass_iou': 0.866672,
        'results': results_by_split
    }

    Path('outputs/evaluation').mkdir(parents=True, exist_ok=True)
    with open('outputs/evaluation/test_results.json', 'w') as f:
        json.dump(output, f, indent=2)

    print(f"\n\nFINAL RESULTS:")
    print(f"{'Split':<10} {'Images':<8} {'Glass IoU':<12} {'Dice':<10} {'Empty Pred':<12}")
    print("-" * 55)
    for s in ['easy', 'hard', 'overall']:
        r = results_by_split[s]
        print(f"{s:<10} {r['images']:<8} {r['glass_iou']:.4f}      {r['dice']:.4f}     {r['empty_gt_predictions']:<12}")

    print(f"\nResults saved to outputs/evaluation/test_results.json")