#!/usr/bin/env python3
"""
Test script to diagnose zero-foreground predictions issue.
"""
import torch
import segmentation_models_pytorch as smp
import cv2
import numpy as np
from pathlib import Path

def preprocess_image(image_path):
    """Preprocess with ImageNet normalization."""
    image = cv2.imread(str(image_path))
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (512, 512))

    MEAN = np.array([0.485, 0.456, 0.406])
    STD = np.array([0.229, 0.224, 0.225])

    image = image.astype(np.float32) / 255.0
    image = (image - MEAN) / STD

    tensor = torch.from_numpy(image).permute(2, 0, 1).float().unsqueeze(0)
    return tensor

def get_ground_truth(mask_path):
    """Extract ground truth from RGBA mask."""
    mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
    if len(mask.shape) == 3:
        # Use blue channel (channel 2)
        mask_channel = mask[:, :, 2]
    else:
        mask_channel = mask

    gt_binary = (mask_channel == 255).astype(np.uint8)
    return gt_binary

def main():
    # Load model
    model = smp.DeepLabV3Plus(
        encoder_name='resnet50',
        encoder_weights=None,
        in_channels=3,
        classes=2
    )

    ckpt = torch.load('outputs/kaggle_final/checkpoints/deeplabv3plus/best_model.pth', map_location='cpu', weights_only=True)
    model.load_state_dict(ckpt['model_state_dict'], strict=True)
    model.eval()

    # Test images
    val_dir = Path('data/raw/trans10k/validation/easy')
    images = sorted(val_dir.glob('images/*.jpg'))[:5]

    results = []

    for img_path in images:
        mask_path = val_dir / 'masks' / f'{img_path.stem}_mask.png'

        if not mask_path.exists():
            continue

        # Preprocess
        tensor = preprocess_image(img_path)

        # Predict
        with torch.no_grad():
            output = model(tensor)
            logits = output[0]
            probs = torch.softmax(logits, dim=0)
            pred = torch.argmax(logits, dim=0)

            fg_pixels = (pred == 1).sum().item()
            pred_coverage = 100 * fg_pixels / (512 * 512)

            # Get ground truth
            gt = get_ground_truth(mask_path)
            gt_fg = gt.sum()
            gt_total = gt.size
            gt_coverage = 100 * gt_fg / gt_total

            # Calculate metrics
            pred_binary = (pred == 1).numpy().astype(np.uint8)
            intersection = (pred_binary & gt).sum()
            union = (pred_binary | gt).sum()

            iou = intersection / union if union > 0 else 1.0
            dice = 2 * intersection / (gt_fg + fg_pixels) if (gt_fg + fg_pixels) > 0 else 1.0

        results.append({
            'image': img_path.name,
            'gt_coverage': gt_coverage,
            'pred_coverage': pred_coverage,
            'iou': iou,
            'dice': dice
        })

        print(f'{img_path.name}:')
        print(f'  GT coverage: {gt_coverage:.2f}%')
        print(f'  Pred coverage: {pred_coverage:.2f}%')
        print(f'  IoU: {iou:.4f}')
        print(f'  Dice: {dice:.4f}')
        print()

    return results

if __name__ == '__main__':
    main()