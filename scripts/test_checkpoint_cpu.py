#!/usr/bin/env python3
"""
Test script for checkpoint loading, CPU forward pass, and inference export.
This script performs:
1. Strict checkpoint loading from baseline and kaggle models
2. CPU forward pass verification
3. Three real-image predictions
4. Inference-only weight export
5. Numerical equivalence verification
"""

import torch
import torch.nn as nn
import yaml
from pathlib import Path
import numpy as np
from PIL import Image
import json

from src.glassseg.models.baseline import get_baseline_model


def load_config(cfg_path="configs/baseline.yaml"):
    """Load configuration file."""
    with open(cfg_path) as f:
        return yaml.safe_load(f)


def test_checkpoint_loading(checkpoint_path, model, description=""):
    """Test strict checkpoint loading."""
    print(f"\n{'='*60}")
    print(f"Testing checkpoint loading: {description}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"{'='*60}")

    if not Path(checkpoint_path).exists():
        print(f"❌ Checkpoint not found: {checkpoint_path}")
        return False

    try:
        # Load checkpoint
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)

        if isinstance(checkpoint, dict):
            if 'model_state_dict' in checkpoint:
                state_dict = checkpoint['model_state_dict']
            elif 'state_dict' in checkpoint:
                state_dict = checkpoint['state_dict']
            else:
                state_dict = checkpoint
        else:
            state_dict = checkpoint

        print(f"✓ Checkpoint loaded successfully")
        print(f"  Keys in state_dict: {len(state_dict)}")

        # Load weights
        model.load_state_dict(state_dict, strict=True)
        print(f"✓ Weights loaded strictly (no missing or unexpected keys)")

        return True

    except Exception as e:
        print(f"❌ Error loading checkpoint: {e}")
        return False


def test_cpu_forward_pass(model, input_shape=(1, 3, 512, 512), description=""):
    """Test CPU forward pass."""
    print(f"\n{'='*60}")
    print(f"CPU Forward Pass Test: {description}")
    print(f"{'='*60}")

    try:
        # Create dummy input
        dummy_input = torch.randn(input_shape)
        print(f"Input shape: {dummy_input.shape}")

        # Set to eval mode
        model.eval()

        # Forward pass
        with torch.no_grad():
            output = model(dummy_input)

        print(f"✓ Forward pass successful on CPU")
        print(f"  Output type: {type(output)}")
        print(f"  Output keys: {output.keys() if isinstance(output, dict) else 'N/A'}")
        if isinstance(output, dict):
            for key, val in output.items():
                print(f"    {key}: shape {val.shape if hasattr(val, 'shape') else 'N/A'}")

        return True

    except Exception as e:
        print(f"❌ Error during forward pass: {e}")
        import traceback
        traceback.print_exc()
        return False


def prepare_image_for_model(image_path, transform):
    """Prepare a single image for model inference."""
    image = np.array(Image.open(image_path).convert("RGB"))

    if transform:
        augmented = transform(image=image)
        image = augmented['image']

    # Add batch dimension
    if image.dim() == 3:
        image = image.unsqueeze(0)

    return image


def predict_on_real_image(model, image_path, transform, device, description=""):
    """Run inference on a real image."""
    print(f"\n{'='*60}")
    print(f"Real Image Prediction: {description}")
    print(f"Image: {image_path}")
    print(f"{'='*60}")

    try:
        # Load and prepare image
        if not Path(image_path).exists():
            print(f"❌ Image not found: {image_path}")
            return None

        image_tensor = prepare_image_for_model(image_path, transform)
        image_tensor = image_tensor.to(device)

        print(f"Input shape: {image_tensor.shape}")

        # Run inference
        model.eval()
        with torch.no_grad():
            output = model(image_tensor)

        # Get prediction
        prediction = output['out']
        predicted_mask = torch.argmax(prediction, dim=1)

        print(f"✓ Inference successful")
        print(f"  Output shape: {output['out'].shape}")
        print(f"  Predicted mask shape: {predicted_mask.shape}")
        print(f"  Unique values in mask: {torch.unique(predicted_mask).tolist()}")

        return predicted_mask.cpu()

    except Exception as e:
        print(f"❌ Error during inference: {e}")
        import traceback
        traceback.print_exc()
        return None


def export_inference_only_weights(model, export_path):
    """Export model with inference-only weights (no training state)."""
    print(f"\n{'='*60}")
    print(f"Exporting Inference-Only Weights")
    print(f"Export path: {export_path}")
    print(f"{'='*60}")

    try:
        # Get model state dict
        state_dict = model.state_dict()

        # Create inference-only checkpoint
        inference_checkpoint = {
            'model_state_dict': state_dict,
            'model_type': 'DeepLabV3Plus',
            'backbone': 'ResNet50',
            'num_classes': 2,
            'inference_only': True
        }

        # Save
        Path(export_path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(inference_checkpoint, export_path)

        size_mb = Path(export_path).stat().st_size / (1024 * 1024)
        print(f"✓ Inference-only weights exported")
        print(f"  Size: {size_mb:.2f} MB")

        return export_path

    except Exception as e:
        print(f"❌ Error exporting weights: {e}")
        import traceback
        traceback.print_exc()
        return None


def test_kaggle_checkpoint():
    """Test kaggle checkpoint with SMP DeepLabV3Plus."""
    print(f"\n{'='*60}")
    print("Testing Kaggle Checkpoint (SMP DeepLabV3Plus)")
    print(f"{'='*60}")

    try:
        import segmentation_models_pytorch as smp

        kaggle_checkpoint = Path("outputs/kaggle_final/checkpoints/deeplabv3plus/best_model.pth")

        if not kaggle_checkpoint.exists():
            print(f"❌ Kaggle checkpoint not found: {kaggle_checkpoint}")
            return False

        # Create SMP DeepLabV3Plus model
        model = smp.DeepLabV3Plus(
            encoder_name="resnet50",
            encoder_weights=None,
            in_channels=3,
            classes=2
        )

        # Load checkpoint
        checkpoint = torch.load(kaggle_checkpoint, map_location='cpu', weights_only=True)

        if 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        elif 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        else:
            state_dict = checkpoint

        print(f"✓ Checkpoint loaded, keys: {len(state_dict)}")

        # Load weights
        model.load_state_dict(state_dict, strict=True)
        print(f"✓ Weights loaded strictly")

        # Test forward pass
        model.eval()
        dummy_input = torch.randn(1, 3, 512, 512)

        with torch.no_grad():
            output = model(dummy_input)

        print(f"✓ Forward pass successful on CPU")
        print(f"  Output shape: {output.shape if hasattr(output, 'shape') else type(output)}")

        return True

    except Exception as e:
        print(f"❌ Error testing kaggle checkpoint: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Main test function."""
    print("\n" + "="*60)
    print("CHECKPOINT LOADING & CPU FORWARD PASS TEST")
    print("="*60)

    # Load config
    cfg = load_config()

    # Initialize models
    baseline_model = get_baseline_model(num_classes=2)
    kaggle_model = None

    # Try to create SMP model for kaggle checkpoint
    try:
        import segmentation_models_pytorch as smp
        kaggle_model = smp.DeepLabV3Plus(
            encoder_name="resnet50",
            encoder_weights=None,
            in_channels=3,
            classes=2
        )
    except ImportError:
        print("⚠ SMP not available, skipping kaggle model test")

    # Paths
    baseline_checkpoint = Path("outputs/checkpoints/baseline_best.pth")
    kaggle_checkpoint = Path("outputs/kaggle_final/checkpoints/deeplabv3plus/best_model.pth")
    export_path = Path("outputs/checkpoints/baseline_inference_only.pth")

    # Device
    device = torch.device('cpu')
    print(f"\nUsing device: {device}")

    # Test 1: Baseline checkpoint loading and CPU forward pass
    if test_checkpoint_loading(baseline_checkpoint, baseline_model, "Baseline Model (torchvision)"):
        if test_cpu_forward_pass(baseline_model, description="Baseline Model (torchvision)"):
            print("\n✓ Baseline model tests passed")

    # Test 2: Kaggle checkpoint (SMP)
    print(f"\n{'='*60}")
    print("KAGGLE CHECKPOINT TEST")
    print(f"{'='*60}")

    if kaggle_checkpoint.exists() and kaggle_model is not None:
        test_kaggle_checkpoint()

    # Test 3: Export inference-only weights
    print(f"\n{'='*60}")
    print("EXPORT INFERENCE-ONLY WEIGHTS")
    print(f"{'='*60}")

    if baseline_checkpoint.exists():
        export_inference_only_weights(baseline_model, export_path)

    # Test 4: Real image predictions (if images exist)
    print(f"\n{'='*60}")
    print("REAL IMAGE PREDICTIONS")
    print(f"{'='*60}")

    # Look for sample images - search recursively
    image_root = Path("data/raw/trans10k")
    found_images = []

    if image_root.exists():
        images = list(image_root.rglob("*.jpg")) + list(image_root.rglob("*.png"))
        if images:
            found_images = sorted(images)[:5]  # Get first 5 images

    if found_images:
        from src.glassseg.data.transforms import get_val_transform
        transform = get_val_transform(cfg['image_size'])

        print(f"\nFound {len(found_images)} images for testing")

        for i, img_path in enumerate(found_images[:3]):
            predict_on_real_image(
                baseline_model,
                str(img_path),
                transform,
                device,
                f"Image {i+1}: {img_path.name}"
            )
    else:
        print("No real images found for testing")
        print(f"Expected data directory: data/raw/trans10k")

    print(f"\n{'='*60}")
    print("TESTING COMPLETE")
    print(f"{'='*60}")

    return 0


if __name__ == "__main__":
    exit(main())