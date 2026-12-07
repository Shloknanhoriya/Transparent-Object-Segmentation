"""Baseline model definitions for glass segmentation.

Uses segmentation_models_pytorch DeepLabV3Plus with ResNet50 backbone.
"""

import torch
import torch.nn as nn
import segmentation_models_pytorch as smp


def get_baseline_model(num_classes=2, encoder_name='resnet50', encoder_weights=None):
    """
    Create a DeepLabV3Plus model for glass segmentation.

    Args:
        num_classes: Number of output classes (default 2: background + glass)
        encoder_name: Encoder backbone name (default 'resnet50')
        encoder_weights: Pre-trained encoder weights (default None, use checkpoint)

    Returns:
        smp.DeepLabV3Plus model ready for inference or training
    """
    return smp.DeepLabV3Plus(
        encoder_name=encoder_name,
        encoder_weights=encoder_weights,
        in_channels=3,
        classes=num_classes
    )


def load_model_from_checkpoint(checkpoint_path, device='cpu'):
    """
    Load a model from a checkpoint file.

    Args:
        checkpoint_path: Path to .pth file with model weights
        device: Device to load model to ('cpu' or 'cuda')

    Returns:
        Tuple of (model, checkpoint_metadata)
    """
    model = smp.DeepLabV3Plus(
        encoder_name='resnet50',
        encoder_weights=None,
        in_channels=3,
        classes=2
    )

    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)

    if 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()

    return model, checkpoint