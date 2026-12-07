"""
Inference utilities for glass segmentation model.
Provides reusable inference, preprocessing, and visualization methods.
"""

import torch
import cv2
import numpy as np
from pathlib import Path
from typing import Tuple, Optional, Dict, Any

import segmentation_models_pytorch as smp


# ImageNet normalization constants
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Expected input size for DeepLabV3+ with ResNet50 (must be divisible by 16)
INPUT_SIZE = 512


class GlassSegInference:
    """
    Inference wrapper for GPU-optimized glass segmentation model.
    Uses SMP DeepLabV3Plus with ResNet50 encoder.
    """

    # Default model path
    DEFAULT_MODEL_PATH = Path(__file__).parent.parent.parent / 'outputs' / 'deployment' / 'glassseg_corrected_v1.pth'

    def __init__(self, checkpoint_path: Optional[str] = None, device: Optional[str] = None):
        """
        Initialize inference wrapper.

        Args:
            checkpoint_path: Path to .pth file with model weights (uses corrected_v1 if None)
            device: Device to run inference on (auto-detected if None)
        """
        if checkpoint_path is None:
            checkpoint_path = str(self.DEFAULT_MODEL_PATH)

        self.checkpoint_path = Path(checkpoint_path)

        if device is None:
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device

        self.model = self._load_model()
        self.model.to(self.device)
        self.model.eval()

    def _load_model(self) -> smp.DeepLabV3Plus:
        """Load and initialize model from checkpoint."""
        model = smp.DeepLabV3Plus(
            encoder_name='resnet50',
            encoder_weights=None,
            in_channels=3,
            classes=2
        )

        # Load weights
        checkpoint = torch.load(
            self.checkpoint_path,
            map_location='cpu',
            weights_only=True
        )

        if 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        else:
            state_dict = checkpoint

        model.load_state_dict(state_dict, strict=True)

        return model

    @staticmethod
    def preprocess_array(image: np.ndarray) -> torch.Tensor:
        """Preprocess an RGB array without changing its original."""
        image = cv2.resize(image, (INPUT_SIZE, INPUT_SIZE))
        image = image.astype(np.float32) / 255.0
        image = (image - MEAN) / STD
        return torch.from_numpy(image).permute(2, 0, 1).float().unsqueeze(0)

    def preprocess(self, image_path: str) -> torch.Tensor:
        """Read an image and return a normalized [1, 3, 512, 512] tensor."""
        image = cv2.imread(str(image_path))
        if image is None:
            raise FileNotFoundError(f"Could not read image: {image_path}")
        return self.preprocess_array(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

    def predict_tta(
        self,
        image_path: str,
        mode: str = 'fast',
        threshold: float = 0.5,
        refine: bool = False,
        refinement_strength: float = 0.5,
    ) -> Dict[str, Any]:
        """Run sequential Fast/Experimental TTA inference at original dimensions."""
        image = cv2.imread(str(image_path))
        if image is None:
            raise FileNotFoundError(f"Could not read image: {image_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        result = predict_with_tta(image, self.model, self.preprocess_array, self.device, mode)
        size = (image.shape[1], image.shape[0])
        result['foreground_probability'] = cv2.resize(
            result['foreground_probability'], size, interpolation=cv2.INTER_LINEAR
        )
        result['prediction'] = postprocess_probability(
            result['foreground_probability'], threshold, refine, refinement_strength, size
        )
        result['foreground_coverage'] = float(result['prediction'].mean() * 100)
        return result

    def predict(self, image_path: str) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Run inference on image.

        Args:
            image_path: Path to input image

        Returns:
            Tuple of (logits, prediction_mask)
            - logits: raw model output [1, 2, 512, 512]
            - prediction_mask: binary mask [1, 512, 512] with values 0 or 1
        """
        tensor = self.preprocess(image_path)
        tensor = tensor.to(self.device)

        with torch.no_grad():
            output = self.model(tensor)

        # Get prediction (class 0 = background, class 1 = glass)
        logits = output[0]  # [2, H, W]
        prediction = torch.argmax(logits, dim=0, keepdim=True)  # [1, H, W]

        # Ensure binary mask
        prediction = (prediction == 1).long()

        return logits.cpu(), prediction.cpu()

    def predict_batch(self, image_paths: list) -> list:
        """
        Run inference on multiple images.

        Args:
            image_paths: List of image paths

        Returns:
            List of (logits, prediction_mask) tuples
        """
        results = []

        for path in image_paths:
            logits, pred = self.predict(path)
            results.append((logits, pred))

        return results

    def get_mask_overlay(self, image_path: str, alpha: float = 0.3) -> np.ndarray:
        """
        Create overlay visualization of predictions.

        Args:
            image_path: Path to input image
            alpha: Transparency of overlay

        Returns:
            Overlay image as numpy array
        """
        original = cv2.imread(str(image_path))
        _, pred = self.predict(image_path)

        # Resize mask to original image size
        mask_resized = cv2.resize(
            pred[0].numpy().astype(np.uint8),
            (original.shape[1], original.shape[0])
        )

        # Create colored mask
        overlay = original.copy()
        overlay[mask_resized == 1] = [0, 255, 0]  # Green for glass
        overlay = cv2.addWeighted(original, 1 - alpha, overlay, alpha, 0)

        return overlay

    def save_prediction(
        self,
        image_path: str,
        output_dir: str,
        save_overlay: bool = True,
        save_mask: bool = True
    ) -> Dict[str, str]:
        """
        Save prediction results.

        Args:
            image_path: Path to input image
            output_dir: Directory to save results
            save_overlay: Whether to save overlay visualization
            save_mask: Whether to save binary mask

        Returns:
            Dictionary with saved file paths
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        stem = Path(image_path).stem
        saved_paths = {}

        # Save original
        orig_path = output_dir / f'{stem}.jpg'
        cv2.imwrite(str(orig_path), cv2.imread(str(image_path)))
        saved_paths['original'] = str(orig_path)

        # Get prediction
        logits, pred = self.predict(image_path)

        if save_mask:
            mask_path = output_dir / f'{stem}_mask.png'
            cv2.imwrite(str(mask_path), pred[0].numpy().astype(np.uint8))
            saved_paths['mask'] = str(mask_path)

        if save_overlay:
            overlay = self.get_mask_overlay(image_path)
            overlay_path = output_dir / f'{stem}_overlay.jpg'
            cv2.imwrite(str(overlay_path), overlay)
            saved_paths['overlay'] = str(overlay_path)

        return saved_paths

    def get_foreground_coverage(self, prediction: torch.Tensor) -> float:
        """
        Calculate foreground coverage percentage.

        Args:
            prediction: Binary prediction mask [1, H, W]

        Returns:
            Percentage of pixels classified as foreground
        """
        fg_pixels = prediction.sum().item()
        total_pixels = prediction.numel()
        return 100 * fg_pixels / total_pixels

    def get_foreground_probability(self, logits: torch.Tensor, threshold: float = 0.5) -> np.ndarray:
        """
        Get foreground probability from logits.

        Converts logits to probability map using softmax and returns
        probability of class 1 (glass) for each pixel.

        Args:
            logits: Raw model output [2, H, W] (2 classes: background, glass)
            threshold: Threshold for binary mask (default 0.5)

        Returns:
            Numpy array [H, W] with glass class probabilities
        """
        # Apply softmax to get probabilities
        probs = torch.softmax(logits, dim=0)
        # Get probability of class 1 (glass)
        glass_prob = probs[1].numpy()
        return glass_prob

    def predict_with_probability(
        self,
        image_path: str,
        threshold: float = 0.5,
        return_overlay: bool = False,
        alpha: float = 0.5
    ) -> Dict[str, Any]:
        """
        Run inference with visualization options.

        Args:
            image_path: Path to input image
            threshold: Classification threshold (default 0.5)
            return_overlay: Whether to return overlay image
            alpha: Overlay transparency

        Returns:
            Dictionary with:
                - logits: [2, 512, 512] raw outputs
                - prediction: [1, 512, 512] binary mask
                - foreground_probability: [512, 512] probability map
                - overlay: (optional) overlay image
                - foreground_coverage: percentage
                - latency_ms: inference time in milliseconds
        """
        import time

        # Preprocess
        tensor = self.preprocess(image_path)
        tensor = tensor.to(self.device)

        # Inference
        start = time.time()
        with torch.no_grad():
            output = self.model(tensor)
        latency_ms = (time.time() - start) * 1000

        # Get logits (remove batch dimension)
        logits = output[0].cpu()  # [2, H, W]

        # Get binary prediction
        prediction = torch.argmax(logits, dim=0, keepdim=True)  # [1, H, W]
        prediction = (prediction == 1).long()

        # Get foreground probability
        fg_prob = self.get_foreground_probability(logits, threshold)

        # Calculate coverage
        coverage = self.get_foreground_coverage(prediction)

        result = {
            'logits': logits,
            'prediction': prediction,
            'foreground_probability': fg_prob,
            'foreground_coverage': coverage,
            'latency_ms': latency_ms
        }

        if return_overlay:
            result['overlay'] = self.get_mask_overlay(image_path, alpha=alpha)

        return result


def preprocess_image(image_path: str) -> torch.Tensor:
    """
    Standalone preprocessing function.

    Args:
        image_path: Path to input image

    Returns:
        Normalized tensor [1, 3, 512, 512]
    """
    image = cv2.imread(str(image_path))
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (INPUT_SIZE, INPUT_SIZE))

    image = image.astype(np.float32) / 255.0
    image = (image - MEAN) / STD

    return torch.from_numpy(image).permute(2, 0, 1).float().unsqueeze(0)


def compute_metrics(
    prediction: torch.Tensor,
    ground_truth: np.ndarray
) -> Dict[str, float]:
    """
    Compute segmentation metrics.

    Args:
        prediction: Binary prediction tensor [1, H, W]
        ground_truth: Binary ground truth numpy array [H, W]

    Returns:
        Dictionary with IoU and Dice scores
    """
    pred_np = prediction[0].numpy().astype(bool)
    gt_np = ground_truth.astype(bool)

    intersection = (pred_np & gt_np).sum()
    union = (pred_np | gt_np).sum()
    pred_sum = pred_np.sum()
    gt_sum = gt_np.sum()

    iou = intersection / union if union > 0 else 1.0
    dice = 2 * intersection / (pred_sum + gt_sum) if (pred_sum + gt_sum) > 0 else 1.0

    return {
        'iou': float(iou),
        'dice': float(dice),
        'foreground_pixels_pred': int(pred_sum),
        'foreground_pixels_gt': int(gt_sum)
    }


# Trans10K mask rotation corrections (image IDs requiring 90° clockwise rotation)
# Based on original Kaggle notebook: cv2.rotate(mask, cv2.ROTATE_90_CLOCKWISE)
ROTATE_MASKS_CW = {
    "150", "1519", "1544", "1557", "2511", "2538",
    "2545", "2642", "2672", "2706", "2707", "3703",
    "3751", "3788", "3808", "467", "964", "981"
}


from .mask_utils import extract_ground_truth
from .tta import (
    apply_tta, average_probabilities, invert_tta,
    postprocess_probability, predict_with_tta,
)
