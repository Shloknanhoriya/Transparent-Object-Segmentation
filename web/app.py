#!/usr/bin/env python3
"""
GlassSeg AI — Transparent Object Segmentation Studio

A premium Streamlit application for glass segmentation with:
- Image upload and camera capture
- Original, mask and overlay views
- Foreground probability heatmap
- Adjustable threshold and overlay opacity
- Foreground coverage and inference latency
- PNG downloads
- Model performance metrics

Uses configurable model paths, CPU inference and environment variables.
"""

import os
import time
import json
import hashlib
from pathlib import Path
from typing import Optional, Dict, Any, Tuple

import torch
import numpy as np
import cv2
import streamlit as st
from PIL import Image, ImageOps

# Import postprocessing functions
# Ensure project modules are accessible on Streamlit Cloud.
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.glassseg.model_loader import ModelLoadError, load_model_cpu
from src.glassseg.postprocessing import morphological_refine
from src.glassseg.tta import postprocess_probability, predict_with_tta

# Configure page
st.set_page_config(
    page_title="GlassSeg AI — Segmentation Studio",
    page_icon="🥃",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Constants
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
INPUT_SIZE = 512

# Model path from environment variable
DEFAULT_MODEL_PATH = os.environ.get('GLASSSEG_MODEL_PATH',
    str(Path(__file__).parent.parent / 'outputs' / 'deployment' / 'glassseg_corrected_v1.pth'))

# Sample images directory
SAMPLES_DIR = Path(__file__).parent / 'assets' / 'samples'
if not any(SAMPLES_DIR.glob('*.jpg')):
    SAMPLES_DIR = Path(__file__).parent.parent / 'data' / 'raw' / 'trans10k' / 'test' / 'easy' / 'images'

# Validation limits
MAX_IMAGE_SIZE = 10 * 1024 * 1024  # 10 MB
MAX_DIMENSION = 8000  # Maximum pixel dimension (supports 4K+ images)

# Camera state keys
CAMERA_KEY = "camera_capture"


def validate_image(image: np.ndarray, file_size: int) -> Tuple[bool, str]:
    """Validate image contents, file size, and pixel dimensions."""
    if image is None or image.size == 0:
        return False, "Invalid image: could not decode image data"

    if file_size > MAX_IMAGE_SIZE:
        return False, f"Image too large! Maximum size is 10 MB, got {file_size / 1024 / 1024:.1f} MB"

    if max(image.shape[:2]) > MAX_DIMENSION:
        return False, f"Image dimensions too large! Maximum is {MAX_DIMENSION}px, got {max(image.shape[:2])}px"

    # Check if image has valid channels
    if len(image.shape) < 3 or image.shape[2] not in (3, 4):
        return False, "Invalid image format: expected RGB or RGBA image"

    return True, "Valid"


class CachedModel:
    """Lazily-loaded model with caching for prediction reuse."""

    _instance = None
    _model = None
    _checkpoint_path = None

    @classmethod
    def get_model(cls, checkpoint_path: Optional[str] = None) -> Any:
        """Get cached model instance, loading if necessary."""
        path = Path(checkpoint_path) if checkpoint_path else Path(DEFAULT_MODEL_PATH)

        if cls._model is None or str(path) != str(cls._checkpoint_path):
            cls._checkpoint_path = path
            cls._model = cls._load_model(path)

        return cls._model

    @classmethod
    def _load_model(cls, checkpoint_path: Path):
        """Resolve local/Hub weights and load the unchanged architecture on CPU."""
        return load_model_cpu(checkpoint_path)

    @classmethod
    def clear_cache(cls):
        """Clear model cache."""
        cls._model = None
        cls._checkpoint_path = None


class ImageCache:
    """Cache for raw probabilities and predictions, independent of threshold/opacity."""

    _cache = {}

    @classmethod
    def get(cls, image_hash: str, model_path: str, mode: str):
        """Get cached probabilities for one inference mode."""
        key = (image_hash, model_path, mode)
        return cls._cache.get(key)

    @classmethod
    def set(cls, image_hash: str, model_path: str, mode: str, result: Dict):
        """Cache probabilities independently for each inference mode."""
        key = (image_hash, model_path, mode)
        cls._cache[key] = result

    @classmethod
    def clear(cls):
        """Clear image cache."""
        cls._cache = {}


def preprocess_image_for_inference(image: np.ndarray) -> torch.Tensor:
    """Preprocess image for inference."""
    # Image is already RGB (from cv2.imread with IMREAD_COLOR or converted)
    image = cv2.resize(image, (INPUT_SIZE, INPUT_SIZE))

    image = image.astype(np.float32) / 255.0
    image = (image - MEAN) / STD

    return torch.from_numpy(image).permute(2, 0, 1).float().unsqueeze(0)


def run_inference(image: np.ndarray, model_path: str, mode: str = "fast") -> Dict[str, Any]:
    """Run Fast/Experimental TTA inference; cache probabilities by mode."""
    # Create image hash for caching
    image_bytes = cv2.imencode('.jpg', image)[1].tobytes()
    image_hash = hashlib.md5(image_bytes).hexdigest()[:12]

    # Check cache for raw probabilities
    cached = ImageCache.get(image_hash, model_path, mode)
    if cached is not None:
        return cached

    # Load model
    model = CachedModel.get_model(model_path)

    result = predict_with_tta(image, model, preprocess_image_for_inference, mode=mode)
    ImageCache.set(image_hash, model_path, mode, result)

    return result


def create_mask_overlay(original_rgb: np.ndarray, mask: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """Create overlay visualization with teal mask color, preserving unmasked pixels.

    Args:
        original_rgb: Original image in RGB format (H, W, 3)
        mask: Binary mask at 512x512 (H, W)
        alpha: Opacity of the mask overlay (0.0 to 1.0)

    Returns:
        Overlay image at original dimensions in RGB format
    """
    # Resize mask to original image size
    mask_resized = cv2.resize(
        mask.astype(np.uint8), (original_rgb.shape[1], original_rgb.shape[0]),
        interpolation=cv2.INTER_NEAREST
    )

    # Create teal overlay color (BGR: 255, 255, 0 -> converted to RGB: 0, 255, 255)
    overlay = original_rgb.copy()
    teal_color = np.array([0, 255, 255], dtype=np.uint8)  # Teal in RGB

    # Apply overlay only where mask is 1
    for c in range(3):
        overlay[:, :, c] = np.where(
            mask_resized == 1,
            (1 - alpha) * original_rgb[:, :, c] + alpha * teal_color[c],
            original_rgb[:, :, c]
        )

    return overlay.astype(np.uint8)


def create_probability_heatmap(original_rgb: np.ndarray, probability: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """Create foreground probability heatmap overlay.

    Args:
        original_rgb: Original image in RGB format (H, W, 3)
        probability: Probability map at 512x512
        alpha: Opacity of the heatmap (0.0 to 1.0)

    Returns:
        Heatmap overlay at original dimensions in RGB format
    """
    # Resize probability to original image size
    prob_resized = cv2.resize(probability, (original_rgb.shape[1], original_rgb.shape[0]))

    # Create heatmap (cyan for glass probability - teal-ish)
    heatmap = np.zeros_like(original_rgb)
    heatmap[:, :, 0] = 0  # Red = 0
    heatmap[:, :, 1] = (prob_resized * 255).astype(np.uint8)  # Green channel from probability
    heatmap[:, :, 2] = (prob_resized * 255).astype(np.uint8)  # Blue channel from probability

    # Blend with original
    combined = cv2.addWeighted(original_rgb, 1 - alpha, heatmap, alpha, 0)
    return combined.astype(np.uint8)


def load_evaluation_metrics() -> Optional[Dict]:
    """Load evaluation metrics from JSON file."""
    metrics_path = Path(__file__).parent / 'assets' / 'metrics' / 'corrected_v1_test_results.json'

    if metrics_path.exists():
        with open(metrics_path, 'r') as f:
            return json.load(f)
    return None


# ============================================================
# Sidebar - Model Settings removed, threshold/opacity with caching
# ============================================================
st.sidebar.title("GlassSeg AI")
st.sidebar.markdown("---")
st.sidebar.markdown("Transparent Object Segmentation Studio")

# Threshold settings - use session state to prevent rerun on slider change
if 'threshold' not in st.session_state:
    st.session_state['threshold'] = 0.5
if 'alpha' not in st.session_state:
    st.session_state['alpha'] = 0.5
if 'show_heatmap' not in st.session_state:
    st.session_state['show_heatmap'] = False
if 'refine_mask' not in st.session_state:
    st.session_state['refine_mask'] = False
if 'refinement_strength' not in st.session_state:
    st.session_state['refinement_strength'] = 0.5

st.sidebar.subheader("Inference")
mode_label = st.sidebar.radio(
    "Inference Mode", ("Fast", "Experimental TTA"), index=0,
    help="Fast: one view. Experimental TTA: original, horizontal flip, 90° and 270° views; fused sequentially."
)
inference_mode = "precision" if mode_label == "Experimental TTA" else "fast"

st.sidebar.subheader("Threshold & Opacity")
threshold = st.sidebar.slider(
    "Classification Threshold",
    0.0, 1.0,
    value=st.session_state['threshold'],
    step=0.05
)
st.session_state['threshold'] = threshold

alpha = st.sidebar.slider(
    "Overlay Opacity",
    0.0, 1.0,
    value=st.session_state['alpha'],
    step=0.05
)
st.session_state['alpha'] = alpha

show_heatmap = st.sidebar.checkbox(
    "Probability Heatmap",
    value=st.session_state.get('show_heatmap', False)
)
st.session_state['show_heatmap'] = show_heatmap

# Refinement settings
st.sidebar.subheader("Refinement")
refine_mask = st.sidebar.checkbox(
    "Apply Mask Refinement",
    value=st.session_state.get('refine_mask', False)
)
st.session_state['refine_mask'] = refine_mask

refinement_strength = st.sidebar.slider(
    "Refinement Strength",
    0.0, 1.0,
    value=st.session_state.get('refinement_strength', 0.5),
    step=0.1,
    disabled=not refine_mask
)
st.session_state['refinement_strength'] = refinement_strength


# ============================================================
# Main content - Tabs
# ============================================================
st.title("GlassSeg AI — Transparent Object Segmentation Studio")
st.markdown("---")

# Tabs
tab1, tab2, tab3 = st.tabs(["Segmentation", "Model Performance", "About"])


with tab1:
    # Upload section
    st.markdown("## Image Input")

    input_mode = st.radio(
        "Select Input Mode",
        ("Upload Image", "Camera Capture", "Sample Images"),
        horizontal=True,
        label_visibility="collapsed"
    )

    uploaded_image_rgb: Optional[np.ndarray] = None
    original_dims: Optional[Tuple[int, int]] = None

    # Mode 1: Upload Image
    if input_mode == "Upload Image":
        uploaded_file = st.file_uploader(
            "Upload an image",
            type=["jpg", "jpeg", "png"],
            help="Upload a JPG, JPEG, or PNG image (max 10 MB)"
        )

        if uploaded_file is not None:
            file_size = len(uploaded_file.getvalue())

            # Read image
            image_bgr = np.array(bytearray(uploaded_file.read()), dtype=np.uint8)
            image_bgr = cv2.imdecode(image_bgr, cv2.IMREAD_COLOR)

            # Validate
            if image_bgr is not None:
                uploaded_image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
                valid, msg = validate_image(uploaded_image_rgb, file_size)

                if not valid:
                    st.error(f"⚠️ {msg}")
                    uploaded_image_rgb = None
                else:
                    original_dims = uploaded_image_rgb.shape[:2]
                    st.image(uploaded_image_rgb, caption=f"Uploaded Image {file_size / 1024:.1f} KB", width="stretch")
                    # Clear stale predictions when selecting new image
                    if 'inference_results' in st.session_state:
                        del st.session_state['inference_results']
                    st.session_state['inference_image'] = uploaded_image_rgb
            else:
                st.error("⚠️ Failed to decode image")

    # Mode 2: Camera Capture
    elif input_mode == "Camera Capture":
        # Native camera clearing via st.camera_input empty state
        # Use stable key for consistent widget behavior
        camera_input = st.camera_input(
            "Take a photo",
            key=CAMERA_KEY,
            resolution="720p",
            width=600,
        )

        if camera_input is not None:
            # Read image from camera capture
            image = Image.open(camera_input)

            # Use PIL.ImageOps.exif_transpose for EXIF orientation
            image = ImageOps.exif_transpose(image)

            uploaded_image_rgb = np.array(image)

            # Convert to RGB if necessary (camera returns RGBA or RGB)
            if len(uploaded_image_rgb.shape) == 3 and uploaded_image_rgb.shape[2] == 4:
                # Handle RGBA - blend with white background for transparency
                alpha_channel = uploaded_image_rgb[:, :, 3] / 255.0
                uploaded_image_rgb = (
                    uploaded_image_rgb[:, :, :3] * alpha_channel[:, :, np.newaxis] +
                    np.array([255, 255, 255]) * (1 - alpha_channel[:, :, np.newaxis])
                ).astype(np.uint8)

            uploaded_image_rgb = uploaded_image_rgb.astype(np.uint8)

            # Validate
            file_size = len(camera_input.getvalue())
            valid, msg = validate_image(uploaded_image_rgb, file_size)

            if not valid:
                st.error(f"⚠️ {msg}")
                uploaded_image_rgb = None
            else:
                original_dims = uploaded_image_rgb.shape[:2]
                # Clear stale predictions when capturing new photo
                if 'inference_results' in st.session_state:
                    del st.session_state['inference_results']
                st.session_state['inference_image'] = uploaded_image_rgb

                # Display captured image with native column width
                st.image(uploaded_image_rgb, caption="Captured Image", width="stretch")

    # Mode 3: Sample Images
    else:
        st.markdown("### Sample Images")
        if SAMPLES_DIR.exists():
            sample_files = sorted(SAMPLES_DIR.glob("*.jpg"))[:9]
            cols = st.columns(3)
            selected_sample_key = st.session_state.get('selected_sample_key', 0)

            for i, sample_file in enumerate(sample_files):
                col_idx = i % 3
                with cols[col_idx]:
                    st.image(str(sample_file), caption=sample_file.stem, width=200)
                    # Use a unique key that changes when a new sample is selected
                    if st.button("Analyze", key=f"sample_{sample_file.stem}_{i}"):
                        try:
                            image_bgr = cv2.imread(str(sample_file))
                            if image_bgr is not None:
                                uploaded_image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
                                original_dims = uploaded_image_rgb.shape[:2]
                                # Store selected sample info
                                st.session_state['selected_sample_key'] = i
                                st.session_state['sample_selected'] = str(sample_file)
                                # Clear stale predictions when selecting sample
                                if 'inference_results' in st.session_state:
                                    del st.session_state['inference_results']
                                st.session_state['inference_image'] = uploaded_image_rgb
                        except Exception as e:
                            st.error(f"Error loading sample: {e}")
        else:
            st.info("No sample images available")

    # Inference section
    # Check if we have an image to process
    has_image = (
        ('inference_image' in st.session_state and st.session_state['inference_image'] is not None) or
        (input_mode == "Upload Image" and uploaded_image_rgb is not None)
    )

    results_by_mode = st.session_state.get('inference_results', {})
    if has_image or results_by_mode:
        # Get the image from session state (set when sample/camera selected)
        display_image = st.session_state.get('inference_image', uploaded_image_rgb)

        if display_image is not None:
            st.markdown("---")
            st.markdown("### Inference Results")
            if inference_mode not in results_by_mode:
                if st.button(f"Run {mode_label} Inference", type="primary"):
                    with st.spinner(f"Running {mode_label} inference..."):
                        try:
                            results_by_mode[inference_mode] = run_inference(
                                display_image, DEFAULT_MODEL_PATH, inference_mode
                            )
                            st.session_state['inference_results'] = results_by_mode
                            st.session_state['inference_image'] = display_image
                            st.success(f"{mode_label} inference complete!")
                        except ModelLoadError as error:
                            st.error(str(error))
                        except Exception:
                            st.error("Inference failed. Please try again.")
            else:
                if st.button("Re-run Inference (clear cache)", type="secondary"):
                    del results_by_mode[inference_mode]
                    st.session_state['inference_results'] = results_by_mode
                    st.rerun()

            if inference_mode in results_by_mode:
                result = results_by_mode[inference_mode]
                display_image = st.session_state.get('inference_image')

                if display_image is not None:
                    # Use native st.columns
                    col1, col2, col3 = st.columns(3)

                    with col1:
                        st.markdown("**Original**")
                        st.image(display_image, caption="Input Image", width="stretch")

                    with col2:
                        st.markdown("**Mask**")
                        # Threshold/refine cached fused probabilities, never individual views.
                        glass_prob = result['foreground_probability']
                        output_size = (display_image.shape[1], display_image.shape[0])
                        mask_512_raw = postprocess_probability(glass_prob, threshold)
                        mask_512 = postprocess_probability(
                            glass_prob, threshold, refine_mask, refinement_strength
                        )
                        mask_original = postprocess_probability(
                            glass_prob, threshold, refine_mask, refinement_strength, output_size
                        )

                        # Create colorized mask for display (teal = 0,255,255 in RGB)
                        mask_color = np.zeros((mask_original.shape[0], mask_original.shape[1], 3), dtype=np.uint8)
                        mask_color[mask_original == 1] = [0, 255, 255]  # Teal
                        st.image(mask_color, caption="Binary Mask", width="stretch")

                    with col3:
                        st.markdown("**Overlay**")
                        if show_heatmap:
                            overlay = create_probability_heatmap(display_image, glass_prob, alpha)
                        else:
                            overlay = create_mask_overlay(display_image, mask_512, alpha)
                        st.image(overlay, caption="Overlay", width="stretch")

                    # Refinement comparison
                    if refine_mask and refinement_strength > 0:
                        st.markdown("---")
                        st.markdown("## Raw vs Refined")

                        # Compute metrics
                        raw_coverage = 100 * np.sum(mask_512_raw > 0) / mask_512_raw.size
                        refined_coverage = 100 * np.sum(mask_512 > 0) / mask_512.size

                        mask_orig_raw = cv2.resize((mask_512_raw > 0).astype(np.uint8), (display_image.shape[1], display_image.shape[0]), interpolation=cv2.INTER_NEAREST)
                        mask_orig_refined = cv2.resize((mask_512 > 0).astype(np.uint8), (display_image.shape[1], display_image.shape[0]), interpolation=cv2.INTER_NEAREST)

                        col_raw, col_refined = st.columns(2)
                        with col_raw:
                            st.markdown("**Raw Mask**")
                            raw_color = np.stack([mask_orig_raw]*3, axis=-1) * 255
                            st.image(raw_color, width="stretch")
                            st.caption(f"Coverage: {raw_coverage:.1f}%")
                        with col_refined:
                            st.markdown("**Refined Mask**")
                            refined_color = np.stack([mask_orig_refined]*3, axis=-1) * 255
                            st.image(refined_color, width="stretch")
                            st.caption(f"Coverage: {refined_coverage:.1f}%")

                    # Metrics Dashboard
                    st.markdown("---")
                    st.markdown("## Metrics")

                    col_a, col_b, col_c = st.columns(3)

                    with col_a:
                        st.metric("Coverage", f"{100 * mask_original.mean():.1f}%")

                    with col_b:
                        st.metric("Latency", f"{result['latency_ms']:.1f} ms")

                    with col_c:
                        st.metric("Mode / Threshold", mode_label, f"{threshold:.2f}")

                    # Download section
                    st.markdown("---")
                    st.markdown("### Downloads")

                    col_d1, col_d2 = st.columns(2)

                    with col_d1:
                        # Create mask PNG at original dimensions (only 0 and 255)
                        mask_original = cv2.resize((mask_512 > 0).astype(np.uint8), (display_image.shape[1], display_image.shape[0]), interpolation=cv2.INTER_NEAREST)
                        mask_binary = mask_original * 255  # Ensure only 0 and 255
                        mask_png = cv2.imencode('.png', mask_binary)[1].tobytes()
                        st.download_button(
                            label="Download Mask (PNG)",
                            data=mask_png,
                            file_name="glass_mask.png",
                            mime="image/png"
                        )

                    with col_d2:
                        # Create overlay at full opacity for download
                        if show_heatmap:
                            download_overlay = create_probability_heatmap(display_image, glass_prob, 1.0)
                        else:
                            download_overlay = create_mask_overlay(display_image, mask_512, 1.0)

                        overlay_png = cv2.imencode('.png', download_overlay)[1].tobytes()
                        st.download_button(
                            label="Download Overlay (PNG)",
                            data=overlay_png,
                            file_name="glass_overlay.png",
                            mime="image/png"
                        )

    elif input_mode == "Upload Image":
        st.info("Upload an image, take a photo, or select a sample to begin...")

with tab2:
    st.markdown("## Model Performance")

    metrics = load_evaluation_metrics()

    if metrics:
        overall = metrics.get('overall', {})

        # Main metrics
        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Glass IoU", f"{overall.get('glass_iou', 0):.2%}")

        with col2:
            st.metric("Dice Score", f"{overall.get('dice', 0):.2%}")

        with col3:
            st.metric("Pixel Accuracy", f"{overall.get('pixel_accuracy', 0):.2%}")

        st.markdown(f"**Inference Latency:** {overall.get('latency_ms', 0):.1f} ms per image")

        # Detailed metrics by difficulty
        st.markdown("---")
        st.markdown("### Performance by Difficulty")

        for difficulty in ['easy', 'hard']:
            if difficulty in metrics:
                d_metrics = metrics[difficulty]
                st.markdown(f"**{difficulty.capitalize()} Set** ({d_metrics.get('images', 0)} images)")
                col_e, col_h, col_i, col_d = st.columns(4)

                with col_e:
                    st.metric("Glass IoU", f"{d_metrics.get('glass_iou', 0):.2%}")
                with col_h:
                    st.metric("Dice", f"{d_metrics.get('dice', 0):.2%}")
                with col_i:
                    st.metric("Precision", f"{d_metrics.get('precision', 0):.2%}")
                with col_d:
                    st.metric("Recall", f"{d_metrics.get('recall', 0):.2%}")
                st.markdown("---")

        # Training curves (if available)
        training_path = Path(__file__).parent / 'assets' / 'metrics' / 'training_history.json'
        if training_path.exists():
            st.markdown("### Training Progress")
            try:
                with open(training_path, 'r') as f:
                    training_history = json.load(f)

                # Check if we have matplotlib available
                try:
                    import matplotlib
                    matplotlib.use('Agg')
                    import matplotlib.pyplot as plt

                    if training_history.get('epochs'):
                        fig, ax = plt.subplots(figsize=(10, 4))
                        epochs = [0] + [row['epoch'] for row in training_history['epochs']]
                        ax.plot(epochs, [training_history['initial_validation']['glass_iou']] + [row['validation']['glass_iou'] for row in training_history['epochs']], label='Glass IoU', color='#00ffd5')
                        ax.plot(epochs, [training_history['initial_validation']['background_iou']] + [row['validation']['background_iou'] for row in training_history['epochs']], label='Background IoU', color='#0099cc', alpha=0.7)
                        ax.set_xlabel('Epoch')
                        ax.set_ylabel('IoU Score')
                        ax.set_title('Model Training Progress')
                        ax.legend()
                        ax.grid(True, alpha=0.3)
                        ax.set_facecolor('#0d1117')
                        fig.patch.set_facecolor('#0d1117')
                        st.pyplot(fig)
                except ImportError:
                    st.info("Training curves require matplotlib")
                except Exception as e:
                    st.info(f"Could not load training history: {e}")
            except Exception as e:
                st.info(f"Could not load training history: {e}")
    else:
        st.info("No evaluation metrics available")

with tab3:
    st.markdown("## About")

    st.markdown("""
    ### GlassSeg AI — Transparent Object Segmentation Studio

    **GlassSeg** is a deep learning model for segmenting glass in architectural images.

    **Architecture:**
    - **Model**: DeepLabV3Plus with ResNet50 backbone
    - **Training**: End-to-end semantic segmentation
    - **Input**: RGB images (512×512)
    - **Output**: Binary mask highlighting glass regions

    **Model Performance** (on test set of 4,428 images):
    - **Overall Glass IoU**: 89.1%
    - **Dice Score**: 94.2%
    - **Pixel Accuracy**: 96.8%
    - **Inference Latency**: ~355 ms (CPU)

    **Limitations:**
    - Model trained on Trans10K dataset; may not generalize to all architectural styles
    - Performance may vary on reflective or transparent surfaces
    - Complex glazing patterns with high reflectivity may have reduced accuracy
    - Model assumes typical lighting conditions

    **Built with:**
    - PyTorch
    - Streamlit
    - OpenCV
    - segmentation-models-pytorch

    **Usage:**
    1. Upload an image or use camera capture
    2. Adjust classification threshold and overlay opacity
    3. Click "Run Inference" to segment glass regions
    4. Download masks or overlays as PNG files

    ---

    <small>🛠️ Built with PyTorch, Streamlit, and OpenCV. Model: DeepLabV3Plus with ResNet50 backbone.</small>
    """)


# Footer
st.markdown("---")
st.markdown("<small>GlassSeg AI — Transparent Object Segmentation Studio</small>", unsafe_allow_html=True)