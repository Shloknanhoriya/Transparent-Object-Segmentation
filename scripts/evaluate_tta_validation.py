#!/usr/bin/env python3
"""Fixed 100-image validation comparison; never modifies official test results."""
import argparse
import hashlib
import json
import platform
from pathlib import Path

import cv2
import numpy as np
import segmentation_models_pytorch as smp
import torch

from src.glassseg.inference import GlassSegInference
from src.glassseg.mask_utils import extract_ground_truth
from src.glassseg.tta import postprocess_probability, predict_with_tta

PROJECT = Path(__file__).resolve().parent.parent
DATASET = PROJECT / "data/raw/trans10k/validation"
CHECKPOINT = PROJECT / "outputs/deployment/glassseg_corrected_v1.pth"
OUTPUT = PROJECT / "outputs/evaluation/tta_validation_100.json"
METRICS = ("glass_iou", "dice", "boundary_iou", "precision", "recall")


def fixed_subset():
    """50 evenly spaced filenames from each split: deterministic and reproducible."""
    pairs = []
    for split in ("easy", "hard"):
        candidates = sorted((DATASET / split / "images").glob("*.jpg"))
        if len(candidates) < 50:
            raise RuntimeError(f"Need 50 {split} validation images; found {len(candidates)}")
        indices = np.linspace(0, len(candidates) - 1, 50, dtype=int)
        for index in indices:
            image = candidates[index]
            mask = DATASET / split / "masks" / f"{image.stem}_mask.png"
            if not mask.is_file():
                raise FileNotFoundError(mask)
            pairs.append((split, image, mask))
    return pairs


def boundary_iou(pred, gt, dilation_ratio=0.02):
    """Compute set IoU between symmetric, tolerance-width boundary bands."""
    pred, gt = np.asarray(pred) > 0, np.asarray(gt) > 0
    if pred.ndim != 2 or pred.shape != gt.shape:
        raise ValueError("Boundary IoU requires equally sized 2D masks")
    if not pred.any() and not gt.any():
        return 1.0
    if not pred.any() or not gt.any():
        return 0.0
    radius = max(1, int(np.ceil(dilation_ratio * np.hypot(*pred.shape))))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2 * radius + 1, 2 * radius + 1))

    def boundary_band(mask):
        padded = np.pad(mask.astype(np.uint8), radius)
        dilated = cv2.dilate(padded, kernel)
        eroded = cv2.erode(padded, kernel)
        return (dilated > eroded)[radius:-radius, radius:-radius]

    pred_boundary = boundary_band(pred)
    gt_boundary = boundary_band(gt)
    intersection = np.count_nonzero(pred_boundary & gt_boundary)
    union = np.count_nonzero(pred_boundary | gt_boundary)
    return float(intersection / union) if union else 1.0


def metrics(pred, gt, latency_ms):
    pred, gt = pred.astype(bool), gt.astype(bool)
    tp = int(np.count_nonzero(pred & gt))
    pred_count, gt_count = int(pred.sum()), int(gt.sum())
    union = pred_count + gt_count - tp
    return {
        "glass_iou": tp / union if union else 1.0,
        "dice": 2 * tp / (pred_count + gt_count) if pred_count + gt_count else 1.0,
        "boundary_iou": boundary_iou(pred, gt),
        "precision": tp / pred_count if pred_count else float(gt_count == 0),
        "recall": tp / gt_count if gt_count else 1.0,
        "latency_ms": latency_ms,
    }


def aggregate(rows):
    return {name: float(np.mean([row[name] for row in rows])) for name in (*METRICS, "latency_ms")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=torch.get_num_threads())
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    torch.set_num_threads(args.threads)

    pairs = fixed_subset()
    assert len(pairs) == 100
    model = smp.DeepLabV3Plus(
        encoder_name="resnet50", encoder_weights=None, in_channels=3, classes=2
    )
    with CHECKPOINT.open("rb") as file:
        checkpoint_sha256 = hashlib.file_digest(file, "sha256").hexdigest()
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    preprocess = GlassSegInference.preprocess_array

    images = []
    for split, image_path, mask_path in pairs:
        bgr = cv2.imread(str(image_path))
        if bgr is None:
            raise FileNotFoundError(image_path)
        image = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        gt = extract_ground_truth(mask_path, image_path.name, image.shape)
        images.append((split, image_path, image, gt))

    # Exclude model initialization/warm-up from measured image latencies.
    predict_with_tta(images[0][2], model, preprocess)
    details, modes = [], {"fast": [], "precision": []}
    for index, (split, image_path, image, gt) in enumerate(images, 1):
        detail = {"split": split, "image": image_path.name,
                  "original_size": [image.shape[1], image.shape[0]]}
        for mode in ("fast", "precision"):
            result = predict_with_tta(image, model, preprocess, mode=mode)
            prediction = postprocess_probability(
                result["foreground_probability"], threshold=0.5,
                output_size=(image.shape[1], image.shape[0]),
            )
            row = metrics(prediction, gt, result["latency_ms"])
            modes[mode].append({**row, "split": split})
            detail[mode] = row
        details.append(detail)
        if index % 10 == 0:
            print(f"Evaluated {index}/100 images", flush=True)

    report = {
        "evaluation_type": "validation_tta_comparison_not_official_test",
        "checkpoint": {"path": str(CHECKPOINT.relative_to(PROJECT)), "sha256": checkpoint_sha256},
        "subset": {
            "images": 100, "easy": 50, "hard": 50,
            "selection": "50 evenly spaced, lexicographically sorted filenames per split",
            "image_ids": [row["image"] for row in details],
        },
        "protocol": {
            "input_size": [512, 512], "threshold": 0.5, "refinement": False,
            "precision_views": ["original", "horizontal_flip", "rotate_90_cw", "rotate_270_cw"],
            "metrics_resolution": "original image dimensions; nearest-neighbor mask resizing",
            "boundary_iou": "set IoU of symmetric dilated-eroded boundary bands; radius=ceil(0.02*image_diagonal)",
            "latency": "CPU mean over 100; preprocessing, forward passes, inversion and fusion; excludes I/O, thresholding, refinement and warm-up",
            "torch_threads": args.threads, "torch_version": torch.__version__,
            "opencv_version": cv2.__version__, "platform": platform.platform(),
        },
        "modes": {
            mode: {
                "overall": aggregate(rows),
                **{split: aggregate([row for row in rows if row["split"] == split])
                   for split in ("easy", "hard")},
            } for mode, rows in modes.items()
        },
        "per_image": details,
    }
    if OUTPUT.name == "corrected_v1_test_results.json":
        raise RuntimeError("Refusing to overwrite official test metrics")
    with OUTPUT.open("w") as file:
        json.dump(report, file, indent=2)
    for mode in ("fast", "precision"):
        for split in ("overall", "easy", "hard"):
            row = report["modes"][mode][split]
            print(mode, split, " ".join(f"{key}={row[key]:.6f}" for key in (*METRICS, "latency_ms")))
    print(f"Saved separate validation report: {OUTPUT}")


if __name__ == "__main__":
    main()
