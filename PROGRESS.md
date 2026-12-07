# Progress Report - Glass Segmentation Project

## Final Model: glassseg_corrected_v1

### Model Path
`outputs/deployment/glassseg_corrected_v1.pth` (102.11 MiB)

### Evaluation Metrics (from corrected_v1_test_results.json)

| Split | Images | Glass IoU | Dice | Empty Pred | Precision | Recall | Pixel Acc | Latency (ms) |
|-------|--------|-----------|------|------------|-----------|--------|-----------|--------------|
| Easy | 3,491 | 92.52% | 96.11% | 0 | 95.61% | 96.62% | 97.90% | 354.85 |
| Hard | 937 | 79.12% | 88.34% | 1 | 87.97% | 88.71% | 92.48% | 355.37 |
| **Overall** | **4,428** | **89.08%** | **94.23%** | 1 | **93.76%** | **94.70%** | **96.75%** | **354.96** |

### Confusion Matrix Counts
- TP (True Positives): 307,382,129
- FP (False Positives): 20,454,236
- FN (False Negatives): 17,216,481
- TN (True Negatives): 815,720,786

## Fast vs Experimental TTA Validation

Source: `outputs/evaluation/tta_validation_100.json` (100 validation images: 50 easy and 50 hard; no refinement). This is a fixed validation subset, not the official held-out test set.

| Mode | Split | Glass IoU | Dice | Precision | Recall | CPU latency (ms) |
|------|-------|-----------|------|-----------|--------|------------------|
| Fast | Overall | 82.25% | 88.82% | 90.10% | 90.69% | 325.64 |
| Fast | Easy | 93.25% | 96.41% | 95.74% | 97.35% | 314.64 |
| Fast | Hard | 71.25% | 81.23% | 84.47% | 84.02% | 336.63 |
| Experimental TTA | Overall | 80.65% | 87.79% | 90.04% | 89.27% | 1398.07 |
| Experimental TTA | Easy | 93.06% | 96.34% | 95.90% | 96.99% | 1381.47 |
| Experimental TTA | Hard | 68.23% | 79.25% | 84.19% | 81.56% | 1414.67 |

Fast remains the default: on this subset it has higher Glass IoU and is about 4.3× faster than four-view Experimental TTA. Latency was measured on macOS arm64 with four Torch threads and excludes file I/O, thresholding and refinement; it is hardware-specific.

The original report's Boundary IoU values are invalid (some exceed 1) because directed matches were double-counted against an inconsistent union. Those values must not be cited. The calculation is corrected in `scripts/evaluate_tta_validation.py`; rerun the 100-image benchmark to regenerate its Boundary IoU fields. Other validation metrics and the official held-out test metrics above were not changed.

Limitations: TTA does not improve every image and reduced overall IoU in this experiment. The 100-image subset does not replace full validation or held-out test evaluation, and refinement was not evaluated here.

## Secure Hugging Face Deployment

The Streamlit app now prefers `outputs/deployment/glassseg_corrected_v1.pth` (or the path in `GLASSSEG_MODEL_PATH`). If the file is absent, it downloads `glassseg_corrected_v1.pth` from the private `shloknanhoriya/GlassSeg-AI` Hugging Face repository, verifies SHA256 `76d185e3cbce6387407549485c7752297dd10c7fbe1a0bf455cb28e3a796cf49`, and only then loads it on CPU with `weights_only=True` and `encoder_weights=None`.

1. Install dependencies with `python -m pip install -r requirements.txt`.
2. For local deployment, place the checkpoint at the path above. No token or download is needed when it exists.
3. For Hub download, set `HF_TOKEN` in the environment. On Streamlit Community Cloud, add `HF_TOKEN` under **App settings → Secrets** instead:
   ```toml
   HF_TOKEN = "<your-token>"
   ```
   The token must have read access to the private repository. Never commit `.streamlit/secrets.toml`; it is already gitignored.
4. Start with `streamlit run web/app.py`. The first run downloads into the standard Hugging Face cache. Later runs reuse that cache and the in-process model instance. A missing token, denied access, network failure, or checksum mismatch produces a safe UI error; a mismatched checkpoint is never loaded.

No inference, TTA, refinement, camera, or evaluation metric behavior was changed. Download regression tests mock the Hub and perform no network requests.

## Phase 1: Checkpoint Loading and CPU Forward Pass Testing ✅ COMPLETE