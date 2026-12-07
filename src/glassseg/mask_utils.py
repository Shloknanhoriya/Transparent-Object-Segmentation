"""Strict binary Trans10K mask decoding; OpenCV uses BGR/BGRA."""
from pathlib import Path
import cv2
import numpy as np

ROTATE_MASKS_CW = frozenset('150 1519 1544 1557 2511 2538 2545 2642 2672 2706 2707 3703 3751 3788 3808 467 964 981'.split())
# BGR integer encodings: black, white, red, blue. Ignore alpha.
_ALLOWED = np.array([0, 0xFFFFFF, 0x0000FF, 0xFF0000], dtype=np.uint32)

def decode_mask(mask):
    if mask is None or mask.dtype != np.uint8:
        raise ValueError('Expected readable uint8 mask')
    if mask.ndim == 2:
        values = set(np.unique(mask).tolist())
        if not (values <= {0, 1} or values <= {0, 255}):
            raise ValueError(f'Unexpected grayscale palette: {values}')
        return (mask != 0).astype(np.uint8)
    if mask.ndim != 3 or mask.shape[2] not in (3, 4):
        raise ValueError(f'Unexpected mask shape: {mask.shape}')
    bgr = mask[:, :, :3].astype(np.uint32)
    codes = (bgr[:, :, 0] << 16) | (bgr[:, :, 1] << 8) | bgr[:, :, 2]
    if not np.isin(codes, _ALLOWED).all():
        bad = np.unique(codes[~np.isin(codes, _ALLOWED)])[:10]
        raise ValueError(f'Unexpected BGR palette codes: {[hex(int(x)) for x in bad]}')
    return (codes != 0).astype(np.uint8)

def extract_ground_truth(mask_path, img_name=None, image_shape=None, orientation='auto'):
    """Return binary mask before resizing. Pass image_shape in dataset code.

    auto uses dimensions to avoid double rotation, and rejects ambiguous square
    masks. raw/corrected explicitly specify the source orientation. Without
    image_shape, auto retains the legacy clockwise correction for known IDs.
    """
    if orientation not in ('auto', 'raw', 'corrected'):
        raise ValueError(f'Unexpected orientation: {orientation}')
    raw = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise FileNotFoundError(mask_path)
    fg = decode_mask(raw)
    stem = Path(img_name).stem if img_name is not None else None
    shape = tuple(image_shape[:2]) if image_shape is not None else None
    if stem in ROTATE_MASKS_CW:
        rotate = orientation == 'raw'
        if orientation == 'auto':
            if shape is None:
                rotate = True  # legacy API; no way to infer previous correction
            elif shape[0] == shape[1]:
                raise ValueError(f'Ambiguous square orientation: {mask_path}; specify raw or corrected after visual inspection')
            else:
                rotate = fg.shape != shape
        if rotate:
            fg = cv2.rotate(fg, cv2.ROTATE_90_CLOCKWISE)
    if shape is not None and fg.shape != shape:
        raise ValueError(f'Mask/image mismatch: {mask_path}: {fg.shape} vs {shape}')
    return fg
