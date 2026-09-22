import torch

def compute_iou(preds, targets, num_classes=2, eps=1e-6):
    preds = preds.argmax(1)
    ious = []
    for cls in range(num_classes):
        pred_c = (preds == cls)
        tgt_c = (targets == cls)
        inter = (pred_c & tgt_c).sum().float()
        union = (pred_c | tgt_c).sum().float()
        ious.append((inter / (union + eps)).item())
    return ious  # [background_iou, glass_iou]