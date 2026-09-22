import yaml
import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torch import nn
from tqdm import tqdm

from src.glassseg.data.dataset import GlassSegDataset
from src.glassseg.data.transforms import get_train_transform, get_val_transform
from src.glassseg.models.baseline import get_baseline_model
from src.glassseg.utils.metrics import compute_iou


def get_device():
    if torch.cuda.is_available():
        return "cuda"
    elif torch.backends.mps.is_available():
        return "mps"
    else:
        return "cpu"


def main(
    cfg_path,
    epochs=None,
    batch_size=None,
    limit_train=None,
    limit_val=None
):
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    device = get_device()
    print(f"Using device: {device}")

    # Override config values from command line
    if epochs is not None:
        cfg["epochs"] = epochs

    if batch_size is not None:
        cfg["batch_size"] = batch_size

    # M2 Mac stability
    if device == "mps":
        cfg["num_workers"] = 0

    # Datasets
    train_ds = GlassSegDataset(
        cfg["data_root"],
        "train",
        get_train_transform(cfg["image_size"])
    )

    val_ds = GlassSegDataset(
        cfg["data_root"],
        "validation",
        get_val_transform(cfg["image_size"])
    )

    # Limit datasets for smoke testing
    if limit_train is not None:
        limit_train = min(limit_train, len(train_ds))
        train_ds = Subset(train_ds, range(limit_train))

    if limit_val is not None:
        limit_val = min(limit_val, len(val_ds))
        val_ds = Subset(val_ds, range(limit_val))

    print(f"Training samples: {len(train_ds)}")
    print(f"Validation samples: {len(val_ds)}")
    print(f"Epochs: {cfg['epochs']}")
    print(f"Batch size: {cfg['batch_size']}")

    # DataLoaders
    train_dl = DataLoader(
        train_ds,
        batch_size=cfg["batch_size"],
        shuffle=True,
        num_workers=cfg["num_workers"]
    )

    val_dl = DataLoader(
        val_ds,
        batch_size=cfg["batch_size"],
        num_workers=cfg["num_workers"]
    )

    # Model
    model = get_baseline_model().to(device)

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["lr"]
    )

    criterion = nn.CrossEntropyLoss()

    # Checkpoint directory
    Path(cfg["checkpoint_dir"]).mkdir(
        parents=True,
        exist_ok=True
    )

    best_iou = 0.0

    # Training
    for epoch in range(cfg["epochs"]):

        model.train()
        train_loss = 0.0

        for images, masks in tqdm(
            train_dl,
            desc=f"epoch {epoch + 1}/{cfg['epochs']}"
        ):
            images = images.to(device)
            masks = masks.to(device)

            opt.zero_grad()

            out = model(images)["out"]

            loss = criterion(out, masks)

            loss.backward()
            opt.step()

            train_loss += loss.item()

        # Validation
        model.eval()
        ious = []

        with torch.no_grad():
            for images, masks in val_dl:

                images = images.to(device)
                masks = masks.to(device)

                out = model(images)["out"]

                ious.append(
                    compute_iou(out, masks)
                )

        mean_glass_iou = sum(
            i[1] for i in ious
        ) / len(ious)

        avg_loss = train_loss / len(train_dl)

        print(
            f"epoch {epoch + 1}: "
            f"loss = {avg_loss:.4f}, "
            f"glass IoU = {mean_glass_iou:.4f}"
        )

        # Save best model
        if mean_glass_iou > best_iou:

            best_iou = mean_glass_iou

            torch.save(
                model.state_dict(),
                f"{cfg['checkpoint_dir']}/baseline_best.pth"
            )

            print(
                f"Saved best model: IoU = {best_iou:.4f}"
            )


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        default="configs/baseline.yaml"
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=None
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=None
    )

    parser.add_argument(
        "--limit-train",
        type=int,
        default=None
    )

    parser.add_argument(
        "--limit-val",
        type=int,
        default=None
    )

    args = parser.parse_args()

    main(
        args.config,
        args.epochs,
        args.batch_size,
        args.limit_train,
        args.limit_val
    )