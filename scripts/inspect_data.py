import argparse, random
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

p = argparse.ArgumentParser()
p.add_argument("--root", required=True, help="e.g. data/raw/trans10k/train")
p.add_argument("--n", type=int, default=200)
args = p.parse_args()

root = Path(args.root)
imgs = sorted((root / "images").glob("*"))
random.seed(0)
sample = random.sample(imgs, min(args.n, len(imgs)))

def mask_path(img):
    for ext in (".png", ".jpg", ".bmp"):
        m = root / "masks" / (img.stem + ext)
        if m.exists():
            return m
        m = root / "masks" / (img.stem + "_mask" + ext)
        if m.exists():
            return m
    return None

sizes, counts = [], {}
pairs = []
for im in sample:
    mp = mask_path(im)
    if mp is None:
        continue
    m = np.array(Image.open(mp))
    sizes.append(Image.open(im).size)
    for v, c in zip(*np.unique(m, return_counts=True)):
        counts[int(v)] = counts.get(int(v), 0) + int(c)
    pairs.append((im, m))

print(f"Total images found: {len(imgs)} | paired in sample: {len(pairs)}")
print("Unique sizes (first 5):", list(set(sizes))[:5])
tot = sum(counts.values())
for v in sorted(counts):
    print(f"mask value {v}: {100*counts[v]/tot:.2f}% of pixels")

fig, axes = plt.subplots(2, 4, figsize=(16, 8))
for ax, (im, m) in zip(axes.flat, pairs[:8]):
    ax.imshow(Image.open(im).convert("RGB"))
    ax.imshow(m, alpha=0.5, cmap="jet")
    ax.axis("off")
plt.tight_layout()
Path("outputs").mkdir(exist_ok=True)
plt.savefig("outputs/eda_grid.png", dpi=120)
print("Saved outputs/eda_grid.png")