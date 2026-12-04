"""Predict the disease in one or more leaf photos.

Usage:
    python src/predict.py path/to/leaf.jpg
    python src/predict.py photos_folder/ --top 3
"""
import argparse
import os

import torch
from PIL import Image

from model import eval_transform, load_checkpoint, pretty_label

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


@torch.no_grad()
def predict(model, class_names, img_size, image: Image.Image, top=3):
    x = eval_transform(img_size)(image.convert("RGB")).unsqueeze(0)
    probs = torch.softmax(model(x), dim=1)[0]
    p, i = probs.topk(min(top, len(class_names)))
    return [(class_names[k], float(v)) for v, k in zip(p, i)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+", help="image files or folders")
    ap.add_argument("--model", default="outputs/leaf_model.pt")
    ap.add_argument("--top", type=int, default=3)
    args = ap.parse_args()

    model, class_names, img_size = load_checkpoint(args.model)
    files = []
    for p in args.paths:
        if os.path.isdir(p):
            files += sorted(os.path.join(p, f) for f in os.listdir(p) if f.lower().endswith(IMG_EXT))
        else:
            files.append(p)

    for f in files:
        results = predict(model, class_names, img_size, Image.open(f), args.top)
        print(f"\n{f}")
        for name, prob in results:
            print(f"  {prob * 100:5.1f}%  {pretty_label(name)}")


if __name__ == "__main__":
    main()
