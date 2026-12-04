"""Train a leaf disease classifier.

Expects a folder with one sub-folder per class, e.g.
    data/
      Potato___Early_blight/  img1.jpg ...
      Potato___Late_blight/   ...
      Potato___healthy/       ...

Usage:
    python src/train.py --data data --epochs 10
    python src/train.py --data data --arch smallcnn --no-pretrained   # no internet / no GPU
"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets
from sklearn.metrics import classification_report, confusion_matrix

from model import ARCHS, build_model, eval_transform, train_transform


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def split_indices(targets, val_frac, test_frac, seed):
    """Stratified split so every class appears in train/val/test."""
    rng = np.random.default_rng(seed)
    train, val, test = [], [], []
    targets = np.array(targets)
    for c in np.unique(targets):
        idx = np.where(targets == c)[0]
        rng.shuffle(idx)
        n_test = max(1, int(len(idx) * test_frac))
        n_val = max(1, int(len(idx) * val_frac))
        test += idx[:n_test].tolist()
        val += idx[n_test:n_test + n_val].tolist()
        train += idx[n_test + n_val:].tolist()
    return train, val, test


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss, correct, n = 0.0, 0, 0
    all_preds, all_labels = [], []
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = criterion(out, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            preds = out.argmax(1)
            total_loss += loss.item() * x.size(0)
            correct += (preds == y).sum().item()
            n += x.size(0)
            all_preds += preds.cpu().tolist()
            all_labels += y.cpu().tolist()
    return total_loss / n, correct / n, all_preds, all_labels


def main():
    p = argparse.ArgumentParser(description="Train a leaf disease classifier")
    p.add_argument("--data", required=True, help="folder with one sub-folder per class")
    p.add_argument("--out", default="outputs", help="where to save the model and reports")
    p.add_argument("--arch", default="mobilenet_v3_small", choices=ARCHS)
    p.add_argument("--no-pretrained", action="store_true", help="train from scratch")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--val-frac", type=float, default=0.15)
    p.add_argument("--test-frac", type=float, default=0.15)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    set_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else (
        "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Device: {device}")

    # Two views of the same folder: augmented for training, plain for evaluation
    base = datasets.ImageFolder(args.data)
    class_names = base.classes
    train_ds = datasets.ImageFolder(args.data, transform=train_transform(args.img_size))
    eval_ds = datasets.ImageFolder(args.data, transform=eval_transform(args.img_size))

    tr_idx, va_idx, te_idx = split_indices(base.targets, args.val_frac, args.test_frac, args.seed)
    print(f"Classes ({len(class_names)}): {class_names}")
    print(f"Images: train={len(tr_idx)}  val={len(va_idx)}  test={len(te_idx)}")

    dl = lambda ds, idx, shuffle: DataLoader(
        Subset(ds, idx), batch_size=args.batch_size, shuffle=shuffle,
        num_workers=args.workers, pin_memory=(device == "cuda"))
    train_loader = dl(train_ds, tr_idx, True)
    val_loader = dl(eval_ds, va_idx, False)
    test_loader = dl(eval_ds, te_idx, False)

    # Class weights handle imbalanced data (e.g. few "healthy" photos)
    counts = np.bincount(np.array(base.targets)[tr_idx], minlength=len(class_names))
    weights = torch.tensor(counts.sum() / (len(counts) * np.maximum(counts, 1)),
                           dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.05)

    model = build_model(args.arch, len(class_names), pretrained=not args.no_pretrained).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    ckpt_path = os.path.join(args.out, "leaf_model.pt")
    history, best_acc = [], -1.0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc, _, _ = run_epoch(model, train_loader, criterion, device, optimizer)
        va_loss, va_acc, _, _ = run_epoch(model, val_loader, criterion, device)
        scheduler.step()
        history.append(dict(epoch=epoch, train_loss=tr_loss, train_acc=tr_acc,
                            val_loss=va_loss, val_acc=va_acc))
        flag = ""
        if va_acc > best_acc:
            best_acc = va_acc
            torch.save({"arch": args.arch, "class_names": class_names,
                        "img_size": args.img_size, "state_dict": model.state_dict()}, ckpt_path)
            flag = "  <- saved best"
        print(f"Epoch {epoch:2d}/{args.epochs}  train loss {tr_loss:.3f} acc {tr_acc:.3f} | "
              f"val loss {va_loss:.3f} acc {va_acc:.3f}  ({time.time() - t0:.0f}s){flag}")

    # Final evaluation of the best model on the held-out test set
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    te_loss, te_acc, preds, labels = run_epoch(model, test_loader, criterion, device)
    report = classification_report(labels, preds, target_names=class_names, digits=3)
    cm = confusion_matrix(labels, preds)
    print(f"\nTest accuracy: {te_acc:.3f}\n\n{report}\nConfusion matrix:\n{cm}")

    with open(os.path.join(args.out, "history.json"), "w") as f:
        json.dump(history, f, indent=2)
    with open(os.path.join(args.out, "test_report.txt"), "w") as f:
        f.write(f"Test accuracy: {te_acc:.4f}\n\n{report}\nConfusion matrix "
                f"(rows = true, cols = predicted):\n{class_names}\n{cm}\n")
    save_plots(history, cm, class_names, args.out)
    print(f"\nSaved model to {ckpt_path}")


def save_plots(history, cm, class_names, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ep = [h["epoch"] for h in history]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(ep, [h["train_loss"] for h in history], label="train")
    ax[0].plot(ep, [h["val_loss"] for h in history], label="validation")
    ax[0].set_title("Loss"); ax[0].set_xlabel("epoch"); ax[0].legend()
    ax[1].plot(ep, [h["train_acc"] for h in history], label="train")
    ax[1].plot(ep, [h["val_acc"] for h in history], label="validation")
    ax[1].set_title("Accuracy"); ax[1].set_xlabel("epoch"); ax[1].legend()
    fig.tight_layout(); fig.savefig(os.path.join(out, "training_curves.png"), dpi=120)
    plt.close(fig)

    from model import pretty_label
    labels = [pretty_label(c) for c in class_names]
    size = max(5, len(labels) * 0.5)
    fig, ax = plt.subplots(figsize=(size + 1, size))
    im = ax.imshow(cm, cmap="Greens")
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title("Confusion matrix (test set)")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im); fig.tight_layout()
    fig.savefig(os.path.join(out, "confusion_matrix.png"), dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
