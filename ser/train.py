"""Train and evaluate: python -m ser.train --data data"""
import argparse
import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, f1_score, recall_score)
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .config import EMOTIONS
from .data import scan, speaker_split
from .features import augment, extract, load_audio
from .model import CRNN


class Speech(Dataset):
    def __init__(self, items, mean, std, train=False, seed=0):
        self.audio = [load_audio(p) for p, _, _ in items]
        self.labels = [EMOTIONS.index(e) for _, e, _ in items]
        self.mean, self.std, self.train = mean, std, train
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        y = self.audio[i]
        if self.train:
            y = augment(y, self.rng)
        x = (extract(y) - self.mean) / self.std
        if self.train:  # SpecAugment: hide one feature band and one time span
            f = self.rng.integers(0, x.shape[0] - 10)
            t = self.rng.integers(0, x.shape[1] - 30)
            x[f:f + self.rng.integers(0, 10)] = 0
            x[:, t:t + self.rng.integers(0, 30)] = 0
        return torch.from_numpy(x), self.labels[i]


def feature_stats(items):
    """Mean and std from training clips only, to avoid data leakage."""
    x = np.concatenate([extract(load_audio(p)) for p, _, _ in items], axis=1)
    return x.mean(1, keepdims=True), x.std(1, keepdims=True) + 1e-6


@torch.no_grad()
def predict_all(model, loader, device):
    model.eval()
    truth, pred = [], []
    for x, y in loader:
        pred += model(x.to(device)).argmax(1).cpu().tolist()
        truth += y.tolist()
    return truth, pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    items = scan(args.data)
    if not items:
        raise SystemExit(f"No recognised .wav files in {args.data!r}. See README.")
    train, val, test = speaker_split(items, args.seed)
    print(f"{device} | train {len(train)}, val {len(val)}, test {len(test)}")

    mean, std = feature_stats(train)
    loader = DataLoader(Speech(train, mean, std, True, args.seed), args.batch_size,
                        shuffle=True, drop_last=len(train) % args.batch_size == 1)
    val_dl = DataLoader(Speech(val, mean, std), args.batch_size)
    test_dl = DataLoader(Speech(test, mean, std), args.batch_size)

    model = CRNN(mean.shape[0], len(EMOTIONS)).to(device)
    counts = np.bincount(loader.dataset.labels, minlength=len(EMOTIONS))
    weights = np.where(counts > 0, len(train) / np.maximum(counts, 1), 0)
    weights = weights / weights[counts > 0].mean()
    loss_fn = nn.CrossEntropyLoss(torch.tensor(weights, dtype=torch.float32, device=device),
                                  label_smoothing=0.05)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, "max", 0.5, patience=4)

    best, wait, history = -1.0, 0, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for x, y in loader:
            opt.zero_grad()
            loss = loss_fn(model(x.to(device)), y.to(device))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            total += loss.item()
        score = f1_score(*predict_all(model, val_dl, device), average="macro", zero_division=0)
        sched.step(score)
        history.append({"epoch": epoch, "loss": total / len(loader), "val_f1": score})
        print(f"epoch {epoch:02d} loss {total / len(loader):.3f} val_f1 {score:.3f}")
        if score > best:
            best, wait = score, 0
            torch.save({"state": model.state_dict(), "mean": torch.from_numpy(mean),
                        "std": torch.from_numpy(std), "emotions": EMOTIONS}, out / "model.pt")
        elif (wait := wait + 1) >= args.patience:
            break

    model.load_state_dict(torch.load(out / "model.pt", weights_only=True)["state"])
    truth, pred = predict_all(model, test_dl, device)
    present = sorted(set(truth))
    metrics = {"accuracy": accuracy_score(truth, pred),
               "macro_f1": f1_score(truth, pred, labels=present, average="macro", zero_division=0),
               "uar": recall_score(truth, pred, labels=present, average="macro", zero_division=0),
               "history": history}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    report = classification_report(truth, pred, labels=range(len(EMOTIONS)),
                                   target_names=EMOTIONS, zero_division=0)
    (out / "report.txt").write_text(report)
    print(report)
    ConfusionMatrixDisplay.from_predictions(
        truth, pred, labels=range(len(EMOTIONS)), display_labels=EMOTIONS,
        xticks_rotation=45, cmap="Blues")
    plt.tight_layout()
    plt.savefig(out / "confusion_matrix.png", dpi=150)


if __name__ == "__main__":
    main()
