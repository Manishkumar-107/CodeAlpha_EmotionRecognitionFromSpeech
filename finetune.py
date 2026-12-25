"""Fine-tune a pretrained speech model: python finetune.py --data data"""
import argparse

import numpy as np
import torch
from sklearn.metrics import classification_report, f1_score
from torch import nn
from torch.utils.data import DataLoader
from transformers import (AutoFeatureExtractor, AutoModel, get_linear_schedule_with_warmup)

from ser.config import EMOTIONS, SAMPLE_RATE
from ser.data import scan, speaker_split
from ser.features import augment, load_audio


class Net(nn.Module):
    def __init__(self, name):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(name)
        self.encoder.feature_extractor._freeze_parameters()
        size = self.encoder.config.hidden_size
        self.head = nn.Sequential(nn.Linear(size * 2, 256), nn.GELU(), nn.Dropout(0.3),
                                  nn.Linear(256, len(EMOTIONS)))

    def forward(self, x):
        h = self.encoder(x).last_hidden_state
        return self.head(torch.cat([h.mean(1), h.std(1)], dim=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--model", default="microsoft/wavlm-base-plus")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # same speaker split as ser.train, so the two scores are comparable
    train, val, test = speaker_split(scan(args.data))
    print(f"{device} | train {len(train)}, val {len(val)}, test {len(test)}")
    processor = AutoFeatureExtractor.from_pretrained(args.model)

    def loader(items, training=False):
        clips = [(load_audio(p), EMOTIONS.index(e)) for p, e, _ in items]

        def collate(batch):
            audio = [augment(y, rng) if training else y for y, _ in batch]
            x = processor(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt").input_values
            return x, torch.tensor([label for _, label in batch])

        return DataLoader(clips, args.batch_size, shuffle=training, collate_fn=collate)

    train_dl, val_dl, test_dl = loader(train, True), loader(val), loader(test)
    model = Net(args.model).to(device)
    opt = torch.optim.AdamW([{"params": model.encoder.parameters(), "lr": 3e-5},
                             {"params": model.head.parameters(), "lr": 1e-3}],
                            weight_decay=0.01)
    steps = len(train_dl) * args.epochs
    sched = get_linear_schedule_with_warmup(opt, steps // 10, steps)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)

    @torch.no_grad()
    def run(dl):
        model.eval()
        truth, pred = [], []
        for x, y in dl:
            pred += model(x.to(device)).argmax(1).cpu().tolist()
            truth += y.tolist()
        return truth, pred

    best = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        for x, y in train_dl:
            opt.zero_grad()
            with torch.autocast(device, enabled=device == "cuda"):
                loss = loss_fn(model(x.to(device)), y.to(device))
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
        score = f1_score(*run(val_dl), average="macro", zero_division=0)
        print(f"epoch {epoch:02d} loss {loss.item():.3f} val_f1 {score:.3f}")
        if score > best:
            best = score
            torch.save(model.state_dict(), "wavlm_emotion.pt")

    model.load_state_dict(torch.load("wavlm_emotion.pt", weights_only=True))
    truth, pred = run(test_dl)
    print(classification_report(truth, pred, labels=range(len(EMOTIONS)),
                                target_names=EMOTIONS, zero_division=0))


if __name__ == "__main__":
    main()
