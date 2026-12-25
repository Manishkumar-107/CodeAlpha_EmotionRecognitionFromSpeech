"""Predict one file: python -m ser.predict clip.wav"""
import argparse

import torch

from .features import extract, load_audio
from .model import CRNN


def load_model(path="outputs/model.pt"):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model = CRNN(ck["mean"].shape[0], len(ck["emotions"]))
    model.load_state_dict(ck["state"])
    return model.eval(), ck


@torch.no_grad()
def predict(audio, model, ck):
    """audio is a path or file object. Returns {emotion: probability}."""
    x = (extract(load_audio(audio)) - ck["mean"].numpy()) / ck["std"].numpy()
    probs = model(torch.from_numpy(x)[None]).softmax(1)[0]
    return dict(zip(ck["emotions"], probs.tolist()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("audio")
    ap.add_argument("--model", default="outputs/model.pt")
    args = ap.parse_args()
    result = predict(args.audio, *load_model(args.model))
    for emotion, p in sorted(result.items(), key=lambda kv: -kv[1]):
        print(f"{emotion:10s} {p:.1%}")
