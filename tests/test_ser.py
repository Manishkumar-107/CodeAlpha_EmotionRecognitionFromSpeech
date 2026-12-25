import numpy as np
import torch

from ser.data import parse_file, speaker_split
from ser.features import extract
from ser.model import CRNN


def test_filename_parsing():
    assert parse_file("03-01-06-01-02-01-12.wav") == ("fearful", "ravdess_12")
    assert parse_file("YAF_dog_ps.wav") == ("surprised", "tess_YAF")
    assert parse_file("03a01Fa.wav") == ("happy", "emodb_03")
    assert parse_file("random.wav") is None


def test_no_speaker_overlap():
    items = [("x", "happy", f"ravdess_{i:02d}") for i in range(10)]
    items.append(("x", "sad", "tess_OAF"))
    train, val, test = speaker_split(items)
    sets = [{i[2] for i in part} for part in (train, val, test)]
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
    assert "tess_OAF" in sets[0]


def test_shapes():
    x = extract(np.random.default_rng(0).normal(0, 0.1, 48_000).astype(np.float32))
    assert x.shape[0] == 120
    assert CRNN(120, 7)(torch.from_numpy(x)[None]).shape == (1, 7)
