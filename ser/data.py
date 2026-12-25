"""Find audio files and read labels and speaker IDs from their names."""
import re
from pathlib import Path

import numpy as np

# RAVDESS "calm" is merged into "neutral"
RAVDESS = {"01": "neutral", "02": "neutral", "03": "happy", "04": "sad",
           "05": "angry", "06": "fearful", "07": "disgust", "08": "surprised"}
TESS = {"neutral": "neutral", "happy": "happy", "sad": "sad", "angry": "angry",
        "fear": "fearful", "disgust": "disgust", "ps": "surprised"}
# EMO-DB uses German initials; boredom (L) is dropped
EMODB = {"N": "neutral", "F": "happy", "T": "sad", "W": "angry",
         "A": "fearful", "E": "disgust"}


def parse_file(path):
    """Return (emotion, speaker_id), or None if the name is not recognised."""
    name = Path(path).stem
    if m := re.fullmatch(r"\d\d-\d\d-(\d\d)-\d\d-\d\d-\d\d-(\d\d)", name):
        label, speaker = RAVDESS.get(m[1]), f"ravdess_{m[2]}"
    elif m := re.fullmatch(r"(OAF|YAF|OA)_.+_([A-Za-z]+)", name):
        speaker = "tess_" + ("OAF" if m[1] == "OA" else m[1])
        label = TESS.get(m[2].lower())
    elif m := re.fullmatch(r"(\d\d)[ab]\d\d([WLEAFTN])[a-z]?", name):
        label, speaker = EMODB.get(m[2]), f"emodb_{m[1]}"
    else:
        return None
    return (label, speaker) if label else None


def scan(data_dir):
    items, seen = [], set()
    for path in sorted(Path(data_dir).rglob("*.wav")):
        # some RAVDESS/TESS downloads contain the same files twice
        parsed = parse_file(path)
        if parsed and path.name not in seen:
            seen.add(path.name)
            items.append((str(path), *parsed))
    return items


def speaker_split(items, seed=42, frac=0.15):
    """Train/val/test with no speaker shared between them.

    TESS has only two speakers, so it is used for training only.
    """
    speakers = sorted({s for _, _, s in items if not s.startswith("tess_")})
    if len(speakers) < 3:
        raise ValueError("Need 3+ RAVDESS/EMO-DB speakers for a speaker-independent split.")
    np.random.default_rng(seed).shuffle(speakers)
    n = max(1, round(len(speakers) * frac))
    test, val = set(speakers[:n]), set(speakers[n:2 * n])
    return ([i for i in items if i[2] not in test | val],
            [i for i in items if i[2] in val],
            [i for i in items if i[2] in test])
