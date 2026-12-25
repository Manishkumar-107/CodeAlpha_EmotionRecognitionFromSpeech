"""Audio loading, augmentation and MFCC features."""
import librosa
import numpy as np

from .config import DURATION, HOP_LENGTH, N_FFT, N_MFCC, SAMPLE_RATE


def load_audio(path):
    y, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True)
    y, _ = librosa.effects.trim(y, top_db=30)
    peak = np.abs(y).max() if y.size else 0
    if peak > 0:
        y = y / peak
    size = int(SAMPLE_RATE * DURATION)
    return np.pad(y[:size], (0, max(0, size - len(y)))).astype(np.float32)


def augment(y, rng):
    """Random time shift, gain and noise. Used on training clips only."""
    y = np.roll(y, rng.integers(-SAMPLE_RATE // 5, SAMPLE_RATE // 5))
    y = y * rng.uniform(0.7, 1.3)
    if rng.random() < 0.5:
        y = y + rng.normal(0, rng.uniform(0.001, 0.01), y.shape)
    return y.astype(np.float32)


def extract(y):
    """Return (120, frames): MFCC, delta and delta-delta."""
    mfcc = librosa.feature.mfcc(y=y, sr=SAMPLE_RATE, n_mfcc=N_MFCC,
                                n_fft=N_FFT, hop_length=HOP_LENGTH)
    return np.concatenate([mfcc, librosa.feature.delta(mfcc),
                           librosa.feature.delta(mfcc, order=2)]).astype(np.float32)
