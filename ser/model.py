"""CNN + bidirectional LSTM with attention pooling."""
import torch
from torch import nn


def block(c_in, c_out):
    return nn.Sequential(
        nn.Conv1d(c_in, c_out, 5, padding=2), nn.BatchNorm1d(c_out),
        nn.GELU(), nn.MaxPool1d(2), nn.Dropout(0.2))


class CRNN(nn.Module):
    def __init__(self, n_features, n_classes, hidden=128):
        super().__init__()
        self.cnn = nn.Sequential(block(n_features, 128), block(128, 128), block(128, 256))
        self.lstm = nn.LSTM(256, hidden, batch_first=True, bidirectional=True)
        self.attention = nn.Linear(hidden * 2, 1)
        self.head = nn.Sequential(nn.Dropout(0.4), nn.Linear(hidden * 2, n_classes))

    def forward(self, x):                      # (batch, features, time)
        h = self.cnn(x).transpose(1, 2)        # (batch, time, channels)
        h, _ = self.lstm(h)
        weights = torch.softmax(self.attention(h), dim=1)
        return self.head((weights * h).sum(dim=1))
