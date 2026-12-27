"""
Reusable deep neural network functions: preprocessing, model and training.

The network is a multilayer perceptron with embeddings for station and region,
batch normalisation, dropout and class-weighted cross-entropy loss.

TECH3300 Assessment 3 - Group 3 (A3-G03-EN-CL-TAB)
"""

import copy

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.data_utils import CLASS_ORDER

EMBED_COLS = ["site_name", "region"]
ONEHOT_COLS = ["season", "month", "day_of_week", "today_class"]


class TabularPreprocessor:
    """Turn a prepared DataFrame into tensors, learning only from training rows.

    - numeric columns: log1p (pollutants are very skewed), then standardised
    - EMBED_COLS: integer codes, with 0 reserved for values not seen in training
    - ONEHOT_COLS: 0/1 columns
    """

    def __init__(self, numeric_cols):
        self.numeric_cols = list(numeric_cols)

    def fit(self, df):
        values = np.log1p(df[self.numeric_cols].astype(float))
        self.mean, self.std = values.mean(), values.std().replace(0, 1).fillna(1)
        self.codes = {c: {v: i + 1 for i, v in enumerate(sorted(df[c].unique()))} for c in EMBED_COLS}
        self.levels = {c: sorted(df[c].unique()) for c in ONEHOT_COLS}
        return self

    def transform(self, df):
        """Return (dense float tensor, embedding code tensor)."""
        numeric = (np.log1p(df[self.numeric_cols].astype(float)) - self.mean) / self.std
        onehot = [(df[c] == level).to_numpy(float) for c in ONEHOT_COLS for level in self.levels[c]]
        dense = np.column_stack([numeric.to_numpy(), *onehot])
        codes = np.column_stack([df[c].map(self.codes[c]).fillna(0).to_numpy(int) for c in EMBED_COLS])
        return torch.tensor(dense, dtype=torch.float32), torch.tensor(codes, dtype=torch.long)


class AirQualityMLP(nn.Module):
    """Embeddings + dense inputs -> hidden layers (batch norm, ReLU, dropout) -> 3 class scores."""

    def __init__(self, n_dense, embedding_sizes, hidden=(64, 32), dropout=0.3, embedding_dim=4):
        super().__init__()
        self.embeddings = nn.ModuleList(nn.Embedding(n, embedding_dim) for n in embedding_sizes)
        layers, width = [], n_dense + embedding_dim * len(embedding_sizes)
        for size in hidden:
            layers += [nn.Linear(width, size), nn.BatchNorm1d(size), nn.ReLU(), nn.Dropout(dropout)]
            width = size
        self.layers = nn.Sequential(*layers, nn.Linear(width, len(CLASS_ORDER)))

    def forward(self, dense, codes):
        embedded = [emb(codes[:, i]) for i, emb in enumerate(self.embeddings)]
        return self.layers(torch.cat([dense, *embedded], dim=1))


def class_weights(target, power=1.0):
    """Inverse-frequency weights averaging 1 per class. `power` below 1 softens them."""
    counts = target.value_counts().reindex(CLASS_ORDER).to_numpy(float)
    weights = (counts.sum() / counts) ** power
    return torch.tensor(weights / weights.mean(), dtype=torch.float32)


def _labels(target):
    return torch.tensor(pd.Categorical(target, categories=CLASS_ORDER).codes.copy(), dtype=torch.long)


class FittedDNN:
    """A trained network with its preprocessor, used like a scikit-learn model."""

    classes_ = CLASS_ORDER

    def __init__(self, prep, net, best_epoch, history):
        self.prep, self.net, self.best_epoch, self.history = prep, net, best_epoch, history

    def predict_proba(self, df):
        self.net.eval()
        with torch.no_grad():
            return torch.softmax(self.net(*self.prep.transform(df)), dim=1).numpy()

    def predict(self, df):
        return np.array(CLASS_ORDER)[self.predict_proba(df).argmax(axis=1)]


def train_dnn(train, numeric_cols, val=None, hidden=(64, 32), dropout=0.3, lr=1e-3,
              weight_power=1.0, epochs=40, max_epochs=40, patience=8, batch_size=256, seed=42):
    """Train the network and return a FittedDNN.

    With `val`: train for up to `max_epochs`, stop once validation loss has not
    improved for `patience` epochs, and keep the best epoch's weights.
    Without `val`: train for exactly `epochs` epochs (e.g. the best epoch found
    earlier). The cosine learning-rate schedule spans `max_epochs` either way,
    so both cases follow the same schedule.
    """
    torch.set_num_threads(1)  # small network: extra threads slow it down
    torch.manual_seed(seed)
    prep = TabularPreprocessor(numeric_cols).fit(train)
    dense, codes = prep.transform(train)
    y = _labels(train["target"])
    net = AirQualityMLP(dense.shape[1], [len(prep.codes[c]) + 1 for c in EMBED_COLS], hidden, dropout)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights(train["target"], weight_power))
    optimiser = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-3)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=max_epochs)
    if val is not None:
        val_inputs, val_y = prep.transform(val), _labels(val["target"])

    best = {"loss": np.inf, "epoch": 0, "state": None}
    history = []
    for epoch in range(1, (max_epochs if val is not None else epochs) + 1):
        net.train()
        total, batches = 0.0, torch.randperm(len(y)).split(batch_size)
        batches = [b for b in batches if len(b) > 1]  # batch norm needs at least 2 rows
        for batch in batches:
            optimiser.zero_grad()
            loss = loss_fn(net(dense[batch], codes[batch]), y[batch])
            loss.backward()
            optimiser.step()
            total += loss.item()
        schedule.step()
        record = {"epoch": epoch, "train_loss": total / len(batches)}
        if val is not None:
            net.eval()
            with torch.no_grad():
                record["val_loss"] = loss_fn(net(*val_inputs), val_y).item()
            if record["val_loss"] < best["loss"]:
                best = {"loss": record["val_loss"], "epoch": epoch, "state": copy.deepcopy(net.state_dict())}
        history.append(record)
        if val is not None and epoch - best["epoch"] >= patience:
            break
    if val is not None:
        net.load_state_dict(best["state"])
    return FittedDNN(prep, net, best["epoch"] if val is not None else epochs, pd.DataFrame(history))
