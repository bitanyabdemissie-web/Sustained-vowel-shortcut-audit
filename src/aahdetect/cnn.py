"""PyTorch port of the original Keras log-mel CNN (Conv32-Pool-Conv64-Pool-Dense128-Dropout-Sigmoid)."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn


class MelCNN(nn.Module):
    def __init__(self, n_mels: int = 64, frames: int = 128):
        super().__init__()
        h = ((n_mels - 2) // 2 - 2) // 2       # height after two conv(3x3) + pool(2) blocks
        w = ((frames - 2) // 2 - 2) // 2
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(64 * h * w, 128),
            nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, 1))

    def forward(self, x):
        return self.net(x).squeeze(1)


def train_predict(X_tr, y_tr, X_te, epochs: int = 15, batch: int = 32, seed: int = 42,
                  return_model: bool = False):
    """Train on (X_tr, y_tr) and return 0/1 predictions for X_te.

    Inputs are (n, 64, 128) log-mel images; they are standardised with the
    training-set mean and std only. With ``return_model=True`` it returns
    (predictions, model, (mean, std)) so the model can be saved.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    mu, sd = X_tr.mean(), X_tr.std() + 1e-6
    tr = torch.tensor((X_tr - mu) / sd).unsqueeze(1)
    te = torch.tensor((X_te - mu) / sd).unsqueeze(1)
    yt = torch.tensor(y_tr, dtype=torch.float32)
    model = MelCNN(X_tr.shape[1], X_tr.shape[2])
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    pos_weight = torch.tensor((y_tr == 0).sum() / max((y_tr == 1).sum(), 1), dtype=torch.float32)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        model.train()
        for idx in torch.randperm(len(tr), generator=g).split(batch):
            opt.zero_grad()
            loss_fn(model(tr[idx]), yt[idx]).backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        pred = (torch.cat([model(b) for b in te.split(256)]) > 0).int().numpy()
    return (pred, model, (float(mu), float(sd))) if return_model else pred
