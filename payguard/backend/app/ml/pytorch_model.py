from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader, TensorDataset


class FraudMLP(nn.Module):
    """Feed-forward tabular neural network with BatchNorm & Dropout for fraud scoring."""

    def __init__(self, input_dim: int, hidden_dims: tuple[int, ...] = (128, 64, 32), dropout: float = 0.25):
        super().__init__()
        layers = []
        prev = input_dim
        for h in hidden_dims:
            layers.extend(
                [
                    nn.Linear(prev, h),
                    nn.BatchNorm1d(h),
                    nn.SiLU(),
                    nn.Dropout(dropout),
                ]
            )
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def train_pytorch_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int = 28,
    batch_size: int = 256,
    lr: float = 1.5e-3,
    seed: int = 42,
) -> tuple[FraudMLP, list[dict]]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    device = torch.device("cpu")
    model = FraudMLP(input_dim=X_train.shape[1]).to(device)

    pos_count = max(float(y_train.sum()), 1.0)
    neg_count = max(float(len(y_train) - pos_count), 1.0)
    pos_weight = torch.tensor([min(neg_count / pos_count, 25.0)], dtype=torch.float32, device=device)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    train_ds = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    X_val_t = torch.tensor(X_val, dtype=torch.float32, device=device)
    best_pr_auc = -1.0
    best_state = None
    history: list[dict] = []

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            total_loss += float(loss.item()) * len(xb)
        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_probs = torch.sigmoid(model(X_val_t)).cpu().numpy()
        val_pr_auc = float(average_precision_score(y_val, val_probs))
        avg_loss = total_loss / len(train_ds)
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(avg_loss, 5),
                "val_pr_auc": round(val_pr_auc, 5),
            }
        )
        if val_pr_auc > best_pr_auc:
            best_pr_auc = val_pr_auc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, history


def predict_pytorch_proba(model: FraudMLP, X: np.ndarray) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(X, dtype=torch.float32))
        return torch.sigmoid(logits).cpu().numpy()
