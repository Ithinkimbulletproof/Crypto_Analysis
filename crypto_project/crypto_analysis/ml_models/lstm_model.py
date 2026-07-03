"""Sequential base model: BiLSTM + Self-Attention (Фаза 3.4, Block A.2).

Структурно иная модель относительно gradient boosting: boosting обрабатывает каждый
бар независимо, LSTM видит последовательность. Bidirectional + multi-head attention
фокусируется на ключевых барах. Добавляет error-decorrelation в ансамбль.

Архитектура и дефолты соответствуют плану (3-layer BiLSTM, hidden 256, attention 4
heads, seq 48, dropout 0.3). Полный hyperparameter tuning (OneCycleLR, mixed precision,
early stopping, VRAM-лимиты) — в bulk-tune (Фаза 3.6); здесь — рабочая архитектура +
sklearn-подобный wrapper (fit/predict/predict_proba), готовый к тюнингу.
"""
from __future__ import annotations

import logging

import numpy as np
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class CryptoLSTM(nn.Module):
    def __init__(
        self,
        n_features: int,
        hidden_size: int = 256,
        num_layers: int = 3,
        n_classes: int = 3,
        dropout: float = 0.3,
        bidirectional: bool = True,
        attention_heads: int = 4,
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )
        embed_dim = hidden_size * (2 if bidirectional else 1)
        # MultiheadAttention требует embed_dim % heads == 0
        heads = attention_heads if embed_dim % attention_heads == 0 else 1
        self.attention = nn.MultiheadAttention(
            embed_dim=embed_dim, num_heads=heads, batch_first=True, dropout=dropout,
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim // 2, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lstm_out, _ = self.lstm(x)              # (B, S, embed_dim)
        attn_out, _ = self.attention(lstm_out, lstm_out, lstm_out)
        h = self.norm(attn_out + lstm_out)      # residual + norm
        pooled = h.mean(dim=1)                  # mean-pool по времени
        return self.head(pooled)                # (B, n_classes) logits


class LSTMClassifier:
    """sklearn-подобный wrapper над CryptoLSTM.

    fit(X, y): X — (n, seq_len, n_features) float; y — (n,) метки классов.
    predict_proba(X) → (n, n_classes); predict(X) → (n,).
    """

    def __init__(
        self,
        n_classes: int = 3,
        hidden_size: int = 256,
        num_layers: int = 3,
        dropout: float = 0.3,
        bidirectional: bool = True,
        attention_heads: int = 4,
        lr: float = 1e-3,
        batch_size: int = 512,
        max_epochs: int = 100,
        patience: int = 10,
        device: str | None = None,
        seed: int = 42,
    ):
        self.n_classes = n_classes
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout = dropout
        self.bidirectional = bidirectional
        self.attention_heads = attention_heads
        self.lr = lr
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.seed = seed
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model: CryptoLSTM | None = None
        self.classes_: np.ndarray | None = None

    @staticmethod
    def make_sequences(features_2d: np.ndarray, seq_len: int) -> np.ndarray:
        """(n, f) → (n-seq_len+1, seq_len, f) скользящими окнами (без look-ahead)."""
        arr = np.asarray(features_2d, dtype=np.float32)
        n = arr.shape[0]
        if n < seq_len:
            return np.empty((0, seq_len, arr.shape[1]), dtype=np.float32)
        return np.stack([arr[i:i + seq_len] for i in range(n - seq_len + 1)], axis=0)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LSTMClassifier":
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y)
        if X.ndim != 3:
            raise ValueError("X должен быть 3D (n, seq_len, n_features)")

        self.classes_ = np.unique(y)
        class_to_idx = {c: i for i, c in enumerate(self.classes_)}
        y_idx = np.array([class_to_idx[v] for v in y], dtype=np.int64)

        n_features = X.shape[2]
        self.model = CryptoLSTM(
            n_features=n_features,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            n_classes=len(self.classes_),
            dropout=self.dropout,
            bidirectional=self.bidirectional,
            attention_heads=self.attention_heads,
        ).to(self.device)

        X_t = torch.tensor(X, device=self.device)
        y_t = torch.tensor(y_idx, device=self.device)
        dataset = torch.utils.data.TensorDataset(X_t, y_t)
        loader = torch.utils.data.DataLoader(
            dataset, batch_size=min(self.batch_size, len(dataset)), shuffle=True,
        )

        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        criterion = nn.CrossEntropyLoss()
        # bf16 autocast на GPU (Tensor Cores, ~1.5-2× без потери качества; bf16 —
        # диапазон как fp32, GradScaler не нужен). На CPU enabled=False → no-op.
        use_amp = self.device == "cuda"

        best_loss = float("inf")
        no_improve = 0
        self.model.train()
        for epoch in range(self.max_epochs):
            # Копим loss на GPU (тензор) и синкаем ОДИН раз за эпоху, а не
            # float(loss.item()) каждый батч (тот форсил GPU→CPU stall на батч).
            epoch_loss = 0.0
            for xb, yb in loader:
                optimizer.zero_grad()
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                                    enabled=use_amp):
                    logits = self.model(xb)
                    loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.detach() * xb.size(0)
            epoch_loss = float(epoch_loss) / len(dataset)
            if epoch_loss < best_loss - 1e-4:
                best_loss = epoch_loss
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= self.patience:
                    logger.info("LSTM early stop на эпохе %d (loss=%.4f)", epoch, epoch_loss)
                    break
        return self

    @torch.no_grad()
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise ValueError("Модель не обучена. Вызовите fit().")
        X = np.asarray(X, dtype=np.float32)
        self.model.eval()
        X_t = torch.tensor(X, device=self.device)
        logits = self.model(X_t)
        return torch.softmax(logits, dim=1).cpu().numpy()

    def predict(self, X: np.ndarray) -> np.ndarray:
        proba = self.predict_proba(X)
        idx = np.argmax(proba, axis=1)
        return self.classes_[idx]
