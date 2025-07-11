import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DEFAULT_EPOCHS = 2000


def prepare_gru_data(df, lookback=24, target_horizon="1h"):
    df = df.copy()

    if "close_price" not in df.columns:
        raise KeyError("Отсутствует необходимая колонка: close_price")

    target_col = "close_price_1h" if target_horizon == "1h" else "close_price_24h"
    if target_col not in df.columns:
        raise KeyError(f"Отсутствует необходимая колонка: {target_col}")

    features = df[["close_price"]].values
    target = df[target_col].values.reshape(-1, 1)

    feature_mean = np.mean(features)
    feature_std = np.std(features)
    if abs(feature_mean) > 1 or feature_std < 0.1 or feature_std > 2:
        print(
            f"Предупреждение: 'close_price' может быть не стандартизирован. "
            f"Среднее: {feature_mean:.4f}, Стд. отклонение: {feature_std:.4f}"
        )

    X, y = [], []
    for i in range(len(features) - lookback):
        X.append(features[i : i + lookback])
        y.append(target[i + lookback])

    return np.array(X), np.array(y)


class TimeSeriesDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32).to(device)
        self.y = torch.tensor(y, dtype=torch.float32).to(device)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class GRUModel(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, num_layers=1, dropout=0.3):
        super(GRUModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.rnn = nn.GRU(
            input_size, hidden_size, num_layers=num_layers, batch_first=True
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, hn = self.rnn(x)
        out = self.dropout(out[:, -1, :])
        out = self.fc(out)
        return out


def train_gru_model(
    X_train,
    X_val,
    y_train,
    y_val,
    batch_size=32,
    hidden_size=64,
    num_layers=1,
    dropout=0.3,
    learning_rate=0.001,
    epochs=2000,
    early_stopping=True,
    patience=5,
    min_delta=0.001,
):
    input_size = X_train.shape[2]
    model = GRUModel(
        input_size=input_size,
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=dropout,
    ).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    train_dataset = TimeSeriesDataset(X_train, y_train)
    val_dataset = TimeSeriesDataset(X_val, y_val)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    print(f"Обучение GRU с {epochs} эпохами...")
    if early_stopping:
        best_val_loss = float("inf")
        no_improvement = 0
        best_model_state = None

    for epoch in range(epochs):
        model.train()
        train_loss = 0
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            output = model(X_batch)
            loss = criterion(output, y_batch)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        train_loss_avg = train_loss / len(train_loader)

        model.eval()
        val_loss = 0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                output = model(X_batch)
                loss = criterion(output, y_batch)
                val_loss += loss.item()

        val_loss_avg = val_loss / len(val_loader)

        print(
            f"Эпоха {epoch + 1}/{epochs}, Потеря на тренировке: {train_loss_avg:.6f}, "
            f"Потеря на валидации: {val_loss_avg:.6f}"
        )

        if early_stopping:
            if val_loss_avg < best_val_loss - min_delta:
                best_val_loss = val_loss_avg
                best_model_state = model.state_dict()
                no_improvement = 0
            else:
                no_improvement += 1
                if no_improvement >= patience:
                    print(f"Ранняя остановка после {epoch + 1} эпох")
                    break

    if early_stopping and best_model_state is not None:
        model.load_state_dict(best_model_state)
    model.eval()
    return model, best_val_loss
