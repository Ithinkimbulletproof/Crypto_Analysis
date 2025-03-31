import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DEFAULT_EPOCHS = 100


def prepare_lstm_data(df, lookback=24, target_horizon="1h"):
    df = df.copy()
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df.sort_values("date", inplace=True)

    if "close_price" not in df.columns:
        raise KeyError(
            f"Колонка 'close_price' отсутствует. Доступные колонки: {df.columns.tolist()}"
        )

    prices = df["close_price"].ffill().bfill().values.reshape(-1, 1)

    scaler = StandardScaler()
    prices_scaled = scaler.fit_transform(prices)

    X, y = [], []
    if target_horizon == "1h":
        shift = 1
    elif target_horizon == "24h":
        shift = 24
    else:
        raise ValueError("target_horizon должен быть '1h' или '24h'")

    for i in range(len(prices_scaled) - lookback - shift + 1):
        X.append(prices_scaled[i : i + lookback])
        y.append(prices_scaled[i + lookback + shift - 1])

    X = np.array(X)
    y = np.array(y)

    return X, y, scaler


class TimeSeriesDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32).to(device)
        self.y = torch.tensor(y, dtype=torch.float32).to(device)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class LSTMGRUModel(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, model_type="lstm", dropout=0.3):
        super(LSTMGRUModel, self).__init__()
        self.hidden_size = hidden_size
        self.model_type = model_type.lower()

        if self.model_type == "lstm":
            self.rnn = nn.LSTM(input_size, hidden_size, num_layers=1, batch_first=True)
        elif self.model_type == "gru":
            self.rnn = nn.GRU(input_size, hidden_size, num_layers=1, batch_first=True)
        else:
            raise ValueError("model_type должен быть 'lstm' или 'gru'")

        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        if self.model_type == "lstm":
            out, (hn, cn) = self.rnn(x)
        else:  # GRU
            out, hn = self.rnn(x)

        out = self.dropout(out[:, -1, :])
        out = self.fc(out)
        return out


def train_lstm_gru_model(
    df,
    model_type="lstm",
    lookback=24,
    target_horizon="1h",
    epochs=DEFAULT_EPOCHS,
    batch_size=32,
):
    X, y, scaler = prepare_lstm_data(
        df, lookback=lookback, target_horizon=target_horizon
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )

    train_dataset = TimeSeriesDataset(X_train, y_train)
    val_dataset = TimeSeriesDataset(X_val, y_val)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    model = LSTMGRUModel(model_type=model_type).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    print(f"Обучение {model_type.upper()} для {target_horizon} с {epochs} эпохами...")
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

        model.eval()
        val_loss = 0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                output = model(X_batch)
                loss = criterion(output, y_batch)
                val_loss += loss.item()

        if (epoch + 1) % 10 == 0:
            print(
                f"Эпоха {epoch + 1}/{epochs}, "
                f"Train Loss: {train_loss / len(train_loader):.4f}, "
                f"Val Loss: {val_loss / len(val_loader):.4f}"
            )

    return model, scaler
