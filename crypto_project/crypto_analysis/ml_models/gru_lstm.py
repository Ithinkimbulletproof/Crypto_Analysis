import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset, DataLoader

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DEFAULT_EPOCHS = 50


def prepare_lstm_data(df, lookback=24, target_horizon="1h"):
    df = df.copy()

    required_columns = ["close_price", "close_price_1h", "close_price_24h"]
    for col in required_columns:
        if col not in df.columns:
            raise KeyError(f"Отсутствует необходимая колонка: {col}")

    target_col = "close_price_1h" if target_horizon == "1h" else "close_price_24h"

    features = df.drop(columns=["close_price_1h", "close_price_24h"]).values
    target = df[target_col].values.reshape(-1, 1)

    scaler = StandardScaler()
    features = scaler.fit_transform(features)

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


class LSTMGRUModel(nn.Module):
    def __init__(
        self, input_size=1, hidden_size=64, num_layers=1, model_type="lstm", dropout=0.3
    ):
        super(LSTMGRUModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.model_type = model_type.lower()

        if self.model_type == "lstm":
            self.rnn = nn.LSTM(
                input_size, hidden_size, num_layers=num_layers, batch_first=True
            )
        elif self.model_type == "gru":
            self.rnn = nn.GRU(
                input_size, hidden_size, num_layers=num_layers, batch_first=True
            )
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
    X_train,
    X_val,
    y_train,
    y_val,
    model_type="lstm",
    batch_size=32,
    hidden_size=64,
    num_layers=1,
    dropout=0.3,
    learning_rate=0.001,
    epochs=50,
    early_stopping=True,
    patience=5,
    min_delta=0.001,
):
    input_size = X_train.shape[2]
    model = LSTMGRUModel(
        input_size=input_size,
        hidden_size=hidden_size,
        num_layers=num_layers,
        model_type=model_type,
        dropout=dropout,
    ).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    train_dataset = TimeSeriesDataset(X_train, y_train)
    val_dataset = TimeSeriesDataset(X_val, y_val)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    print(f"Training {model_type.upper()} with {epochs} epochs...")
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

        model.eval()
        val_loss = 0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                output = model(X_batch)
                loss = criterion(output, y_batch)
                val_loss += loss.item()

        val_loss_avg = val_loss / len(val_loader)

        if early_stopping:
            if val_loss_avg < best_val_loss - min_delta:
                best_val_loss = val_loss_avg
                best_model_state = model.state_dict()
                no_improvement = 0
            else:
                no_improvement += 1
                if no_improvement >= patience:
                    print(f"Ранняя остановка после {epoch+1} эпох")
                    break

    if early_stopping and best_model_state is not None:
        model.load_state_dict(best_model_state)
    model.eval()
    return model, best_val_loss
