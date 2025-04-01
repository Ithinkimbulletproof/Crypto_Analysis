import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset, DataLoader

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class NBEATSBlock(nn.Module):
    def __init__(self, input_size, hidden_size, theta_size):
        super(NBEATSBlock, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, theta_size),
        )

    def forward(self, x):
        return self.fc(x)


class NBEATSModel(nn.Module):
    def __init__(self, input_size, hidden_size, theta_size, num_blocks):
        super(NBEATSModel, self).__init__()
        self.blocks = nn.ModuleList(
            [
                NBEATSBlock(input_size, hidden_size, theta_size)
                for _ in range(num_blocks)
            ]
        )
        self.theta_size = theta_size

    def forward(self, x):
        forecast = 0
        for block in self.blocks:
            theta = block(x)
            forecast += theta[:, : self.theta_size]
        return forecast


def prepare_nbeats_data(df, lookback=24, target_horizon="1h"):
    df = df.copy()
    required_columns = ["close_price", "close_price_1h", "close_price_24h"]
    for col in required_columns:
        if col not in df.columns:
            raise KeyError(f"Missing required column: {col}")

    target_col = "close_price_1h" if target_horizon == "1h" else "close_price_24h"
    features = df.drop(columns=["close_price_1h", "close_price_24h"]).values
    target = df[target_col].values.reshape(-1, 1)

    scaler = StandardScaler()
    features = scaler.fit_transform(features)

    X, y = [], []
    for i in range(len(features) - lookback):
        X.append(features[i : i + lookback].flatten())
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


def train_nbeats_model(
    X_train,
    X_val,
    y_train,
    y_val,
    batch_size=32,
    hidden_size=128,
    num_blocks=4,
    learning_rate=0.001,
    epochs=50,
):
    input_size = X_train.shape[1]
    theta_size = 1
    model = NBEATSModel(input_size, hidden_size, theta_size, num_blocks).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    train_dataset = TimeSeriesDataset(X_train, y_train)
    val_dataset = TimeSeriesDataset(X_val, y_val)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    print(f"Training N-BEATS with {epochs} epochs...")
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

    model.eval()
    return model
