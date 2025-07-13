import random
import numpy as np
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


class NBEATSBlock(nn.Module):
    def __init__(self, input_size, hidden_size, theta_size):
        super(NBEATSBlock, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, hidden_size)
        self.fc4 = nn.Linear(hidden_size, theta_size)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.relu(self.fc3(x))
        theta = self.fc4(x)
        return theta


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
    target_col = "close_price_1h" if target_horizon == "1h" else "close_price_24h"
    if target_col not in df.columns:
        raise KeyError(f"Отсутствует необходимая колонка: {target_col}")
    feature_cols = [
        col
        for col in df.select_dtypes(include=[np.number]).columns
        if col not in [target_col, "close_price_1h", "close_price_24h"]
    ]
    features = df[feature_cols].values
    target = df[target_col].values.reshape(-1, 1)
    X, y = [], []
    for i in range(len(features) - lookback):
        X.append(features[i : i + lookback].flatten())
        y.append(target[i + lookback])
    X = np.array(X)
    y = np.array(y)
    return X, y, feature_cols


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
    theta_size=1,
    num_blocks=4,
    learning_rate=0.001,
    epochs=2000,
    early_stopping=True,
    patience=5,
    min_delta=0.001,
):
    input_size = X_train.shape[1]
    model = NBEATSModel(input_size, hidden_size, theta_size, num_blocks).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    train_dataset = TimeSeriesDataset(X_train, y_train)
    val_dataset = TimeSeriesDataset(X_val, y_val)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    print(f"Training N-BEATS with {epochs} epochs...")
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
            f"Epoch {epoch+1}/{epochs}, Train Loss: {train_loss_avg:.6f}, Val Loss: {val_loss_avg:.6f}"
        )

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
    return model
