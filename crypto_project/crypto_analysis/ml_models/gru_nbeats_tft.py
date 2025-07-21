import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet
from pytorch_lightning import Trainer
from pytorch_forecasting.data import GroupNormalizer
from pytorch_lightning import seed_everything

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class Attention(nn.Module):
    def __init__(self, hidden_size):
        super(Attention, self).__init__()
        self.hidden_size = hidden_size
        self.attn = nn.Linear(hidden_size, hidden_size)
        self.v = nn.Parameter(torch.rand(hidden_size))

    def forward(self, encoder_outputs, return_weights=False):
        energy = torch.tanh(self.attn(encoder_outputs))
        energy = energy @ self.v
        attn_weights = torch.softmax(energy, dim=1).unsqueeze(2)
        context = torch.sum(encoder_outputs * attn_weights, dim=1)
        if return_weights:
            return context, attn_weights.squeeze(-1)
        return context

class GRUModel(nn.Module):
    def __init__(
        self,
        input_size=1,
        hidden_size=64,
        num_layers=1,
        dropout=0.3,
        use_attention=True,
        num_classes=3,
    ):
        super(GRUModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.use_attention = use_attention
        self.rnn = nn.GRU(
            input_size, hidden_size, num_layers=num_layers, batch_first=True
        )
        self.dropout = nn.Dropout(dropout)
        if use_attention:
            self.attention = Attention(hidden_size)
            self.fc = nn.Linear(hidden_size, num_classes)
        else:
            self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        out, hn = self.rnn(x)
        if self.use_attention:
            context = self.attention(out)
            out = self.dropout(context)
            out = self.fc(out)
        else:
            out = self.dropout(out[:, -1, :])
            out = self.fc(out)
        return out

    def get_attention_weights(self, x):
        self.eval()
        with torch.no_grad():
            out, hn = self.rnn(x)
            _, attn_weights = self.attention(out, return_weights=True)
        return attn_weights

class GRUTimeSeriesDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32).to(device)
        self.y = torch.tensor(y, dtype=torch.float32).to(device)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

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
    use_attention=True,
    num_classes=3,
):
    input_size = X_train.shape[2]
    model = GRUModel(
        input_size=input_size,
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=dropout,
        use_attention=use_attention,
        num_classes=num_classes,
    ).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    train_dataset = GRUTimeSeriesDataset(X_train, y_train)
    val_dataset = GRUTimeSeriesDataset(X_val, y_val)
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
            if y_batch.dtype != torch.long:
                y_batch = y_batch.long()
            loss = criterion(output, y_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item()

        train_loss_avg = train_loss / len(train_loader)

        model.eval()
        val_loss = 0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                output = model(X_batch)
                if y_batch.dtype != torch.long:
                    y_batch = y_batch.long()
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

class NBEATSBlock(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super(NBEATSBlock, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, hidden_size)
        self.fc4 = nn.Linear(hidden_size, num_classes)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.relu(self.fc3(x))
        logits = self.fc4(x)
        return logits

class NBEATSModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes, num_blocks):
        super(NBEATSModel, self).__init__()
        self.blocks = nn.ModuleList(
            [
                NBEATSBlock(input_size, hidden_size, num_classes)
                for _ in range(num_blocks)
            ]
        )
        self.num_classes = num_classes

    def forward(self, x):
        logits = 0
        for block in self.blocks:
            logits = logits + block(x)
        return logits

class NBEATSTimeSeriesDataset(Dataset):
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
    num_classes=3,
    num_blocks=4,
    learning_rate=0.001,
    epochs=2000,
    early_stopping=True,
    patience=5,
    min_delta=0.001,
):
    input_size = X_train.shape[1]
    model = NBEATSModel(input_size, hidden_size, num_classes, num_blocks).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    train_dataset = NBEATSTimeSeriesDataset(X_train, y_train)
    val_dataset = NBEATSTimeSeriesDataset(X_val, y_val)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    print(f"Training N-BEATS (classification) with {epochs} epochs...")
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
            if y_batch.dtype != torch.long:
                y_batch = y_batch.long()
            loss = criterion(output, y_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item()
        train_loss_avg = train_loss / len(train_loader)
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                output = model(X_batch)
                if y_batch.dtype != torch.long:
                    y_batch = y_batch.long()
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

class TFTWrapper:
    def __init__(
        self,
        max_encoder_length=30,
        max_prediction_length=1,
        hidden_size=16,
        epochs=30,
        gpus=0,
        seed=42,
    ):
        self.max_encoder_length = max_encoder_length
        self.max_prediction_length = max_prediction_length
        self.hidden_size = hidden_size
        self.epochs = epochs
        self.gpus = gpus
        self.model = None
        self.dataset = None
        self.target = None
        self.seed = seed

    def fit(
        self,
        df: pd.DataFrame,
        target_col: str,
        time_idx_col: str = "time_idx",
        group_col: str = "series",
    ):
        seed_everything(self.seed)
        self.target = target_col
        training = TimeSeriesDataSet(
            df,
            time_idx=time_idx_col,
            target=target_col,
            group_ids=[group_col],
            max_encoder_length=self.max_encoder_length,
            max_prediction_length=self.max_prediction_length,
            static_categoricals=[],
            static_reals=[],
            time_varying_known_categoricals=[],
            time_varying_known_reals=[],
            time_varying_unknown_categoricals=[],
            time_varying_unknown_reals=[
                c for c in df.columns if c not in [time_idx_col, group_col]
            ],
            target_normalizer=GroupNormalizer(groups=[group_col]),
        )
        self.dataset = training
        self.model = TemporalFusionTransformer.from_dataset(
            training,
            learning_rate=0.03,
            hidden_size=self.hidden_size,
            attention_head_size=1,
            dropout=0.1,
            hidden_continuous_size=8,
            output_size=3,
            loss=torch.nn.CrossEntropyLoss(),
            log_interval=10,
            reduce_on_plateau_patience=4,
        )
        trainer = Trainer(
            max_epochs=self.epochs,
            gpus=self.gpus,
            gradient_clip_val=0.1,
            logger=False,
            enable_checkpointing=False,
        )
        trainer.fit(
            self.model,
            train_dataloaders=training.to_dataloader(
                train=True, batch_size=64, num_workers=0
            ),
        )

    def predict(self, df: pd.DataFrame):
        if self.model is None:
            raise RuntimeError("Модель не обучена. Вызовите .fit() сначала.")
        predictions = self.model.predict(df)
        return predictions.numpy().flatten()
