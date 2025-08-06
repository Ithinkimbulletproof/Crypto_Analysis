import torch
import optuna
import logging
import warnings
import numpy as np
import pandas as pd
import torch.nn as nn
import lightning.pytorch as pl
from pandas.api import types as ptypes
from torch.utils.data import TensorDataset, DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
from pytorch_forecasting.data import TimeSeriesDataSet
from optuna.integration import PyTorchLightningPruningCallback
from pytorch_forecasting.models import TemporalFusionTransformer

warnings.filterwarnings(
    "ignore",
    message="Attribute 'loss' is an instance of `nn.Module` and is already saved during checkpointing.",
    category=UserWarning,
    module="lightning.pytorch.utilities.parsing"
)

logger = logging.getLogger(__name__)

class ImprovedGRUModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, dropout, use_attention=True):
        super(ImprovedGRUModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.use_attention = use_attention

        gru_dropout = dropout if num_layers > 1 else 0
        self.rnn = nn.GRU(input_size, hidden_size, num_layers, 
                         batch_first=True, dropout=gru_dropout, bidirectional=True)

        if self.use_attention:
            self.multihead_attn = nn.MultiheadAttention(
                hidden_size * 2, num_heads=4, dropout=dropout, batch_first=True
            )

        self.bn1 = nn.BatchNorm1d(hidden_size * 2)

        self.residual_fc = nn.Linear(input_size, hidden_size * 2)

        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout * 0.5)

        self.fc1 = nn.Linear(hidden_size * 2, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size // 2)
        self.fc3 = nn.Linear(hidden_size // 2, 3)

        self.relu = nn.ReLU()
        self.gelu = nn.GELU()

    def forward(self, x):
        batch_size, seq_len, _ = x.size()

        h0 = torch.zeros(self.num_layers * 2, batch_size, self.hidden_size).to(x.device)

        gru_out, _ = self.rnn(x, h0)

        if self.use_attention:
            attn_out, _ = self.multihead_attn(gru_out, gru_out, gru_out)
            combined = gru_out + attn_out
            out = combined[:, -1, :]
        else:
            out = gru_out[:, -1, :]

        residual = self.residual_fc(x[:, -1, :])
        out = out + residual

        out = self.bn1(out)

        out = self.dropout1(out)
        out = self.fc1(out)
        out = self.gelu(out)
        
        out = self.dropout2(out)
        out = self.fc2(out)
        out = self.relu(out)
        
        out = self.fc3(out)
        
        return out

class GRUModel(ImprovedGRUModel):
    def __init__(self, input_size, hidden_size, num_layers, dropout, use_attention=False):
        super().__init__(input_size, hidden_size, num_layers, dropout, use_attention=True)

def train_gru_model(X_train, X_val, y_train, y_val, batch_size, hidden_size, num_layers, dropout, learning_rate, epochs=100, class_weights=None, num_workers=0):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    X_train_tensor = torch.tensor(X_train, dtype=torch.float32).to(device)
    y_train_tensor = torch.tensor(y_train, dtype=torch.long).squeeze().to(device)
    X_val_tensor = torch.tensor(X_val, dtype=torch.float32).to(device)
    y_val_tensor = torch.tensor(y_val, dtype=torch.long).squeeze().to(device)

    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)

    model = GRUModel(
        input_size=X_train.shape[2],
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=dropout
    ).to(device)

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = ReduceLROnPlateau(optimizer, 'min', patience=10, factor=0.5, verbose=False)
    
    best_val_loss = float('inf')
    patience_counter = 0
    patience = 25

    for epoch in range(epochs):
        model.train()
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_outputs = model(X_val_tensor)
            val_loss = criterion(val_outputs, y_val_tensor)
        
        scheduler.step(val_loss)

        if (epoch + 1) % 10 == 0:
            current_lr = optimizer.param_groups[0]['lr']
            logger.info(f'GRU Epoch [{epoch+1}/{epochs}], Val Loss: {val_loss.item():.4f}, LR: {current_lr:.6f}')
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                logger.info(f"GRU Early stopping at epoch {epoch+1}")
                break
                
    return model, best_val_loss


class TFTWrapper:
    def __init__(self, horizon='1h', **kwargs):
        self.horizon = horizon
        self.model = None
        self.dataset_params = None
        kwargs.setdefault('logging_metrics', [])
        self.training_params = kwargs
        self.lr = kwargs.get('learning_rate', 0.001)

    def _prepare_dataframe(self, df):
        df = df.copy()

        original_cols = df.columns
        sanitized_cols = original_cols.str.replace(' ', '_', regex=False).str.replace('.', '_', regex=False)
        df.columns = sanitized_cols

        if df.columns.has_duplicates:
            duplicated_cols = df.columns[df.columns.duplicated()].unique().tolist()
            logger.warning(f"Обнаружены дублирующиеся колонки после санитайзинга: {duplicated_cols}. Оставляю первое вхождение.")
            df = df.loc[:, ~df.columns.duplicated(keep='first')]

        if not ptypes.is_datetime64_any_dtype(df['date']):
            df['date'] = pd.to_datetime(df['date'])

        df['time_idx'] = (df['date'] - df['date'].min()).dt.total_seconds() // 3600
        df['time_idx'] = df['time_idx'].astype(int)

        df['series'] = 0

        target_col = 'target'
        time_idx_col = 'time_idx'
        static_categoricals = []
        time_varying_known_categoricals = []
        time_varying_known_reals = [col for col in ['hour', 'day_of_week', 'day_of_month', 'week_of_year', 'month'] if col in df.columns]
        time_varying_unknown_reals = [col for col in df.columns if col not in [target_col, time_idx_col, 'date', 'series'] + static_categoricals + time_varying_known_categoricals + time_varying_known_reals]

        for col in time_varying_known_reals + time_varying_unknown_reals:
             if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)

        df[target_col] = df[target_col].astype(str).astype('category')

        return df

    def _create_dataset(self, df: pd.DataFrame) -> TimeSeriesDataSet:
        target_col = 'target'
        time_idx_col = 'time_idx'
        group_ids_cols = ['series']
        static_categoricals = []
        time_varying_known_categoricals = []
        time_varying_known_reals = [col for col in ['hour', 'day_of_week', 'day_of_month', 'week_of_year', 'month'] if col in df.columns]
        time_varying_unknown_reals = [col for col in df.columns if col not in [target_col, time_idx_col, 'date', 'series'] + static_categoricals + time_varying_known_categoricals + time_varying_known_reals]

        max_prediction_length = 24 if self.horizon == '24h' else 1
        max_encoder_length = 72

        dataset_kwargs = dict(
            time_idx=time_idx_col,
            target=target_col,
            group_ids=group_ids_cols,
            max_encoder_length=max_encoder_length,
            max_prediction_length=max_prediction_length,
            static_categoricals=static_categoricals,
            time_varying_known_categoricals=time_varying_known_categoricals,
            time_varying_known_reals=time_varying_known_reals,
            time_varying_unknown_reals=time_varying_unknown_reals,
            allow_missing_timesteps=True,
            add_target_scales=False,
            add_relative_time_idx=True,
        )

        if 'sample_weight' in df.columns:
            dataset_kwargs['weight'] = 'sample_weight'

        return TimeSeriesDataSet(
            df,
            **dataset_kwargs
        )

    def train(self, df: pd.DataFrame, trial: optuna.Trial = None):
        prepared_df = self._prepare_dataframe(df)
        
        max_prediction_length = 24 if self.horizon == '24h' else 1
        training_cutoff = prepared_df['time_idx'].max() - max_prediction_length
        
        train_df = prepared_df[lambda x: x.time_idx <= training_cutoff]

        if train_df.empty:
            logger.warning("Not enough data to create a training set for TFT, skipping training.")
            return

        train_dataset = self._create_dataset(train_df)
        self.dataset_params = train_dataset.get_parameters()
        val_dataset = TimeSeriesDataSet.from_dataset(train_dataset, prepared_df, stop_randomization=True)

        train_dataloader = train_dataset.to_dataloader(train=True, batch_size=64, num_workers=0)
        val_dataloader = val_dataset.to_dataloader(train=False, batch_size=256, num_workers=0)

        training_params = self.training_params.copy()
        training_params.pop('learning_rate', None)

        self.model = TemporalFusionTransformer.from_dataset(
            train_dataset,
            learning_rate=self.lr,
            **training_params
        )
        
        callbacks = []
        if trial:
            pruning_callback = PyTorchLightningPruningCallback(trial, monitor="val_loss")
            callbacks.append(pruning_callback)

        trainer = pl.Trainer(
            max_epochs=3,
            accelerator="auto",
            devices="auto",
            gradient_clip_val=0.1,
            callbacks=callbacks,
            logger=True,
            enable_model_summary=False,
            enable_progress_bar=True,
            num_sanity_val_steps=0 if len(val_dataset) == 0 else -1
        )
        trainer.fit(self.model, train_dataloaders=train_dataloader, val_dataloaders=val_dataloader)

        val_loss = trainer.callback_metrics.get("val_loss")
        return val_loss.item() if val_loss is not None else float("inf")

    def predict(self, df: pd.DataFrame):
        if self.model is None or self.dataset_params is None:
            raise ValueError("Модель не обучена или отсутствуют параметры датасета. Вызовите .train() сначала.")
        
        prepared_df = self._prepare_dataframe(df)
        
        predict_dataset = TimeSeriesDataSet.from_parameters(self.dataset_params, prepared_df, stop_randomization=True)
        predict_dataloader = predict_dataset.to_dataloader(train=False, batch_size=256, num_workers=0)

        raw_predictions = self.model.predict(predict_dataloader, mode="raw")
        predictions = raw_predictions["prediction"]
        return predictions.cpu().numpy()
