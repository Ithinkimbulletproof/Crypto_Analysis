import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
import torch.nn as nn
import torch.optim as optim
import pytorch_forecasting
from pytorch_forecasting import TimeSeriesDataSet, TemporalFusionTransformer
from pytorch_forecasting.metrics import CrossEntropy
import lightning.pytorch as pl
import warnings
import logging
import copy

warnings.filterwarnings("ignore", category=UserWarning)
logger = logging.getLogger(__name__)

class GRUModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, dropout, use_attention=False):
        super(GRUModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.use_attention = use_attention
        
        self.rnn = nn.GRU(input_size, hidden_size, num_layers, batch_first=True, dropout=dropout)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, 3)
        
        if self.use_attention:
            self.attention = nn.Linear(hidden_size, 1)

    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        out, hn = self.rnn(x, h0)
        
        if self.use_attention:
            attn_weights = torch.softmax(self.attention(out), dim=1)
            out = torch.sum(attn_weights * out, dim=1)
        else:
            out = out[:, -1, :]
            
        out = self.dropout(out)
        out = self.fc(out)
        return out

def train_gru_model(X_train, X_val, y_train, y_val, batch_size, hidden_size, num_layers, dropout, learning_rate, epochs, class_weights=None):
    print(f"Обучение GRU с {epochs} эпохами...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    input_size = X_train.shape[2]
    model = GRUModel(input_size, hidden_size, num_layers, dropout).to(device)
    
    train_dataset = TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.long))
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_dataset = TensorDataset(torch.tensor(X_val, dtype=torch.float32), torch.tensor(y_val, dtype=torch.long))
    val_loader = DataLoader(val_dataset, batch_size=batch_size)

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    best_val_loss = float('inf')
    best_model_state = None
    patience_counter = 0
    patience = 15

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            output = model(X_batch)
            loss = criterion(output, y_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_train_loss = total_loss / len(train_loader)
        
        model.eval()
        total_val_loss = 0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                output = model(X_batch)
                val_loss = criterion(output, y_batch)
                total_val_loss += val_loss.item()
        
        avg_val_loss = total_val_loss / len(val_loader)
        
        if (epoch + 1) % 1 == 0:
             print(f'Эпоха {epoch+1}/{epochs}, Потеря на тренировке: {avg_train_loss:.6f}, Потеря на валидации: {avg_val_loss:.6f}')
        
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_model_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f'Ранняя остановка после {epoch+1} эпох')
                break
    
    if best_model_state:
        model.load_state_dict(best_model_state)
                
    return model, best_val_loss


class NBEATSModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_blocks, learning_rate):
        super(NBEATSModel, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_blocks = num_blocks
        self.blocks = nn.ModuleList()
        self.blocks.append(NBEATSBlock(input_size, hidden_size))
        for _ in range(num_blocks - 1):
            self.blocks.append(NBEATSBlock(hidden_size, hidden_size))
        self.fc = nn.Linear(hidden_size, 3)

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return self.fc(x)

class NBEATSBlock(nn.Module):
    def __init__(self, input_size, hidden_size):
        super(NBEATSBlock, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        return self.relu(self.fc2(x))

def train_nbeats_model(X_train, X_val, y_train, y_val, batch_size, hidden_size, num_blocks, learning_rate, epochs, class_weights=None):
    print(f"Training N-BEATS (classification) with {epochs} epochs...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    input_size = X_train.shape[1]
    model = NBEATSModel(input_size, hidden_size, num_blocks, learning_rate).to(device)

    train_dataset = TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.long))
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_dataset = TensorDataset(torch.tensor(X_val, dtype=torch.float32), torch.tensor(y_val, dtype=torch.long))
    val_loader = DataLoader(val_dataset, batch_size=batch_size)

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    best_val_loss = float('inf')
    best_model_state = None
    patience_counter = 0
    patience = 15

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            output = model(X_batch)
            loss = criterion(output, y_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        avg_train_loss = total_loss / len(train_loader)

        model.eval()
        total_val_loss = 0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                output = model(X_batch)
                val_loss = criterion(output, y_batch)
                total_val_loss += val_loss.item()

        avg_val_loss = total_val_loss / len(val_loader)

        if (epoch + 1) % 1 == 0:
            print(f'Epoch {epoch+1}/{epochs}, Train Loss: {avg_train_loss:.6f}, Val Loss: {avg_val_loss:.6f}')
        
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_model_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f'Ранняя остановка после {epoch+1} эпох')
                break
    
    if best_model_state:
        model.load_state_dict(best_model_state)
                
    return model


class TFTWrapper:
    def __init__(self, horizon='1h', max_epochs=10, batch_size=64, lr=1e-3, class_weights=None, **kwargs):
        self.horizon = 1 if horizon == '1h' else 24
        self.max_epochs = max_epochs
        self.batch_size = batch_size
        self.lr = lr
        self.model = None
        self.training_dataset = None
        self.class_weights = class_weights

    def _prepare_data(self, df):
        logger.info("Sanitizing dataframe for TFT...")

        sanitized_cols = {col: col.replace('.', '_').replace('%', 'pct').replace(' ', '_') for col in df.columns}
        df = df.rename(columns=sanitized_cols)

        cols_to_drop = []
        renamed_cols = {}
        for col in df.columns:
            if col.endswith('_1'):
                original_col_name = col[:-2]
                if original_col_name in df.columns:
                    cols_to_drop.append(original_col_name)
                    renamed_cols[col] = original_col_name
        
        if cols_to_drop:
            logger.warning(f"Обнаружены дублирующиеся колонки. Удаляю оригинальные и переименовываю исправленные: {cols_to_drop}")
            df = df.drop(columns=cols_to_drop)
            df = df.rename(columns=renamed_cols)

        df['time_idx'] = (df['date'].astype(np.int64) // 10**9 // 3600).astype(int)
        df['time_idx'] -= df['time_idx'].min()
        
        if 'series' not in df.columns:
            df['series'] = 0
            
        if 'target' not in df.columns:
             raise ValueError("Отсутствует колонка 'target'")

        categorical_cols = ['hour', 'day_of_week', 'series']
        for col in categorical_cols:
            if col in df.columns:
                df[col] = df[col].astype(str)
            else:
                df[col] = '0'

        df['target'] = df['target'].astype(int)

        static_reals = []
        time_varying_known_reals = ['hour', 'day_of_week', 'time_idx']
        
        all_cols = set(df.columns)
        excluded_cols = set(['date', 'target', 'series', 'time_idx'] + categorical_cols)
        time_varying_unknown_reals = [col for col in all_cols if col not in excluded_cols and df[col].dtype in [np.number, 'float64', 'int64']]
        
        for col in time_varying_unknown_reals:
            df[col] = df[col].fillna(0)

        dataset = TimeSeriesDataSet(
            df,
            time_idx="time_idx",
            target="target",
            group_ids=["series"],
            max_encoder_length=24*7,
            max_prediction_length=self.horizon,
            static_categoricals=[],
            static_reals=static_reals,
            time_varying_known_categoricals=categorical_cols,
            time_varying_known_reals=time_varying_known_reals,
            time_varying_unknown_categoricals=[],
            time_varying_unknown_reals=time_varying_unknown_reals,
            target_normalizer=None,
            categorical_encoders={col: pytorch_forecasting.data.encoders.NaNLabelEncoder(add_nan=True) for col in categorical_cols},
            add_relative_time_idx=True,
            add_target_scales=False,
            add_encoder_length=True,
            allow_missing_timesteps=True
        )
        return dataset

    def train(self, df):
        self.training_dataset = self._prepare_data(df)
        
        train_dataloader = self.training_dataset.to_dataloader(
            train=True, batch_size=self.batch_size, num_workers=0
        )

        self.model = TemporalFusionTransformer.from_dataset(
            self.training_dataset,
            learning_rate=self.lr,
            hidden_size=32,
            attention_head_size=1,
            dropout=0.1,
            hidden_continuous_size=16,
            output_size=3,
            loss=CrossEntropy(weight=self.class_weights),
            log_interval=10,
            reduce_on_plateau_patience=4,
        )

        trainer = pl.Trainer(
            max_epochs=self.max_epochs,
            accelerator="gpu" if torch.cuda.is_available() else "cpu",
            devices="auto",
            gradient_clip_val=0.1,
            limit_train_batches=30,
            callbacks=[],
            logger=False,
            enable_progress_bar=True,
            enable_model_summary=False
        )
        
        trainer.fit(
            self.model,
            train_dataloaders=train_dataloader,
        )
        
    def predict(self, df):
        if not self.model:
            raise RuntimeError("Модель не обучена. Вызовите train() сначала.")
        
        prediction_dataset = self._prepare_data(df)
        
        pred_dataloader = prediction_dataset.to_dataloader(
            train=False, batch_size=self.batch_size * 10
        )
        
        raw_predictions = self.model.predict(pred_dataloader, mode="raw", return_x=False)
        
        probabilities = torch.softmax(raw_predictions['prediction'], dim=-1)
        
        return probabilities.cpu().numpy()
