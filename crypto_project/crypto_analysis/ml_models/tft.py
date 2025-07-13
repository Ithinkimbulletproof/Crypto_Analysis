import pandas as pd
import torch
from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet, Trainer
from pytorch_forecasting.data import GroupNormalizer
from pytorch_lightning import seed_everything

class TFTWrapper:
    def __init__(self, max_encoder_length=30, max_prediction_length=1, hidden_size=16, epochs=30, gpus=0, seed=42):
        self.max_encoder_length = max_encoder_length
        self.max_prediction_length = max_prediction_length
        self.hidden_size = hidden_size
        self.epochs = epochs
        self.gpus = gpus
        self.model = None
        self.dataset = None
        self.target = None
        self.seed = seed

    def fit(self, df: pd.DataFrame, target_col: str, time_idx_col: str = "time_idx", group_col: str = "series"):
        seed_everything(self.seed)
        self.target = target_col
        # df должен содержать time_idx, group_col, target_col и все признаки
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
            time_varying_known_reals=[],  # Нет признаков, известных в будущем
            time_varying_unknown_categoricals=[],
            time_varying_unknown_reals=[c for c in df.columns if c not in [time_idx_col, group_col]],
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
            output_size=1,
            loss=torch.nn.MSELoss(),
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
            train_dataloaders=training.to_dataloader(train=True, batch_size=64, num_workers=0),
        )

    def predict(self, df: pd.DataFrame):
        """
        Делает предсказания для каждой временной точки в датафрейме.
        df должен содержать достаточно истории (>= max_encoder_length) для каждой точки.
        """
        if self.model is None:
            raise RuntimeError("Модель не обучена. Вызовите .fit() сначала.")
        predictions = self.model.predict(df)
        return predictions.numpy().flatten() 