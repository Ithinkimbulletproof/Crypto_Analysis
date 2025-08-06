import pandas as pd
import numpy as np
import logging
from typing import Optional

logger = logging.getLogger(__name__)

class TechnicalIndicators:
    
    @staticmethod
    def rsi(prices: pd.Series, window: int = 14) -> pd.Series:
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi
    
    @staticmethod
    def macd(prices: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> dict:
        ema_fast = prices.ewm(span=fast).mean()
        ema_slow = prices.ewm(span=slow).mean()
        macd_line = ema_fast - ema_slow
        signal_line = macd_line.ewm(span=signal).mean()
        histogram = macd_line - signal_line
        
        return {
            'macd_line': macd_line,
            'macd_signal': signal_line,
            'macd_histogram': histogram
        }
    
    @staticmethod
    def bollinger_bands(prices: pd.Series, window: int = 20, std_dev: float = 2) -> dict:
        sma = prices.rolling(window=window).mean()
        std = prices.rolling(window=window).std()
        
        upper_band = sma + (std * std_dev)
        lower_band = sma - (std * std_dev)
        bb_position = (prices - sma) / (upper_band - lower_band)
        bb_width = (upper_band - lower_band) / sma
        
        return {
            'bb_upper': upper_band,
            'bb_lower': lower_band,
            'bb_middle': sma,
            'bb_position': bb_position,
            'bb_width': bb_width
        }
    
    @staticmethod
    def stochastic(high: pd.Series, low: pd.Series, close: pd.Series, k_window: int = 14, d_window: int = 3) -> dict:
        lowest_low = low.rolling(window=k_window).min()
        highest_high = high.rolling(window=k_window).max()
        
        k_percent = 100 * ((close - lowest_low) / (highest_high - lowest_low))
        d_percent = k_percent.rolling(window=d_window).mean()
        
        return {
            'stoch_k': k_percent,
            'stoch_d': d_percent
        }
    
    @staticmethod
    def atr(high: pd.Series, low: pd.Series, close: pd.Series, window: int = 14) -> pd.Series:
        tr1 = high - low
        tr2 = abs(high - close.shift(1))
        tr3 = abs(low - close.shift(1))
        
        true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = true_range.rolling(window=window).mean()
        
        return atr

class FeatureEngineer:
    
    def __init__(self):
        self.ti = TechnicalIndicators()
    
    def create_price_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        for lag in [1, 3, 6, 12, 24]:
            df[f'close_lag_{lag}h'] = df['close_price'].shift(lag)
            df[f'volume_lag_{lag}h'] = df['volume'].shift(lag) if 'volume' in df.columns else np.nan

        df['price_change_1h'] = df['close_price'].pct_change(1)
        df['price_change_3h'] = df['close_price'].pct_change(3)
        df['price_change_6h'] = df['close_price'].pct_change(6)
        df['price_change_24h'] = df['close_price'].pct_change(24)

        df['log_return_1h'] = np.log(df['close_price'] / df['close_price'].shift(1))
        df['log_return_24h'] = np.log(df['close_price'] / df['close_price'].shift(24))
        
        return df
    
    def create_moving_averages(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        for window in [5, 10, 20, 50]:
            df[f'sma_{window}'] = df['close_price'].rolling(window).mean()
            df[f'ema_{window}'] = df['close_price'].ewm(span=window).mean()

        df['price_vs_sma5'] = df['close_price'] / df['sma_5'] - 1
        df['price_vs_sma20'] = df['close_price'] / df['sma_20'] - 1
        df['price_vs_ema10'] = df['close_price'] / df['ema_10'] - 1
        df['price_vs_ema50'] = df['close_price'] / df['ema_50'] - 1

        df['sma5_vs_sma20'] = df['sma_5'] / df['sma_20'] - 1
        df['ema10_vs_ema50'] = df['ema_10'] / df['ema_50'] - 1
        
        return df
    
    def create_volatility_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        for window in [5, 10, 20]:
            df[f'volatility_{window}h'] = df['close_price'].rolling(window).std()
            df[f'volatility_norm_{window}h'] = df[f'volatility_{window}h'] / df['close_price']

        if 'high_price' in df.columns and 'low_price' in df.columns:
            df['hl_spread'] = (df['high_price'] - df['low_price']) / df['close_price']
            df['hl_spread_ma5'] = df['hl_spread'].rolling(5).mean()

            df['atr_14'] = self.ti.atr(df['high_price'], df['low_price'], df['close_price'])
            df['atr_norm'] = df['atr_14'] / df['close_price']
        
        return df
    
    def create_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        df['rsi_14'] = self.ti.rsi(df['close_price'], 14)
        df['rsi_7'] = self.ti.rsi(df['close_price'], 7)

        macd_data = self.ti.macd(df['close_price'])
        for key, value in macd_data.items():
            df[key] = value

        bb_data = self.ti.bollinger_bands(df['close_price'])
        for key, value in bb_data.items():
            df[key] = value

        if 'high_price' in df.columns and 'low_price' in df.columns:
            stoch_data = self.ti.stochastic(df['high_price'], df['low_price'], df['close_price'])
            for key, value in stoch_data.items():
                df[key] = value
        
        return df
    
    def create_interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        if 'rsi_14' in df.columns and 'macd_line' in df.columns:
            df['rsi_macd_interaction'] = df['rsi_14'] * df['macd_line']
            
        if 'bb_position' in df.columns and 'rsi_14' in df.columns:
            df['bb_rsi_interaction'] = df['bb_position'] * (df['rsi_14'] - 50) / 50

        if 'hour' in df.columns:
            df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
            df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
            
        if 'day_of_week' in df.columns:
            df['dow_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
            df['dow_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
        
        return df
    
    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        logger.info("🔧 Начинаем Feature Engineering...")
        
        df = self.create_price_features(df)
        logger.info("✅ Созданы ценовые признаки")
        
        df = self.create_moving_averages(df)
        logger.info("✅ Созданы скользящие средние")
        
        df = self.create_volatility_features(df)
        logger.info("✅ Созданы признаки волатильности")
        
        df = self.create_technical_indicators(df)
        logger.info("✅ Созданы технические индикаторы")
        
        df = self.create_interaction_features(df)
        logger.info("✅ Созданы взаимодействующие признаки")

        df = df.replace([np.inf, -np.inf], np.nan)

        numeric_columns = df.select_dtypes(include=[np.number]).columns
        for col in numeric_columns:
            if col not in ['date', 'target']:
                df[col] = df[col].fillna(df[col].median())
        
        logger.info(f"🎯 Feature Engineering завершен. Создано {len(df.columns)} признаков")
        return df
