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

    @staticmethod
    def obv(prices: pd.Series, volume: pd.Series) -> pd.Series:
        change = prices.diff()
        direction = np.where(change > 0, 1, np.where(change < 0, -1, 0))
        direction[0] = 0
        obv = (direction * volume).cumsum()
        return obv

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
    
    def create_volume_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        if 'volume' in df.columns and 'close_price' in df.columns:
            df['obv'] = self.ti.obv(df['close_price'], df['volume'])
            df['obv_sma_20'] = df['obv'].rolling(20).mean()
            df['obv_slope'] = df['obv'].pct_change(5)
            
            df['vol_sma_20'] = df['volume'].rolling(20).mean()
            df['vol_vs_sma20'] = df['volume'] / df['vol_sma_20'].replace(0, np.nan)

            if all(c in df.columns for c in ['open_price', 'high_price', 'low_price', 'close_price']):
                hl_range = (df['high_price'] - df['low_price']).replace(0, np.nan)
                buy_frac = (df['close_price'] - df['low_price']) / hl_range
                sell_frac = (df['high_price'] - df['close_price']) / hl_range
                buy_frac = buy_frac.fillna(0.5)
                sell_frac = sell_frac.fillna(0.5)

                buy_vol = df['volume'] * buy_frac
                sell_vol = df['volume'] * sell_frac
                delta = buy_vol - sell_vol

                df['cvd'] = delta.cumsum()
                for w in [6, 12, 24]:
                    df[f'cvd_sum_{w}'] = delta.rolling(w).sum()
                df['cvd_slope_12'] = df['cvd'].pct_change(12)
                df['cvd_vs_price'] = df['cvd'].pct_change(24) - df['close_price'].pct_change(24)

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
    
    def create_regime_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Создает признаки рыночного режима (тренд/флэт/волатильность)"""
        df = df.copy()
        
        if 'close_price' not in df.columns:
            return df
        
        # Определение тренда через ADX-подобный индикатор
        ema_fast = df['close_price'].ewm(span=12, adjust=False).mean()
        ema_slow = df['close_price'].ewm(span=26, adjust=False).mean()
        
        # Сила тренда
        trend_strength = abs(ema_fast - ema_slow) / df['close_price']
        df['trend_strength'] = trend_strength
        
        # Направление тренда (-1 = вниз, 0 = флэт, 1 = вверх)
        trend_direction = np.where(ema_fast > ema_slow, 1, np.where(ema_fast < ema_slow, -1, 0))
        df['trend_direction'] = trend_direction
        
        # Нормализованная сила тренда
        trend_strength_rolling = trend_strength.rolling(100)
        df['trend_strength_norm'] = (trend_strength - trend_strength_rolling.min()) / (
            trend_strength_rolling.max() - trend_strength_rolling.min() + 1e-8
        )
        
        # Режим рынка (0 = флэт, 1 = тренд)
        df['is_trending'] = (df['trend_strength_norm'] > 0.6).astype(int)
        df['is_flat'] = (df['trend_strength_norm'] < 0.4).astype(int)
        
        # Волатильность режима
        returns = df['close_price'].pct_change()
        df['volatility_regime'] = returns.rolling(24).std()
        df['volatility_regime_norm'] = df['volatility_regime'] / df['close_price']
        
        # Высокая/низкая волатильность
        vol_median = df['volatility_regime_norm'].rolling(100).median()
        df['is_high_vol'] = (df['volatility_regime_norm'] > vol_median * 1.5).astype(int)
        df['is_low_vol'] = (df['volatility_regime_norm'] < vol_median * 0.5).astype(int)
        
        return df
    
    def create_temporal_patterns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Создает признаки временных паттернов (только ключевые)"""
        df = df.copy()
        
        if 'date' in df.columns:
            df['date'] = pd.to_datetime(df['date'], errors='coerce')
            if 'hour' not in df.columns:
                df['hour'] = df['date'].dt.hour
            if 'day_of_week' not in df.columns:
                df['day_of_week'] = df['date'].dt.dayofweek
        
        # Циклические признаки для часа (ключевые для временных паттернов)
        if 'hour' in df.columns:
            df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
            df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
        
        # Циклические признаки для дня недели
        if 'day_of_week' in df.columns:
            df['dow_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
            df['dow_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
            # Является ли выходным (суббота/воскресенье) - важный паттерн
            df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        
        # Средняя доходность по часам (causal: expanding mean, только прошлые данные)
        if 'hour' in df.columns and 'close_price' in df.columns and len(df) > 168:
            returns = df['close_price'].pct_change()
            df['hourly_avg_return'] = (
                returns.groupby(df['hour']).expanding().mean()
                .reset_index(level=0, drop=True).sort_index()
            )
        
        return df
    
    def create_momentum_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Создает улучшенные моментные признаки"""
        df = df.copy()
        
        if 'close_price' not in df.columns:
            return df
        
        returns = df['close_price'].pct_change()
        
        # Улучшенный RSI с разными окнами
        for window in [7, 14, 21]:
            df[f'rsi_{window}'] = self.ti.rsi(df['close_price'], window)
        
        # Момент импульса (Rate of Change)
        for period in [5, 10, 20]:
            df[f'roc_{period}'] = (df['close_price'] - df['close_price'].shift(period)) / df['close_price'].shift(period) * 100
        
        # Ускорение цены (вторая производная)
        df['price_acceleration'] = returns.diff()
        df['price_acceleration_ma5'] = df['price_acceleration'].rolling(5).mean()
        
        # Сила импульса (комбинация RSI и MACD)
        if 'rsi_14' in df.columns and 'macd_line' in df.columns:
            df['momentum_strength'] = (df['rsi_14'] - 50) / 50 * df['macd_line']
        
        # Накопленный импульс (сумма положительных/отрицательных движений)
        positive_moves = returns.where(returns > 0, 0)
        negative_moves = returns.where(returns < 0, 0)
        df['cumulative_positive_momentum'] = positive_moves.rolling(24).sum()
        df['cumulative_negative_momentum'] = negative_moves.rolling(24).sum()
        df['momentum_balance'] = df['cumulative_positive_momentum'] + df['cumulative_negative_momentum']
        
        # Относительная сила (сравнение с предыдущими периодами)
        df['momentum_vs_prev_24h'] = returns.rolling(24).mean() / (returns.shift(24).rolling(24).mean() + 1e-8)
        
        return df
    
    def create_normalized_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Создает нормализованные признаки относительно цены/объема (только для ключевых признаков)"""
        df = df.copy()
        
        if 'close_price' not in df.columns:
            return df
        
        # Нормализация только для ключевых ценовых признаков (не всех!)
        key_price_cols = ['sma_20', 'sma_50', 'ema_10', 'ema_50', 'bb_upper', 'bb_lower']
        for col in key_price_cols:
            if col in df.columns and df[col].dtype in [np.float64, np.float32]:
                df[f'{col}_norm'] = df[col] / df['close_price'] - 1
        
        # Z-score нормализация только для ключевых индикаторов (более информативных)
        key_indicators = ['rsi_14', 'macd_line', 'bb_position']
        for indicator in key_indicators:
            if indicator in df.columns:
                mean_val = df[indicator].rolling(100).mean()
                std_val = df[indicator].rolling(100).std()
                df[f'{indicator}_zscore'] = (df[indicator] - mean_val) / (std_val + 1e-8)
        
        return df
    
    def create_derivatives_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Фичи из деривативных данных: funding rate, OI, long/short ratio."""
        df = df.copy()

        if 'funding_rate' in df.columns:
            df['funding_rate'] = df['funding_rate'].ffill()
            df['funding_rate_abs'] = df['funding_rate'].abs()
            df['funding_rate_ma8'] = df['funding_rate'].rolling(8, min_periods=1).mean()
            df['funding_rate_std8'] = df['funding_rate'].rolling(8, min_periods=1).std()
            df['funding_rate_zscore'] = (
                (df['funding_rate'] - df['funding_rate_ma8'])
                / (df['funding_rate_std8'] + 1e-10)
            )
            df['funding_extreme_pos'] = (df['funding_rate'] > 0.001).astype(int)
            df['funding_extreme_neg'] = (df['funding_rate'] < -0.001).astype(int)

        if 'open_interest' in df.columns:
            df['open_interest'] = df['open_interest'].ffill()
            oi = df['open_interest']
            df['oi_change_1h'] = oi.pct_change(1)
            df['oi_change_4h'] = oi.pct_change(4)
            df['oi_change_24h'] = oi.pct_change(24)
            df['oi_sma_24'] = oi.rolling(24, min_periods=1).mean()
            df['oi_vs_sma24'] = oi / df['oi_sma_24'].replace(0, np.nan)
            if 'close_price' in df.columns:
                price_chg = df['close_price'].pct_change(24)
                oi_chg = oi.pct_change(24)
                df['oi_price_divergence'] = oi_chg - price_chg

        if 'long_ratio' in df.columns and 'short_ratio' in df.columns:
            df['long_ratio'] = df['long_ratio'].ffill()
            df['short_ratio'] = df['short_ratio'].ffill()
            df['ls_ratio'] = df['long_ratio'] / df['short_ratio'].replace(0, np.nan)
            df['ls_ratio_ma8'] = df['ls_ratio'].rolling(8, min_periods=1).mean()
            df['ls_imbalance'] = df['long_ratio'] - df['short_ratio']
            df['ls_crowd_long'] = (df['ls_ratio'] > 1.5).astype(int)
            df['ls_crowd_short'] = (df['ls_ratio'] < 0.67).astype(int)
            df['ls_ratio_change_4h'] = df['ls_ratio'].pct_change(4)

        if 'funding_rate' in df.columns and 'open_interest' in df.columns:
            df['funding_oi_interaction'] = df['funding_rate'] * df.get('oi_change_24h', pd.Series(0, index=df.index))

        if 'funding_rate' in df.columns and 'long_ratio' in df.columns:
            df['funding_crowd_signal'] = df['funding_rate'] * df.get('ls_imbalance', pd.Series(0, index=df.index))

        return df

    def create_advanced_interactions(self, df: pd.DataFrame) -> pd.DataFrame:
        """Создает более сложные взаимодействия между признаками (только наиболее информативные)"""
        df = df.copy()
        
        # Только ключевые взаимодействия, которые действительно информативны
        
        # Взаимодействие RSI и MACD с учетом режима (важное для определения силы сигнала)
        if 'rsi_14' in df.columns and 'macd_line' in df.columns and 'trend_strength_norm' in df.columns:
            df['rsi_macd_trend_interaction'] = df['rsi_14'] * df['macd_line'] * df['trend_strength_norm']
        
        # Сигналы перекупленности/перепроданности (важные для торговли)
        if 'bb_position' in df.columns and 'rsi_14' in df.columns:
            df['overbought_signal'] = ((df['bb_position'] > 0.8) & (df['rsi_14'] > 70)).astype(int)
            df['oversold_signal'] = ((df['bb_position'] < -0.8) & (df['rsi_14'] < 30)).astype(int)
        
        # Дивергенция OBV и цены (важный сигнал)
        if 'obv' in df.columns and 'close_price' in df.columns:
            price_change = df['close_price'].pct_change(24)
            obv_change = df['obv'].pct_change(24)
            df['price_obv_divergence'] = price_change - obv_change
        
        # Взаимодействие волатильности и тренда (важно для управления рисками)
        if 'volatility_regime_norm' in df.columns and 'trend_strength_norm' in df.columns:
            df['vol_trend_interaction'] = df['volatility_regime_norm'] * df['trend_strength_norm']
        
        # Комплексный сигнал силы (объединяет ключевые индикаторы)
        signal_components = []
        if 'rsi_14' in df.columns:
            signal_components.append((df['rsi_14'] - 50) / 50)
        if 'macd_line' in df.columns:
            signal_components.append(df['macd_line'] / (df['close_price'] + 1e-8))
        if 'bb_position' in df.columns:
            signal_components.append(df['bb_position'])
        if signal_components:
            df['composite_signal_strength'] = pd.concat(signal_components, axis=1).mean(axis=1)
        
        return df
    
    def create_interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        if 'rsi_14' in df.columns and 'macd_line' in df.columns:
            df['rsi_macd_interaction'] = df['rsi_14'] * df['macd_line']
            
        if 'bb_position' in df.columns and 'rsi_14' in df.columns:
            df['bb_rsi_interaction'] = df['bb_position'] * (df['rsi_14'] - 50) / 50

        if 'obv' in df.columns and 'close_price' in df.columns:
            df['price_obv_corr_24'] = df['close_price'].rolling(24).corr(df['obv'])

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
        
        df = self.create_volume_features(df)
        logger.info("✅ Созданы признаки объема (OBV, CVD и др.)")

        df = self.create_derivatives_features(df)
        logger.info("✅ Созданы деривативные признаки (funding, OI, L/S)")

        df = self.create_technical_indicators(df)
        logger.info("✅ Созданы технические индикаторы")
        
        df = self.create_regime_features(df)
        logger.info("✅ Созданы режимные признаки")
        
        df = self.create_temporal_patterns(df)
        logger.info("✅ Созданы временные паттерны")
        
        df = self.create_momentum_features(df)
        logger.info("✅ Созданы моментные признаки")
        
        df = self.create_normalized_features(df)
        logger.info("✅ Созданы нормализованные признаки")
        
        df = self.create_interaction_features(df)
        logger.info("✅ Созданы базовые взаимодействующие признаки")
        
        df = self.create_advanced_interactions(df)
        logger.info("✅ Созданы продвинутые взаимодействующие признаки")

        df = df.replace([np.inf, -np.inf], np.nan)

        numeric_columns = df.select_dtypes(include=[np.number]).columns
        for col in numeric_columns:
            if col not in ['date', 'target', 'trend_strength', 'market_regime']:
                df[col] = df[col].ffill().bfill()
        
        logger.info(f"🎯 Feature Engineering завершен. Создано {len(df.columns)} признаков")
        return df
