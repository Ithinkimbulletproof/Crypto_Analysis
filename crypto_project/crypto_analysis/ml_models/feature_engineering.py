import pandas as pd
import numpy as np
import logging
from typing import Optional

from crypto_analysis.ml_models.mtf_features import add_mtf_features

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
        
        # Волатильность режима (returns уже безразмерны, нормализуем z-score)
        returns = df['close_price'].pct_change()
        df['volatility_regime'] = returns.rolling(24).std()
        vol_rolling_mean = df['volatility_regime'].rolling(100, min_periods=10).mean()
        vol_rolling_std = df['volatility_regime'].rolling(100, min_periods=10).std()
        df['volatility_regime_norm'] = (df['volatility_regime'] - vol_rolling_mean) / (vol_rolling_std + 1e-10)
        
        # Высокая/низкая волатильность
        vol_median = df['volatility_regime'].rolling(100).median()
        df['is_high_vol'] = (df['volatility_regime'] > vol_median * 1.5).astype(int)
        df['is_low_vol'] = (df['volatility_regime'] < vol_median * 0.5).astype(int)
        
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
            df['oi_change_1h'] = oi.pct_change(1, fill_method=None)
            df['oi_change_4h'] = oi.pct_change(4, fill_method=None)
            df['oi_change_24h'] = oi.pct_change(24, fill_method=None)
            df['oi_sma_24'] = oi.rolling(24, min_periods=1).mean()
            df['oi_vs_sma24'] = oi / df['oi_sma_24'].replace(0, np.nan)
            if 'close_price' in df.columns:
                price_chg = df['close_price'].pct_change(24, fill_method=None)
                oi_chg = oi.pct_change(24, fill_method=None)
                df['oi_price_divergence'] = oi_chg - price_chg

        if 'long_ratio' in df.columns and 'short_ratio' in df.columns:
            df['long_ratio'] = df['long_ratio'].ffill()
            df['short_ratio'] = df['short_ratio'].ffill()
            df['ls_ratio'] = df['long_ratio'] / df['short_ratio'].replace(0, np.nan)
            df['ls_ratio_ma8'] = df['ls_ratio'].rolling(8, min_periods=1).mean()
            df['ls_imbalance'] = df['long_ratio'] - df['short_ratio']
            df['ls_crowd_long'] = (df['ls_ratio'] > 1.5).astype(int)
            df['ls_crowd_short'] = (df['ls_ratio'] < 0.67).astype(int)
            df['ls_ratio_change_4h'] = df['ls_ratio'].pct_change(4, fill_method=None)

        if 'funding_rate' in df.columns and 'open_interest' in df.columns:
            df['funding_oi_interaction'] = df['funding_rate'] * df.get('oi_change_24h', pd.Series(0, index=df.index))

        if 'funding_rate' in df.columns and 'long_ratio' in df.columns:
            df['funding_crowd_signal'] = df['funding_rate'] * df.get('ls_imbalance', pd.Series(0, index=df.index))

        return df

    def create_multitimeframe_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Higher-TF indicators (4h, 1d) resampled back to 1h without look-ahead."""
        df = df.copy()
        if 'close_price' not in df.columns or len(df) < 48:
            return df

        close = df['close_price']

        for period, label in [(4, '4h'), (24, '1d')]:
            close_resampled = close.iloc[::period]
            rsi_htf = self.ti.rsi(close_resampled, 14)
            rsi_htf = rsi_htf.reindex(close.index).ffill()
            df[f'rsi_{label}'] = rsi_htf

            sma_htf = close.rolling(20 * period, min_periods=period).mean()
            std_htf = close.rolling(20 * period, min_periods=period).std()
            bb_upper = sma_htf + 2 * std_htf
            bb_lower = sma_htf - 2 * std_htf
            bb_range = (bb_upper - bb_lower).replace(0, np.nan)
            df[f'bb_position_{label}'] = (close - sma_htf) / bb_range
            df[f'bb_width_{label}'] = bb_range / sma_htf

            ema_fast = close.ewm(span=12 * period, min_periods=period).mean()
            ema_slow = close.ewm(span=26 * period, min_periods=period).mean()
            df[f'ema_cross_{label}'] = (ema_fast - ema_slow) / close

            vol_htf = close.pct_change(1).rolling(period * 20, min_periods=period).std()
            df[f'volatility_{label}'] = vol_htf

        return df

    def create_real_mtf_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Настоящие 4h/1d MTF-фичи из OHLC-ресемпла 1h (Фаза 3.1).

        В отличие от create_multitimeframe_features (close-only proxy) использует
        полную OHLC-агрегацию, chunk-aware и без look-ahead (см. mtf_features).
        """
        return add_mtf_features(df)

    def create_vwap_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Volume Weighted Average Price and deviations."""
        df = df.copy()
        if not all(c in df.columns for c in ['high_price', 'low_price', 'close_price', 'volume']):
            return df

        typical_price = (df['high_price'] + df['low_price'] + df['close_price']) / 3
        vol = df['volume'].replace(0, np.nan)

        for win in [24, 72, 168]:
            cum_tp_vol = (typical_price * vol).rolling(win, min_periods=1).sum()
            cum_vol = vol.rolling(win, min_periods=1).sum()
            vwap = cum_tp_vol / cum_vol.replace(0, np.nan)
            df[f'vwap_{win}h'] = vwap
            df[f'price_vs_vwap_{win}h'] = (df['close_price'] - vwap) / vwap.replace(0, np.nan)

            sq_dev = ((typical_price - vwap) ** 2 * vol).rolling(win, min_periods=1).sum()
            vwap_std = np.sqrt(sq_dev / cum_vol.replace(0, np.nan))
            df[f'vwap_zscore_{win}h'] = (df['close_price'] - vwap) / vwap_std.replace(0, np.nan)

        return df

    def create_mfi_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Money Flow Index — volume-weighted RSI."""
        df = df.copy()
        if not all(c in df.columns for c in ['high_price', 'low_price', 'close_price', 'volume']):
            return df

        typical_price = (df['high_price'] + df['low_price'] + df['close_price']) / 3
        raw_money_flow = typical_price * df['volume']
        tp_diff = typical_price.diff()

        for win in [14, 28]:
            pos_flow = raw_money_flow.where(tp_diff > 0, 0).rolling(win, min_periods=1).sum()
            neg_flow = raw_money_flow.where(tp_diff < 0, 0).rolling(win, min_periods=1).sum()
            mfi_ratio = pos_flow / neg_flow.replace(0, np.nan)
            df[f'mfi_{win}'] = 100 - (100 / (1 + mfi_ratio))

        df['mfi_overbought'] = (df['mfi_14'] > 80).astype(int) if 'mfi_14' in df.columns else 0
        df['mfi_oversold'] = (df['mfi_14'] < 20).astype(int) if 'mfi_14' in df.columns else 0

        return df

    def create_candlestick_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Quantified candlestick patterns from OHLCV."""
        df = df.copy()
        needed = ['open_price', 'high_price', 'low_price', 'close_price']
        if not all(c in df.columns for c in needed):
            return df

        o, h, l, c = df['open_price'], df['high_price'], df['low_price'], df['close_price']
        body = (c - o).abs()
        full_range = (h - l).replace(0, np.nan)
        upper_shadow = h - pd.concat([o, c], axis=1).max(axis=1)
        lower_shadow = pd.concat([o, c], axis=1).min(axis=1) - l

        df['body_ratio'] = body / full_range
        df['upper_shadow_ratio'] = upper_shadow / full_range
        df['lower_shadow_ratio'] = lower_shadow / full_range

        small_body = body < full_range * 0.1
        df['doji'] = (small_body).astype(int)

        bull_body = (c > o).astype("boolean")
        bear_body = (c < o).astype("boolean")
        prev_bull = bull_body.shift(1).fillna(False).astype(bool)
        prev_bear = bear_body.shift(1).fillna(False).astype(bool)
        curr_wraps_prev = (body > body.shift(1))

        df['bullish_engulfing'] = (bull_body & prev_bear & curr_wraps_prev).astype(int)
        df['bearish_engulfing'] = (bear_body & prev_bull & curr_wraps_prev).astype(int)

        long_lower = lower_shadow > body * 2
        short_upper = upper_shadow < body * 0.5
        df['hammer'] = (long_lower & short_upper & (body > 0)).astype(int)

        long_upper = upper_shadow > body * 2
        short_lower = lower_shadow < body * 0.5
        df['shooting_star'] = (long_upper & short_lower & (body > 0)).astype(int)

        avg_body = body.rolling(20, min_periods=5).mean()
        df['big_candle'] = (body > avg_body * 2).astype(int)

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
    

    def _rolling_onchain(
        self,
        df: pd.DataFrame,
        col: str,
        window: int,
        agg: str,
    ) -> pd.Series:
        if agg == "sum":
            min_per = 1
        elif agg == "std":
            min_per = max(20, window // 3)
        else:
            min_per = max(1, window // 3)
        if "chunk_id" in df.columns:
            from crypto_analysis.preprocess.dataset_stitching import (
                rolling_by_chunk,
            )
            group_col = (
                "series" if ("series" in df.columns
                             and df["series"].nunique() > 1)
                else None
            )
            return rolling_by_chunk(
                df, col, window=window, agg=agg,
                chunk_col="chunk_id", group_col=group_col,
                min_periods=min_per,
            )
        if "series" in df.columns and df["series"].nunique() > 1:
            return df.groupby("series")[col].transform(
                lambda s: getattr(
                    s.rolling(window, min_periods=min_per), agg,
                )()
            )
        return getattr(
            df[col].rolling(window, min_periods=min_per), agg,
        )()

    def create_onchain_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        if df.empty:
            return df

        onchain_cols = [c for c in df.columns if c.startswith("onchain_")]
        if not onchain_cols:
            return df

        # 1. Exchange netflow (BTC/ETH, CoinMetrics)
        flow_in_col = "onchain_FlowInExNtv"
        flow_out_col = "onchain_FlowOutExNtv"
        if flow_in_col in df.columns and flow_out_col in df.columns:
            flow_in = df[flow_in_col].fillna(0.0)
            flow_out = df[flow_out_col].fillna(0.0)
            df["onchain_exchange_netflow_1d"] = flow_in - flow_out
            df["onchain_exchange_netflow_7d"] = self._rolling_onchain(
                df, "onchain_exchange_netflow_1d", 7 * 24, "sum",
            )

        # 2. MVRV Z-score (90-day rolling, BTC-specific bottom/top detector)
        if "onchain_CapMVRVCur" in df.columns:
            mvrv = df["onchain_CapMVRVCur"]
            mvrv_mean = self._rolling_onchain(df, "onchain_CapMVRVCur", 90 * 24, "mean")
            mvrv_std = self._rolling_onchain(df, "onchain_CapMVRVCur", 90 * 24, "std")
            df["onchain_mvrv_z_score"] = (
                (mvrv - mvrv_mean) / (mvrv_std.replace(0, np.nan))
            )

        # 3. NUPL zones (capitulation <0, euphoria >0.75)
        if "onchain_NUPL" in df.columns:
            nupl = df["onchain_NUPL"]
            df["onchain_nupl_capitulation"] = (nupl < 0).astype(int)
            df["onchain_nupl_euphoria"] = (nupl > 0.75).astype(int)

        # 4. Active addresses z-score (30d rolling)
        if "onchain_AdrActCnt" in df.columns:
            adr = df["onchain_AdrActCnt"]
            adr_mean = self._rolling_onchain(df, "onchain_AdrActCnt", 30 * 24, "mean")
            adr_std = self._rolling_onchain(df, "onchain_AdrActCnt", 30 * 24, "std")
            df["onchain_active_addresses_zscore"] = (
                (adr - adr_mean) / (adr_std.replace(0, np.nan))
            )

        # 5. Stablecoin supply change (GLOBAL, DefiLlama)
        supply_map = {
            "total": "onchain_stablecoin_mcap_total_usd",
            "usdt": "onchain_stable_USDT_supply_usd",
            "usdc": "onchain_stable_USDC_supply_usd",
        }
        for name, col in supply_map.items():
            if col in df.columns:
                s = df[col].ffill()
                # 7 дней * 24 бара
                df[f"onchain_{name}_supply_change_7d"] = s.pct_change(
                    7 * 24, fill_method=None,
                )
                df[f"onchain_{name}_supply_change_30d"] = s.pct_change(
                    30 * 24, fill_method=None,
                )

        # Acceleration: фактический темп на 7d vs "нормализованный" 30d,
        # приведённый к 7-дневному эквиваленту. Положительное значение =
        # последняя неделя растёт быстрее среднего за 30 дней.
        if (
            "onchain_total_supply_change_7d" in df.columns
            and "onchain_total_supply_change_30d" in df.columns
        ):
            df["onchain_stablecoin_supply_acceleration"] = (
                df["onchain_total_supply_change_7d"]
                - df["onchain_total_supply_change_30d"] * (7.0 / 30.0)
            )

        # 6. Dev activity change (per-symbol, GitHub)
        if "onchain_dev_commits_weekly" in df.columns:
            dev = df["onchain_dev_commits_weekly"].ffill()
            df["onchain_dev_commits_change_4w"] = dev.pct_change(
                4 * 7 * 24, fill_method=None,
            )

        # 7. Composite accumulation score (−1..+1, >0 bullish)
        # Веса взяты из эмпирики Glassnode/CryptoQuant — exchange netflow и
        # MVRV дают самый сильный lead, stablecoin supply — средний, dev
        # activity — long-term фон (меньший вес).
        components = []

        if "onchain_exchange_netflow_7d" in df.columns:
            # < 0 = accumulation (bullish), > 0 = sell pressure (bearish)
            normalised = -np.tanh(
                df["onchain_exchange_netflow_7d"] / 10_000.0
            )
            components.append(("netflow", normalised, 0.35))

        if "onchain_mvrv_z_score" in df.columns:
            # < 0 = undervalued (bullish), > 0 = overvalued (bearish)
            normalised = -np.tanh(df["onchain_mvrv_z_score"])
            components.append(("mvrv", normalised, 0.30))

        if "onchain_total_supply_change_7d" in df.columns:
            # +1% week = сухой порох → bullish
            normalised = np.tanh(
                df["onchain_total_supply_change_7d"] * 100.0
            )
            components.append(("stable", normalised, 0.25))

        if "onchain_dev_commits_change_4w" in df.columns:
            # рост dev activity = bullish long-term
            normalised = np.tanh(df["onchain_dev_commits_change_4w"])
            components.append(("dev", normalised, 0.10))

        if components:
            weights = np.array([c[2] for c in components])
            weights = weights / weights.sum()  # renormalise
            stacked = pd.concat([c[1] for c in components], axis=1)
            df["onchain_accumulation_score"] = (
                stacked.mul(weights, axis=1).sum(axis=1, skipna=True)
            )
            df["onchain_regime_bullish"] = (
                df["onchain_accumulation_score"] > 0.30
            ).astype(int)
            df["onchain_regime_bearish"] = (
                df["onchain_accumulation_score"] < -0.30
            ).astype(int)

        return df

    def create_cross_asset_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        if df.empty:
            return df

        cross_cols = [c for c in df.columns if c.startswith("cross_")]
        has_fng = "fear_greed_index" in df.columns
        if not cross_cols and not has_fng:
            return df

        # 1. BTC dominance + regime flags
        if "cross_btc_dominance" in df.columns:
            btcd = df["cross_btc_dominance"]
            df["cross_btc_dominance_change_24h"] = btcd.pct_change(
                24, fill_method=None,
            )
            df["cross_btc_dominance_change_7d"] = btcd.pct_change(
                7 * 24, fill_method=None,
            )
            # BTC Season: doma > 58% (ZenAlgo 2025–2026)
            df["cross_btc_season"] = (btcd > 58.0).astype(int)
            # Alt Season: doma < 45%
            df["cross_alt_season"] = (btcd < 45.0).astype(int)

        # 2. ETH/BTC ratio
        if "cross_eth_btc_ratio" in df.columns:
            ebr = df["cross_eth_btc_ratio"]
            df["cross_eth_btc_ratio_change_24h"] = ebr.pct_change(
                24, fill_method=None,
            )
            df["cross_eth_btc_ratio_change_7d"] = ebr.pct_change(
                7 * 24, fill_method=None,
            )

        # 3. Traditional returns (SPX / DXY / Gold)
        for src, label in (
            ("cross_spx_price", "spx"),
            ("cross_dxy_price", "dxy"),
            ("cross_gold_price", "gold"),
        ):
            if src in df.columns:
                s = df[src]
                df[f"cross_{label}_return_24h"] = s.pct_change(
                    24, fill_method=None,
                )
                df[f"cross_{label}_return_7d"] = s.pct_change(
                    7 * 24, fill_method=None,
                )

        # 4. VIX signals
        if "cross_vix_price" in df.columns:
            vix = df["cross_vix_price"]
            df["cross_vix_level"] = vix
            df["cross_vix_change_24h"] = vix.pct_change(24, fill_method=None)
            df["cross_vix_high_fear"] = (vix > 25.0).astype(int)
            df["cross_vix_extreme_fear"] = (vix > 30.0).astype(int)
            # 30d rolling z-score (с уважением chunk_id)
            vix_mean = self._rolling_onchain(df, "cross_vix_price", 30 * 24, "mean")
            vix_std = self._rolling_onchain(df, "cross_vix_price", 30 * 24, "std")
            df["cross_vix_z_score_30d"] = (
                (vix - vix_mean) / (vix_std.replace(0, np.nan))
            )

        # 5. US10Y yield
        if "cross_us10y_yield" in df.columns:
            y10 = df["cross_us10y_yield"]
            df["cross_us10y_change_24h"] = y10.diff(24)  # процентные пункты
            df["cross_us10y_change_7d"] = y10.diff(7 * 24)

        # 6. Rolling корреляции pair vs SPX (20d, 60d)
        # NB: корреляция pct-return'ов устойчивее, чем корреляция уровней.
        if "close_price" in df.columns and "cross_spx_price" in df.columns:
            pair_ret = df["close_price"].pct_change(fill_method=None)
            spx_ret = df["cross_spx_price"].pct_change(fill_method=None)
            win20 = 20 * 24
            win60 = 60 * 24
            df["cross_corr_pair_spx_20d"] = pair_ret.rolling(
                win20, min_periods=win20 // 3,
            ).corr(spx_ret)
            df["cross_corr_pair_spx_60d"] = pair_ret.rolling(
                win60, min_periods=win60 // 3,
            ).corr(spx_ret)
            df["cross_corr_breakaway_spx"] = (
                df["cross_corr_pair_spx_20d"]
                - df["cross_corr_pair_spx_60d"]
            ).abs()

        if "close_price" in df.columns and "cross_dxy_price" in df.columns:
            pair_ret = df["close_price"].pct_change(fill_method=None)
            dxy_ret = df["cross_dxy_price"].pct_change(fill_method=None)
            df["cross_corr_pair_dxy_20d"] = pair_ret.rolling(
                20 * 24, min_periods=(20 * 24) // 3,
            ).corr(dxy_ret)

        # 7. Fear & Greed
        if has_fng:
            fng = df["fear_greed_index"]
            fng_mean = self._rolling_onchain(df, "fear_greed_index", 30 * 24, "mean")
            fng_std = self._rolling_onchain(df, "fear_greed_index", 30 * 24, "std")
            df["fear_greed_z_score"] = (
                (fng - fng_mean) / (fng_std.replace(0, np.nan))
            )
            df["fear_greed_change_3d"] = fng.diff(3 * 24)
            df["fear_greed_extreme_fear"] = (fng < 25).astype(int)
            df["fear_greed_extreme_greed"] = (fng > 75).astype(int)

        # 8. Composite risk-on / risk-off regime
        # risk_on:   SPX ret > 0, DXY ret < 0, VIX level < 20
        # risk_off:  SPX ret < 0, DXY ret > 0, VIX level > 25
        # Флаги и continuous score в диапазоне [-1, +1].
        components = []

        if "cross_spx_return_24h" in df.columns:
            components.append(
                ("spx", np.tanh(df["cross_spx_return_24h"] * 50.0), 0.30)
            )
        if "cross_dxy_return_24h" in df.columns:
            components.append(
                ("dxy", -np.tanh(df["cross_dxy_return_24h"] * 100.0), 0.25)
            )
        if "cross_vix_level" in df.columns:
            # VIX=15 нормален, VIX=25 уже страх → нормализуем относительно 20.
            components.append(
                ("vix", -np.tanh((df["cross_vix_level"] - 20.0) / 10.0), 0.30)
            )
        if "cross_gold_return_24h" in df.columns:
            # Сильный рост gold = risk-off (safe haven)
            components.append(
                ("gold", -np.tanh(df["cross_gold_return_24h"] * 100.0), 0.15)
            )

        if components:
            weights = np.array([c[2] for c in components])
            weights = weights / weights.sum()
            stacked = pd.concat([c[1] for c in components], axis=1)
            df["cross_regime_score"] = (
                stacked.mul(weights, axis=1).sum(axis=1, skipna=True)
            )
            df["cross_regime_risk_on"] = (
                df["cross_regime_score"] > 0.30
            ).astype(int)
            df["cross_regime_risk_off"] = (
                df["cross_regime_score"] < -0.30
            ).astype(int)

        return df

    # ────────────────────────────────────────────────────────────────
    # Фаза 2.2: Funding rate as ML signal + cost projection
    # ────────────────────────────────────────────────────────────────
    def create_funding_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Phase 2.2-specific funding features layered on top of базовых
        (`funding_rate_abs`, `_ma8`, `_zscore` 8h, `_extreme_pos/neg`,
        `funding_oi_interaction`, `funding_crowd_signal`), которые уже
        создаются `create_derivatives_features`. Здесь добавляем:

          * `funding_rate_direction` — sign ∈ {-1, 0, +1}
          * `funding_rate_z_score_7d` — chunk-aware 168h rolling z-score
            (правильная extreme-detection vs 8h zscore из базы)
          * `funding_rate_streak` — signed consecutive same-direction
            count, сбрасывается на sign-flip И на chunk_id boundary
            (отключение ПК → не тащим streak через gap)
          * `funding_expected_cost_24h` / `_36h` — projected cost
            для 24h-горизонта и max-holding (36 баров) в decimal-pct.
            Используется в `adjust_tp_for_funding` (Phase 2.2 part B).
          * `funding_crowding_long` / `_short` — refined contrarian
            flags при extreme funding (>+0.01% / <-0.01% per 8h)
          * `funding_payment_imminent` — флаг hour ∈ {0, 8, 16} UTC
            (Bybit funding cutoffs). Используется в Phase 2.3 для
            avoidance-логики; здесь публикуем как фичу.
          * `funding_signal_score` ∈ [-1, +1] — композитный contrarian
            signal: extreme positive funding → score < 0 (longs
            переполнены, short side getting fuel), extreme negative →
            score > 0. Магнитуда tanh(|funding| * 200).

        ❌ ЯВНО НЕ создаём `funding_carry_edge` — при VIP 0 carry-trade
        бесполезен и заведомо отрицателен (см. Phase 2.3 decision).
        Если когда-то VIP 3+ — добавим отдельно.

        Если `funding_rate` отсутствует — no-op, backward-compat.
        """
        df = df.copy()
        if df.empty or "funding_rate" not in df.columns:
            return df

        fr = df["funding_rate"]

        # 1. Direction sign (-1, 0, +1) — отдельная фича для модели.
        df["funding_rate_direction"] = np.sign(fr.fillna(0)).astype(int)

        # 2. Proper 7d z-score (chunk-aware), вместо 8h из базы.
        ma_7d = self._rolling_onchain(df, "funding_rate", 168, "mean")
        std_7d = self._rolling_onchain(df, "funding_rate", 168, "std")
        df["funding_rate_z_score_7d"] = (
            (fr - ma_7d) / std_7d.replace(0, np.nan)
        )

        # 3. Streak (signed, resets on sign change + chunk + series boundary).
        sign = np.sign(fr.fillna(0)).astype(int)
        sign_change = (sign != sign.shift(1)).astype(int)
        if "chunk_id" in df.columns:
            chunk_change = (
                df["chunk_id"] != df["chunk_id"].shift(1)
            ).astype(int)
            sign_change = (sign_change | chunk_change).astype(int)
        if "series" in df.columns and df["series"].nunique() > 1:
            series_change = (
                df["series"] != df["series"].shift(1)
            ).astype(int)
            sign_change = (sign_change | series_change).astype(int)
        group_id = sign_change.cumsum()
        streak_abs = df.groupby(group_id).cumcount() + 1
        df["funding_rate_streak"] = streak_abs.astype(int) * sign

        # 4. Expected cost projections (decimal pct).
        # funding_rate уже decimal (0.0001 = 0.01% per 8h cycle).
        df["funding_expected_cost_24h"] = fr * (24.0 / 8.0)   # 3 платежа
        df["funding_expected_cost_36h"] = fr * (36.0 / 8.0)   # 4.5 платежа

        # 5. Refined contrarian crowding flags (extreme = >0.01% per 8h).
        df["funding_crowding_long"] = (fr > 0.0001).astype(int)
        df["funding_crowding_short"] = (fr < -0.0001).astype(int)

        # 6. Payment-imminent flag (Bybit cutoffs at 00/08/16 UTC).
        if "date" in df.columns:
            try:
                hour = pd.to_datetime(df["date"], utc=True).dt.hour
                df["funding_payment_imminent"] = (
                    hour.isin([0, 8, 16])
                ).astype(int)
            except Exception:
                pass

        # 7. Composite contrarian-aware signal score ∈ [-1, +1].
        # Положительный funding = longs платят shorts → score < 0
        # (long-сигналы ослаблены, short-сигналы усилены).
        df["funding_signal_score"] = (
            -np.tanh(fr.fillna(0) * 200)
        ).clip(-1.0, 1.0)

        return df

    def create_liquidation_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        if df.empty:
            return df

        liq_cols = [c for c in df.columns if c.startswith("liq_")]
        if not liq_cols:
            return df

        vol_1h = df.get("liq_volume_usd_1h", pd.Series(np.nan, index=df.index))
        count_1h = df.get("liq_count_1h", pd.Series(np.nan, index=df.index))
        long_1h = df.get("liq_long_volume_usd_1h", pd.Series(np.nan, index=df.index))
        short_1h = df.get("liq_short_volume_usd_1h", pd.Series(np.nan, index=df.index))
        imb_1h = df.get("liq_imbalance_1h", pd.Series(np.nan, index=df.index))
        max_single = df.get("liq_max_single_usd_1h", pd.Series(np.nan, index=df.index))

        # 1. Volume dynamics (chunk-aware rolling)
        if "liq_volume_usd_1h" in df.columns:
            df["liq_volume_usd_1h_filled"] = vol_1h.fillna(0.0)
            df["liq_volume_usd_24h"] = self._rolling_onchain(
                df, "liq_volume_usd_1h_filled", 24, "sum",
            )
            df["liq_volume_usd_ma_7d"] = self._rolling_onchain(
                df, "liq_volume_usd_1h_filled", 7 * 24, "mean",
            )
            vol_std_7d = self._rolling_onchain(
                df, "liq_volume_usd_1h_filled", 7 * 24, "std",
            )
            df["liq_volume_z_score_7d"] = (
                (df["liq_volume_usd_1h_filled"] - df["liq_volume_usd_ma_7d"])
                / vol_std_7d.replace(0, np.nan)
            )
            # Spike: > 3× 7d MA (Smart Money API-style cascade building).
            # Важно: во время warm-up MA = NaN — тогда spike=0, не True, чтобы
            # не зажигать алерт на первых 7 днях истории.
            ma7 = df["liq_volume_usd_ma_7d"]
            df["liq_volume_spike"] = (
                (df["liq_volume_usd_1h_filled"] > ma7 * 3.0)
                & ma7.notna()
            ).astype(int)

        # 2. Imbalance derivatives
        if (
            "liq_long_volume_usd_1h" in df.columns
            and "liq_short_volume_usd_1h" in df.columns
        ):
            long_f = long_1h.fillna(0.0)
            short_f = short_1h.fillna(0.0)
            # 24h агрегированный imbalance (без чувствительности к нулевым часам)
            long_24h = self._rolling_onchain_raw(long_f, df, 24, "sum")
            short_24h = self._rolling_onchain_raw(short_f, df, 24, "sum")
            total_24h = (long_24h + short_24h).replace(0, np.nan)
            df["liq_imbalance_24h"] = (long_24h - short_24h) / total_24h

        if "liq_imbalance_1h" in df.columns:
            df["liq_imbalance_ma_6h"] = self._rolling_onchain(
                df, "liq_imbalance_1h", 6, "mean",
            )
            # Directional dominance flags (1h уровень)
            df["liq_long_dominance"] = (imb_1h > 0.50).astype(int)
            df["liq_short_dominance"] = (imb_1h < -0.50).astype(int)

        # 3. Velocity / acceleration
        if "liq_count_1h" in df.columns:
            cnt = count_1h.fillna(0.0)
            df["liq_velocity_1h"] = cnt.diff(1)
            df["liq_acceleration_1h"] = df["liq_velocity_1h"].diff(1)

        # 4. Whale markers
        if "liq_volume_usd_1h" in df.columns and "liq_count_1h" in df.columns:
            vol_f = vol_1h.fillna(0.0)
            cnt_f = count_1h.fillna(0.0)
            df["liq_avg_size_usd_1h"] = np.where(
                cnt_f > 0, vol_f / cnt_f.replace(0, np.nan), 0.0,
            )

        if (
            "liq_max_single_usd_1h" in df.columns
            and "liq_volume_usd_1h" in df.columns
        ):
            vol_safe = vol_1h.replace(0, np.nan)
            df["liq_whale_share_1h"] = (max_single / vol_safe).fillna(0.0)
            df["liq_whale_event_1h"] = (max_single.fillna(0.0) > 1_000_000).astype(int)

        # 5. Relative significance (liq vs рыночный объём, если есть `volume`)
        if "liq_volume_usd_1h" in df.columns and "volume" in df.columns:
            price = df.get("close_price", pd.Series(np.nan, index=df.index))
            market_usd = df["volume"] * price
            market_usd = market_usd.replace(0, np.nan)
            df["liq_to_market_volume_ratio"] = (
                vol_1h.fillna(0.0) / market_usd
            )

        # 6. Composite cascade risk score ∈ [0, 1]
        # Комбинация (все нормализованы в [0,1] через tanh):
        #   z-score volume (vs 7d)  — 0.35
        #   velocity (vs 24h mean)  — 0.25
        #   abs(imbalance_1h)       — 0.25
        #   whale_event_1h          — 0.15
        components = []
        if "liq_volume_z_score_7d" in df.columns:
            # z>0 → fuel; z<0 → спокойно. clip>=0 чтобы отрицательный z не
            # давал "негативный риск" (это же не safety, это calm — NaN/0 ok).
            z = df["liq_volume_z_score_7d"].clip(lower=0)
            components.append(("z", np.tanh(z / 2.0), 0.35))

        if "liq_velocity_1h" in df.columns:
            # Нормализуем velocity относительно 24h rolling std.
            vel_std = self._rolling_onchain(df, "liq_velocity_1h", 24, "std")
            vel_norm = df["liq_velocity_1h"].clip(lower=0) / vel_std.replace(0, np.nan)
            components.append(("vel", np.tanh(vel_norm.fillna(0.0) / 2.0), 0.25))

        if "liq_imbalance_1h" in df.columns:
            # Сильный перекос в любую сторону = directional cascade fuel.
            components.append(("imb", imb_1h.abs().fillna(0.0), 0.25))

        if "liq_whale_event_1h" in df.columns:
            components.append((
                "whale",
                df["liq_whale_event_1h"].astype(float),
                0.15,
            ))

        if components:
            weights = np.array([c[2] for c in components])
            weights = weights / weights.sum()
            stacked = pd.concat([c[1] for c in components], axis=1)
            df["liq_cascade_risk_score"] = (
                stacked.mul(weights, axis=1).sum(axis=1, skipna=True)
            ).clip(0.0, 1.0)
            df["liq_cascade_warning"] = (
                df["liq_cascade_risk_score"] > 0.50
            ).astype(int)
            df["liq_cascade_critical"] = (
                df["liq_cascade_risk_score"] > 0.75
            ).astype(int)

        # 7. Directional squeeze (after cascade score — он не зависит от squeeze)
        if (
            "liq_imbalance_1h" in df.columns
            and "liq_velocity_1h" in df.columns
        ):
            vel = df["liq_velocity_1h"].fillna(0.0)
            df["liq_long_squeeze_active"] = (
                (imb_1h > 0.50) & (vel > 0)
            ).astype(int)
            df["liq_short_squeeze_active"] = (
                (imb_1h < -0.50) & (vel > 0)
            ).astype(int)

        # Уборка временной колонки _filled (не должна уходить в X).
        df.drop(columns=["liq_volume_usd_1h_filled"], errors="ignore", inplace=True)

        return df

    def _rolling_onchain_raw(
        self,
        series: pd.Series,
        df: pd.DataFrame,
        window: int,
        agg: str,
    ) -> pd.Series:
        """
        Rolling-агрегация готовой Series (без чтения колонки по имени).
        Нужно когда промежуточный ряд (например fillna(0)) не лежит в df.
        """
        # Используем временную колонку, чтобы переиспользовать логику.
        tmp_name = "__rolling_tmp__"
        df[tmp_name] = series.values
        try:
            out = self._rolling_onchain(df, tmp_name, window, agg)
        finally:
            df.drop(columns=[tmp_name], errors="ignore", inplace=True)
        return out

    def create_orderbook_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        if df.empty:
            return df

        ob_cols = [c for c in df.columns if c.startswith("ob_")]
        if not ob_cols:
            return df

        # 1. Spread dynamics
        if "ob_spread_bps" in df.columns:
            sp = df["ob_spread_bps"]
            df["ob_spread_bps_ma_24h"] = self._rolling_onchain(
                df, "ob_spread_bps", 24, "mean",
            )
            sp_std = self._rolling_onchain(df, "ob_spread_bps", 24, "std")
            df["ob_spread_bps_z_score_24h"] = (
                (sp - df["ob_spread_bps_ma_24h"])
                / sp_std.replace(0, np.nan)
            )
            df["ob_spread_bps_high"] = (sp > 5.0).astype(int)

        # 2. Imbalance derivatives (делаем для top1/5/10 если есть)
        for level in (1, 5, 10):
            col = f"ob_imbalance_top{level}"
            if col not in df.columns:
                continue
            s = df[col]
            df[f"{col}_ma_6h"] = self._rolling_onchain(df, col, 6, "mean")
            df[f"{col}_velocity"] = s.diff(1)
            df[f"{col}_extreme_bid"] = (s > 0.30).astype(int)
            df[f"{col}_extreme_ask"] = (s < -0.30).astype(int)
            # Sign-flip в imbalance (полезно как microstructure event flag).
            prev = s.shift(1)
            df[f"{col}_sign_flip"] = (
                ((s > 0) & (prev < 0)) | ((s < 0) & (prev > 0))
            ).astype(int)

        # 3. Microprice bias
        if "ob_microprice_bias" in df.columns:
            mp = df["ob_microprice_bias"]
            df["ob_microprice_bias_ma_6h"] = self._rolling_onchain(
                df, "ob_microprice_bias", 6, "mean",
            )
            mp_mean = self._rolling_onchain(df, "ob_microprice_bias", 24, "mean")
            mp_std = self._rolling_onchain(df, "ob_microprice_bias", 24, "std")
            df["ob_microprice_bias_z_score_24h"] = (
                (mp - mp_mean) / mp_std.replace(0, np.nan)
            )

        # 4. Depth dynamics
        has_bid = "ob_total_bid_depth" in df.columns
        has_ask = "ob_total_ask_depth" in df.columns
        if has_bid and has_ask:
            bid_d = df["ob_total_bid_depth"].fillna(0.0)
            ask_d = df["ob_total_ask_depth"].fillna(0.0)
            total_d = bid_d + ask_d
            df["ob_total_depth"] = total_d
            df["ob_total_depth_change_1h"] = total_d.pct_change(
                1, fill_method=None,
            )
            df["ob_total_depth_change_24h"] = total_d.pct_change(
                24, fill_method=None,
            )
            # 6h rolling pct — "draining" если упало > 20% за 6 часов
            depth_change_6h = total_d.pct_change(6, fill_method=None)
            df["ob_depth_draining"] = (depth_change_6h < -0.20).astype(int)

            # 5. Depth imbalance total
            total_safe = total_d.replace(0, np.nan)
            df["ob_depth_imbalance_total"] = (
                (bid_d - ask_d) / total_safe
            )

        # 6. Wall detection (max_single vs avg level size, depth=50)
        DEPTH_LEVELS = 50.0
        WALL_MULT = 5.0
        if has_bid and "ob_max_single_bid" in df.columns:
            avg_bid_level = df["ob_total_bid_depth"] / DEPTH_LEVELS
            df["ob_wall_bid"] = (
                df["ob_max_single_bid"]
                > (avg_bid_level.replace(0, np.nan) * WALL_MULT)
            ).fillna(False).astype(int)
        if has_ask and "ob_max_single_ask" in df.columns:
            avg_ask_level = df["ob_total_ask_depth"] / DEPTH_LEVELS
            df["ob_wall_ask"] = (
                df["ob_max_single_ask"]
                > (avg_ask_level.replace(0, np.nan) * WALL_MULT)
            ).fillna(False).astype(int)

        # 7. Composite pressure score ∈ [-1, +1]
        # Веса из Delphi Alpha IC table: imbalance_top1 (IC 0.065) > microprice
        # (0.061) > imbalance_top5 (0.058) > imbalance_top10 (0.052).
        components = []
        if "ob_imbalance_top1" in df.columns:
            components.append(("imb1", df["ob_imbalance_top1"].clip(-1, 1), 0.30))
        if "ob_microprice_bias" in df.columns:
            # microprice_bias в долях цены, ×100 чтобы попасть в "ощущаемую" шкалу
            components.append((
                "mp",
                np.tanh(df["ob_microprice_bias"] * 100.0),
                0.28,
            ))
        if "ob_imbalance_top5" in df.columns:
            components.append(("imb5", df["ob_imbalance_top5"].clip(-1, 1), 0.22))
        if "ob_imbalance_top10" in df.columns:
            components.append(("imb10", df["ob_imbalance_top10"].clip(-1, 1), 0.12))
        if "ob_depth_imbalance_total" in df.columns:
            components.append((
                "depth_imb",
                df["ob_depth_imbalance_total"].clip(-1, 1),
                0.08,
            ))

        if components:
            weights = np.array([c[2] for c in components])
            weights = weights / weights.sum()
            stacked = pd.concat([c[1] for c in components], axis=1)
            df["ob_pressure_score"] = (
                stacked.mul(weights, axis=1).sum(axis=1, skipna=True)
            )
            df["ob_bullish_pressure"] = (
                df["ob_pressure_score"] > 0.30
            ).astype(int)
            df["ob_bearish_pressure"] = (
                df["ob_pressure_score"] < -0.30
            ).astype(int)

        return df

    def create_sentiment_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        if df.empty:
            return df

        sent_score_cols = [
            c for c in df.columns
            if c.startswith("sentiment_") and c.endswith("_score")
        ]
        has_news_count = "news_count_1h" in df.columns
        if not sent_score_cols and not has_news_count:
            return df

        # 1. Per-source derivatives
        # Веса для aggregate — из Фазы 2.1d плана. Неизвестным источникам
        # даём дефолт 0.15, чтобы они вносили вклад, но не доминировали.
        DEFAULT_WEIGHTS = {
            "finbert": 0.35,   # FinBERT NLP по headlines (Фаза 3.3) — высокое качество
            "news": 0.35,
            "lunarcrush": 0.25,
            "reddit": 0.20,
            "twitter": 0.20,
        }

        component_series = []
        component_weights = []
        sources_counted = []

        for score_col in sent_score_cols:
            # "sentiment_lunarcrush_score" → "lunarcrush"
            source = score_col[len("sentiment_"):-len("_score")]
            s = df[score_col]

            # 24h rolling z-score
            mean_24 = self._rolling_onchain(df, score_col, 24, "mean")
            std_24 = self._rolling_onchain(df, score_col, 24, "std")
            df[f"sentiment_{source}_z_score_24h"] = (
                (s - mean_24) / std_24.replace(0, np.nan)
            )

            # Velocity (6h momentum)
            df[f"sentiment_{source}_velocity_6h"] = s.diff(6)

            # Extreme flags (SentimentData.sentiment_score ∈ [-1, +1])
            df[f"sentiment_{source}_extreme_pos"] = (s > 0.60).astype(int)
            df[f"sentiment_{source}_extreme_neg"] = (s < -0.60).astype(int)

            # Для aggregate: берём исходный score (не z).
            w = DEFAULT_WEIGHTS.get(source, 0.15)
            component_series.append(s)
            component_weights.append(w)
            sources_counted.append(source)

        # 2. Aggregate sentiment (weighted среднее по НЕ-NaN sources)
        if component_series:
            stacked = pd.concat(component_series, axis=1)
            stacked.columns = sources_counted
            weights = np.array(component_weights, dtype=float)

            # Маска где значение не NaN (per-row, per-source)
            mask = stacked.notna().to_numpy().astype(float)
            weighted_sum = np.nansum(
                stacked.to_numpy() * weights[np.newaxis, :], axis=1
            )
            weight_sum = mask @ weights
            with np.errstate(invalid="ignore", divide="ignore"):
                aggregate = np.where(
                    weight_sum > 0,
                    weighted_sum / np.where(weight_sum > 0, weight_sum, 1.0),
                    np.nan,
                )
            df["sentiment_aggregate_score"] = aggregate
            df["sentiment_sources_count"] = stacked.notna().sum(axis=1).astype(int)

            # z-score 24h для aggregate (chunk-aware)
            agg_mean = self._rolling_onchain(df, "sentiment_aggregate_score", 24, "mean")
            agg_std = self._rolling_onchain(df, "sentiment_aggregate_score", 24, "std")
            df["sentiment_aggregate_z_score"] = (
                (df["sentiment_aggregate_score"] - agg_mean)
                / agg_std.replace(0, np.nan)
            )

        # 3. News volume features
        if has_news_count:
            nc = df["news_count_1h"].fillna(0.0)
            df["news_count_24h"] = self._rolling_onchain(
                df, "news_count_1h", 24, "sum",
            )
            df["news_count_24h_ma_7d"] = self._rolling_onchain(
                df, "news_count_24h", 7 * 24, "mean",
            )
            df["news_velocity_6h"] = nc.diff(6)

            # Spike: 24h count > 2× средняя за 7d
            ma = df["news_count_24h_ma_7d"].replace(0, np.nan)
            df["news_volume_spike"] = (
                (df["news_count_24h"] / ma) > 2.0
            ).astype(int)

        # 4. Price-sentiment divergence (только если есть aggregate и price)
        if (
            "sentiment_aggregate_score" in df.columns
            and "close_price" in df.columns
        ):
            price_chg_24 = df["close_price"].pct_change(24, fill_method=None)
            sent_chg_24 = df["sentiment_aggregate_score"].diff(24)
            # Расхождение: цена растёт, sentiment падает (или наоборот)
            df["sentiment_price_divergence_24h"] = (
                ((price_chg_24 > 0) & (sent_chg_24 < 0))
                | ((price_chg_24 < 0) & (sent_chg_24 > 0))
            ).astype(int)

        # 5. Composite regime
        if "sentiment_aggregate_score" in df.columns:
            agg = df["sentiment_aggregate_score"]
            divergence = df.get(
                "sentiment_price_divergence_24h",
                pd.Series(0, index=df.index),
            )
            df["sentiment_regime_bullish"] = (
                (agg > 0.30) & (divergence == 0)
            ).astype(int)
            df["sentiment_regime_bearish"] = (
                (agg < -0.30) & (divergence == 0)
            ).astype(int)

        return df

    def create_fracdiff_features(
        self,
        df: pd.DataFrame,
        features: Optional[list[str]] = None,
        orders_path: Optional[str] = None,
        default_d: Optional[float] = None,
    ) -> pd.DataFrame:
        """
        Phase 3.0 — Fractional Differentiation (FFD, AFML Ch. 5).

        Для каждой non-stationary колонки добавляет ``fracdiff_<col>``,
        сохраняющую long-term memory но проходящую ADF-тест. Не мутирует
        исходные колонки. По умолчанию обрабатывает канонический список
        из :data:`fractional_diff.DEFAULT_FRACDIFF_FEATURES`.

        Управление через окружение / strategy_config:
            * ``ENABLE_FRACTIONAL_DIFF=0`` → no-op (backward-compat).
            * ``FRACDIFF_ORDERS_PATH`` → JSON с per-feature
              сохранёнными d (заполняется в Фазе 3.6 bulk-tune).
            * ``FRACDIFF_DEFAULT_D`` → fallback d при отсутствии
              сохранённой записи (default 0.4 из AFML).

        Chunk-aware: groupby по (series, chunk_id), окна не пересекают
        границы — критично для нашего non-24/7 окружения.
        """
        import os as _os
        from crypto_analysis.ml_models.fractional_diff import (
            DEFAULT_D as _FRAC_DEFAULT_D,
            DEFAULT_FRACDIFF_FEATURES as _DEFAULT_FEATS,
            apply_fracdiff_to_df,
        )

        if df.empty:
            return df

        if _os.getenv("ENABLE_FRACTIONAL_DIFF", "1") in ("0", "false", "False"):
            return df

        feats = list(features) if features else list(_DEFAULT_FEATS)
        feats = [f for f in feats if f in df.columns]
        if not feats:
            return df

        orders_p = orders_path or _os.getenv("FRACDIFF_ORDERS_PATH", "").strip() or None
        try:
            d_default = (
                default_d
                if default_d is not None
                else float(_os.getenv("FRACDIFF_DEFAULT_D", _FRAC_DEFAULT_D))
            )
        except (TypeError, ValueError):
            d_default = _FRAC_DEFAULT_D

        return apply_fracdiff_to_df(
            df, features=feats, orders_path=orders_p, default_d=d_default,
        )

    def create_wavelet_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Phase 3.5.2 — causal wavelet multi-resolution фичи.

        Раскладывает trailing-окно лог-цены на energy по частотным полосам
        (тренд / mid-scale / шум) + вейвлет-энтропию + отклонение от
        денойзенного тренда. Look-ahead-safe (zero-pad справа, окно только из
        прошлого) и chunk-aware. ``ENABLE_WAVELET_FEATURES=0`` → no-op.
        """
        import os as _os
        from crypto_analysis.ml_models.wavelet_features import add_wavelet_features

        if df.empty:
            return df
        if _os.getenv("ENABLE_WAVELET_FEATURES", "1") in ("0", "false", "False"):
            return df
        return add_wavelet_features(df)

    def create_signature_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Phase 3.5.3 — depth-2 path-signature фичи (площадь Леви).

        Кодирует ФОРМУ траектории цены (кривизна, lead-lag цена↔объём) по
        trailing-окну. Чистый numpy, без iisignature. Look-ahead-safe и
        chunk-aware. ``ENABLE_SIGNATURE_FEATURES=0`` → no-op.
        """
        import os as _os
        from crypto_analysis.ml_models.signature_features import (
            add_signature_features,
        )

        if df.empty:
            return df
        if _os.getenv("ENABLE_SIGNATURE_FEATURES", "1") in ("0", "false", "False"):
            return df
        return add_signature_features(df)

    def create_ou_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Phase 3.5.4 — Ornstein-Uhlenbeck mean-reversion / half-life фичи.

        Rolling AR(1) даёт скорость возврата к среднему (θ), полупериод
        (half_life), теоретический MR z-score и флаг трендового/взрывного
        режима (φ≥1). Chunk-aware. ``ENABLE_OU_FEATURES=0`` → no-op.
        """
        import os as _os
        from crypto_analysis.ml_models.ou_features import add_ou_features

        if df.empty:
            return df
        if _os.getenv("ENABLE_OU_FEATURES", "1") in ("0", "false", "False"):
            return df
        return add_ou_features(df)

    def create_range_vol_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Phase 3.5.5 — range-based оценки волатильности (GK/RS/Parkinson).

        Используют весь бар O/H/L/C → в ~5-7× эффективнее close-to-close std.
        Look-ahead-safe (per-bar оценка + trailing rolling) и chunk-aware.
        ``ENABLE_RANGE_VOL_FEATURES=0`` → no-op.
        """
        import os as _os
        from crypto_analysis.ml_models.range_vol_features import (
            add_range_vol_features,
        )

        if df.empty:
            return df
        if _os.getenv("ENABLE_RANGE_VOL_FEATURES", "1") in ("0", "false", "False"):
            return df
        return add_range_vol_features(df)

    def create_complexity_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Phase 3.5.6 — complexity / long-memory фичи.

        Hurst (R/S) — персистентность (ортогонально OU = скорости возврата);
        Higuchi fractal dimension — изломанность траектории; permutation entropy
        — предсказуемость ряда доходностей. Look-ahead-safe (trailing-окно) и
        chunk-aware. ``ENABLE_COMPLEXITY_FEATURES=0`` → no-op.
        """
        import os as _os
        from crypto_analysis.ml_models.complexity_features import (
            add_complexity_features,
        )

        if df.empty:
            return df
        if _os.getenv("ENABLE_COMPLEXITY_FEATURES", "1") in ("0", "false", "False"):
            return df
        return add_complexity_features(df)

    def create_onchain_valuation_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Группа B3 — SSR + NVT/NVT-Signal поверх уже собираемых данных.

        SSR = BTC mcap (cross-asset) / stablecoin supply (DefiLlama); NVT =
        mcap / on-chain transfer value (CoinMetrics, defensive — no-op если
        TxTfrValAdjUSD пуст на free-tier). Chunk-aware z-score.
        ``ENABLE_ONCHAIN_VALUATION_FEATURES=0`` → no-op.
        """
        import os as _os
        from crypto_analysis.ml_models.onchain_valuation_features import (
            add_onchain_valuation_features,
        )

        if df.empty:
            return df
        if _os.getenv("ENABLE_ONCHAIN_VALUATION_FEATURES", "1") in (
            "0", "false", "False",
        ):
            return df
        return add_onchain_valuation_features(df)

    def create_coinbase_premium_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Группа A3 — Coinbase Premium derivative-фичи поверх cb_premium_bps.

        Прокси спроса институционалов США. Chunk-aware z-score/streak. No-op
        если cb_premium_bps нет (коллектор ещё копит).
        ``ENABLE_COINBASE_PREMIUM_FEATURES=0`` → no-op.
        """
        import os as _os
        from crypto_analysis.ml_models.coinbase_premium_features import (
            add_coinbase_premium_features,
        )

        if df.empty:
            return df
        if _os.getenv("ENABLE_COINBASE_PREMIUM_FEATURES", "1") in (
            "0", "false", "False",
        ):
            return df
        return add_coinbase_premium_features(df)

    def create_deribit_options_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Группа A4/C2 — Deribit options-implied фичи (DVOL/skew/VRP).

        VRP = implied (DVOL) − realized vol; forward-looking risk pricing.
        BTC/ETH только (SOL → NaN). Chunk-aware z-score. No-op если нет
        implied-колонок. ``ENABLE_DERIBIT_OPTIONS_FEATURES=0`` → no-op.
        """
        import os as _os
        from crypto_analysis.ml_models.deribit_options_features import (
            add_deribit_options_features,
        )

        if df.empty:
            return df
        if _os.getenv("ENABLE_DERIBIT_OPTIONS_FEATURES", "1") in (
            "0", "false", "False",
        ):
            return df
        return add_deribit_options_features(df)

    def create_ofi_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Группа A1 — Order Flow Imbalance (Cont–Kukanov).

        Depth-OFI (из ob_total_*_depth, сразу) + best-level Cont OFI (из
        новых best-size полей, после накопления). ПОТОК vs УРОВЕНЬ —
        ортогонально ob_pressure_score. ``ENABLE_OFI_FEATURES=0`` → no-op.
        """
        import os as _os
        from crypto_analysis.ml_models.ofi_features import add_ofi_features

        if df.empty:
            return df
        if _os.getenv("ENABLE_OFI_FEATURES", "1") in ("0", "false", "False"):
            return df
        return add_ofi_features(df)

    def create_miner_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Группа C1 — Bitcoin miner/network фичи (Hash Ribbons, difficulty,
        mempool). BTC-макро (раздаётся всем парам). Chunk-aware. No-op если
        нет miner_*. ``ENABLE_MINER_FEATURES=0`` → no-op.
        """
        import os as _os
        from crypto_analysis.ml_models.miner_features import add_miner_features

        if df.empty:
            return df
        if _os.getenv("ENABLE_MINER_FEATURES", "1") in ("0", "false", "False"):
            return df
        return add_miner_features(df)

    def create_perp_basis_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Группа B2 — perp basis + cross-venue funding term structure.

        basis_annualized / funding_dispersion / spreads из FundingRatePrecise
        (Bybit/Binance/OKX). Chunk-aware z-score. No-op если нет fp_*.
        ``ENABLE_PERP_BASIS_FEATURES=0`` → no-op.
        """
        import os as _os
        from crypto_analysis.ml_models.perp_basis_features import (
            add_perp_basis_features,
        )

        if df.empty:
            return df
        if _os.getenv("ENABLE_PERP_BASIS_FEATURES", "1") in (
            "0", "false", "False",
        ):
            return df
        return add_perp_basis_features(df)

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
        logger.debug("🔧 Начинаем Feature Engineering...")
        
        df = self.create_price_features(df)
        logger.debug("✅ Созданы ценовые признаки")
        
        df = self.create_moving_averages(df)
        logger.debug("✅ Созданы скользящие средние")
        
        df = self.create_volatility_features(df)
        logger.debug("✅ Созданы признаки волатильности")
        
        df = self.create_volume_features(df)
        logger.debug("✅ Созданы признаки объема (OBV, CVD и др.)")

        df = self.create_derivatives_features(df)
        logger.debug("✅ Созданы деривативные признаки (funding, OI, L/S)")

        df = self.create_funding_features(df)
        logger.debug("✅ Созданы funding-as-signal признаки (Фаза 2.2)")

        df = self.create_technical_indicators(df)
        logger.debug("✅ Созданы технические индикаторы")

        df = self.create_multitimeframe_features(df)
        logger.debug("✅ Созданы мульти-таймфрейм признаки (4h, 1d)")

        df = self.create_real_mtf_features(df)
        logger.debug("✅ Созданы real-MTF признаки (true 4h/1d OHLC + consensus, Фаза 3.1)")

        df = self.create_vwap_features(df)
        logger.debug("✅ Созданы VWAP признаки")

        df = self.create_mfi_features(df)
        logger.debug("✅ Созданы MFI признаки")

        df = self.create_candlestick_features(df)
        logger.debug("✅ Созданы свечные паттерны")
        
        df = self.create_regime_features(df)
        logger.debug("✅ Созданы режимные признаки")
        
        df = self.create_temporal_patterns(df)
        logger.debug("✅ Созданы временные паттерны")
        
        df = self.create_momentum_features(df)
        logger.debug("✅ Созданы моментные признаки")
        
        df = self.create_normalized_features(df)
        logger.debug("✅ Созданы нормализованные признаки")
        
        df = self.create_onchain_features(df)
        logger.debug("✅ Созданы on-chain признаки")

        df = self.create_cross_asset_features(df)
        logger.debug("✅ Созданы cross-asset признаки")

        df = self.create_onchain_valuation_features(df)
        logger.debug("✅ Созданы on-chain valuation признаки (SSR/NVT, Группа B3)")

        df = self.create_coinbase_premium_features(df)
        logger.debug("✅ Созданы Coinbase premium признаки (Группа A3)")

        df = self.create_deribit_options_features(df)
        logger.debug("✅ Созданы Deribit options-implied признаки (DVOL/skew/VRP, A4)")

        df = self.create_ofi_features(df)
        logger.debug("✅ Созданы OFI признаки (Cont–Kukanov, Группа A1)")

        df = self.create_miner_features(df)
        logger.debug("✅ Созданы miner/network признаки (Hash Ribbons, Группа C1)")

        df = self.create_perp_basis_features(df)
        logger.debug("✅ Созданы perp-basis / funding term structure признаки (Группа B2)")

        df = self.create_liquidation_features(df)
        logger.debug("✅ Созданы liquidation признаки")

        df = self.create_orderbook_features(df)
        logger.debug("✅ Созданы orderbook признаки")

        df = self.create_sentiment_features(df)
        logger.debug("✅ Созданы sentiment признаки")

        df = self.create_fracdiff_features(df)
        logger.debug("✅ Созданы fractional-diff признаки (Фаза 3.0)")

        df = self.create_wavelet_features(df)
        logger.debug("✅ Созданы wavelet multi-resolution признаки (Фаза 3.5.2)")

        df = self.create_signature_features(df)
        logger.debug("✅ Созданы path-signature признаки (Фаза 3.5.3)")

        df = self.create_ou_features(df)
        logger.debug("✅ Созданы OU mean-reversion признаки (Фаза 3.5.4)")

        df = self.create_range_vol_features(df)
        logger.debug("✅ Созданы range-based vol признаки (GK/RS/Parkinson, Фаза 3.5.5)")

        df = self.create_complexity_features(df)
        logger.debug("✅ Созданы complexity признаки (Hurst/Higuchi/perm-entropy, Фаза 3.5.6)")

        df = self.create_interaction_features(df)
        logger.debug("✅ Созданы базовые взаимодействующие признаки")
        
        df = self.create_advanced_interactions(df)
        logger.debug("✅ Созданы продвинутые взаимодействующие признаки")

        df = df.replace([np.inf, -np.inf], np.nan)

        numeric_columns = df.select_dtypes(include=[np.number]).columns
        for col in numeric_columns:
            if col not in ['date', 'target', 'trend_strength', 'market_regime']:
                df[col] = df[col].ffill().bfill()
        
        logger.info(f"🎯 Feature Engineering завершен. Создано {len(df.columns)} признаков")
        return df
