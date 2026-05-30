"""Feature Registry — единый источник истины о фичах (Фаза 3.5.1).

Зачем: перед дорогостоящим bulk-tune (Фаза 3.6) нужно железно убедиться, что
каждый блок фич, добавленный в Фазах 2.1a–e / 2.2 / 2.3 / 3.0 / 3.1 / 3.3,
реально доходит до обучающей матрицы и до live-пути.

Архитектурная заметка (отличие от первоначального плана):
  В коде НЕТ статических `TREE_FEATURES_TEMPLATE` / `LSTM_FEATURES_TEMPLATE`.
  `DataTransformer.fit` динамически берёт ВСЕ числовые колонки, которые выдал
  `FeatureEngineer.engineer_features`. Поэтому риск "забыли добавить в шаблон"
  отсутствует. Реальные точки потерь:
    1. Забыли вызвать `create_<block>_features` в `engineer_features()`.
    2. Внешний блок (liq/ob/onchain/sentiment/cross/funding) не сработал, потому
       что `build_unified_dataframe` не отдал его SOURCE-колонки.
    3. Live-путь (`make_predictions`) не вызывает `engineer_features` (был фикс
       Фазы 1.4 — проверяем, что не регрессировало).
    4. Warm-up: длинное окно (7d/30d/90d) на коротком датасете → фича almost-NaN.

Поэтому registry хранит для каждого блока: SOURCE-колонки (что должен отдать
`build_unified_dataframe`, чтобы блок сработал) и MANDATORY производные фичи
(что обязано появиться на выходе `engineer_features`).

Правило для будущих фаз: добавил `create_*_features` → добавь сюда SOURCE и
MANDATORY, прогони `manage.py audit_feature_coverage`.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    block: str
    phase: str
    mandatory: bool = True
    model_families: tuple = ("tree",)
    min_history_hours: int = 24
    added_at: str = ""


# SOURCE-колонки, которые `build_unified_dataframe` обязан отдать, чтобы блок
# отработал в `engineer_features`. Используются аудитом для синтетического входа.
BLOCK_SOURCE_COLUMNS: dict[str, list[str]] = {
    "base": [
        "date", "open_price", "high_price", "low_price", "close_price",
        "volume", "series",
    ],
    "derivatives": ["funding_rate", "open_interest", "long_ratio", "short_ratio"],
    "funding": ["funding_rate", "chunk_id"],
    "liquidation": [
        "liq_volume_usd_1h", "liq_count_1h", "liq_long_volume_usd_1h",
        "liq_short_volume_usd_1h", "liq_imbalance_1h", "liq_max_single_usd_1h",
    ],
    "orderbook": [
        "ob_spread_bps", "ob_imbalance_top1", "ob_imbalance_top5",
        "ob_imbalance_top10", "ob_microprice_bias",
    ],
    "onchain": [
        "onchain_FlowInExNtv", "onchain_FlowOutExNtv", "onchain_CapMVRVCur",
        "onchain_NUPL", "onchain_AdrActCnt",
    ],
    "sentiment": [
        "sentiment_finbert_score", "sentiment_news_score",
        "sentiment_lunarcrush_score", "news_count_1h",
    ],
    "cross_asset": [
        "cross_btc_dominance", "cross_eth_btc_ratio", "cross_vix_price",
        "fear_greed_index",
    ],
    # mtf / fracdiff / wavelet / signature / ou не требуют внешних
    # source-колонок (работают от OHLC(V)).
    "mtf": [],
    "fracdiff": [],
    "wavelet": [],
    "signature": [],
    "ou": [],
}


def _specs(block: str, phase: str, names: list[str], min_hist: int = 24,
           families: tuple = ("tree",)) -> dict[str, FeatureSpec]:
    return {
        n: FeatureSpec(name=n, block=block, phase=phase, mandatory=True,
                       model_families=families, min_history_hours=min_hist)
        for n in names
    }


FEATURE_REGISTRY: dict[str, FeatureSpec] = {}

# Phase 2.1a — liquidations (cascade / squeeze / whale)
FEATURE_REGISTRY.update(_specs("liquidation", "2.1a", [
    "liq_volume_usd_24h", "liq_volume_z_score_7d", "liq_volume_spike",
    "liq_imbalance_24h", "liq_imbalance_ma_6h", "liq_velocity_1h",
    "liq_cascade_risk_score", "liq_cascade_warning",
    "liq_long_squeeze_active", "liq_short_squeeze_active",
    "liq_whale_event_1h", "liq_whale_share_1h",
], min_hist=168))

# Phase 2.1b — orderbook microstructure
FEATURE_REGISTRY.update(_specs("orderbook", "2.1b", [
    "ob_spread_bps_ma_24h", "ob_spread_bps_z_score_24h", "ob_spread_bps_high",
    "ob_imbalance_top1_ma_6h", "ob_imbalance_top5_ma_6h",
    "ob_imbalance_top10_ma_6h", "ob_microprice_bias_z_score_24h",
    "ob_pressure_score", "ob_bullish_pressure", "ob_bearish_pressure",
], min_hist=24))

# Phase 2.1c — cross-asset (BTC dominance, ETH/BTC, VIX, regime)
FEATURE_REGISTRY.update(_specs("cross_asset", "2.1c", [
    "cross_btc_dominance_change_24h", "cross_btc_season", "cross_alt_season",
    "cross_eth_btc_ratio_change_24h", "cross_vix_z_score_30d",
    "cross_vix_high_fear", "cross_regime_score", "cross_regime_risk_on",
    "cross_regime_risk_off",
], min_hist=720))

# Phase 2.1d — sentiment aggregate + news volume
FEATURE_REGISTRY.update(_specs("sentiment", "2.1d", [
    "sentiment_aggregate_score", "sentiment_aggregate_z_score",
    "sentiment_sources_count", "sentiment_price_divergence_24h",
    "sentiment_regime_bullish", "sentiment_regime_bearish",
    "news_count_24h", "news_velocity_6h", "news_volume_spike",
], min_hist=24))

# Phase 3.3 — FinBERT-derived sentiment (источник sentiment_finbert_score)
FEATURE_REGISTRY.update(_specs("sentiment_finbert", "3.3", [
    "sentiment_finbert_z_score_24h", "sentiment_finbert_velocity_6h",
    "sentiment_finbert_extreme_pos", "sentiment_finbert_extreme_neg",
], min_hist=24))

# Phase 2.1e — on-chain (netflow, MVRV, NUPL, addresses)
FEATURE_REGISTRY.update(_specs("onchain", "2.1e", [
    "onchain_exchange_netflow_1d", "onchain_exchange_netflow_7d",
    "onchain_mvrv_z_score", "onchain_nupl_capitulation",
    "onchain_nupl_euphoria", "onchain_active_addresses_zscore",
    "onchain_accumulation_score", "onchain_regime_bullish",
    "onchain_regime_bearish",
], min_hist=720))

# Phase 2.2 — funding-as-signal + cost
FEATURE_REGISTRY.update(_specs("funding", "2.2", [
    "funding_rate_direction", "funding_rate_z_score_7d", "funding_rate_streak",
    "funding_expected_cost_24h", "funding_expected_cost_36h",
    "funding_crowding_long", "funding_crowding_short",
    "funding_payment_imminent", "funding_signal_score",
], min_hist=168))

# Phase 3.1 — real MTF (true 4h/1d OHLC + consensus)
FEATURE_REGISTRY.update(_specs("mtf", "3.1", [
    "mtf_4h_rsi", "mtf_4h_adx", "mtf_4h_trend_direction", "mtf_4h_bb_position",
    "mtf_1d_rsi", "mtf_1d_trend_direction", "mtf_alignment",
    "mtf_consensus_long", "mtf_consensus_short",
], min_hist=120))

# Phase 3.0 — fractional differentiation (stationary, memory-preserving)
FEATURE_REGISTRY.update(_specs("fracdiff", "3.0", [
    "fracdiff_close_price", "fracdiff_high_price", "fracdiff_low_price",
    "fracdiff_volume",
], min_hist=24))

# Phase 3.5.2 — causal wavelet multi-resolution (trend/noise energy, entropy)
FEATURE_REGISTRY.update(_specs("wavelet", "3.5.2", [
    "wav_lf_ratio", "wav_hf_ratio", "wav_energy_d2_ratio",
    "wav_energy_d3_ratio", "wav_entropy", "wav_trend_dev",
    "wav_trend_regime", "wav_noise_regime",
], min_hist=64))

# Phase 3.5.3 — depth-2 path signatures (Lévy area, curvature, lead-lag)
FEATURE_REGISTRY.update(_specs("signature", "3.5.3", [
    "sig_total_return", "sig_levy_price_time", "sig_levy_price_volume",
    "sig_path_length", "sig_curvature_sign",
], min_hist=24))

# Phase 3.5.4 — Ornstein-Uhlenbeck mean-reversion / half-life
FEATURE_REGISTRY.update(_specs("ou", "3.5.4", [
    "ou_phi", "ou_theta", "ou_half_life", "ou_zscore",
    "ou_equilibrium_dev", "ou_is_mean_reverting", "ou_is_trending",
], min_hist=72))


# ── Helpers ────────────────────────────────────────────────────────────

def mandatory_features() -> list[str]:
    return [n for n, s in FEATURE_REGISTRY.items() if s.mandatory]


def features_by_block() -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for name, spec in FEATURE_REGISTRY.items():
        out.setdefault(spec.block, []).append(name)
    return out


def all_source_columns() -> list[str]:
    seen: list[str] = []
    for cols in BLOCK_SOURCE_COLUMNS.values():
        for c in cols:
            if c not in seen:
                seen.append(c)
    return seen
