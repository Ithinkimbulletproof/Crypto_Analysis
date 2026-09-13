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
        "date",
        "open_price",
        "high_price",
        "low_price",
        "close_price",
        "volume",
        "series",
    ],
    "derivatives": ["funding_rate", "open_interest", "long_ratio", "short_ratio"],
    "funding": ["funding_rate", "chunk_id"],
    "liquidation": [
        "liq_volume_usd_1h",
        "liq_count_1h",
        "liq_long_volume_usd_1h",
        "liq_short_volume_usd_1h",
        "liq_imbalance_1h",
        "liq_max_single_usd_1h",
    ],
    "orderbook": [
        "ob_spread_bps",
        "ob_imbalance_top1",
        "ob_imbalance_top5",
        "ob_imbalance_top10",
        "ob_microprice_bias",
    ],
    "onchain": [
        "onchain_FlowInExNtv",
        "onchain_FlowOutExNtv",
        "onchain_CapMVRVCur",
        "onchain_NUPL",
        "onchain_AdrActCnt",
    ],
    "sentiment": [
        "sentiment_finbert_score",
        "sentiment_news_score",
        "sentiment_lunarcrush_score",
        "news_count_1h",
    ],
    "cross_asset": [
        "cross_btc_dominance",
        "cross_eth_btc_ratio",
        "cross_vix_price",
        "fear_greed_index",
    ],
    # B3 (16.06.2026): SSR из cross-asset mcap + DefiLlama стейблов; NVT из
    # CoinMetrics mcap + transfer value (последний может быть пуст на free-tier).
    "onchain_valuation": [
        "cross_total_crypto_mcap",
        "cross_btc_dominance",
        "onchain_stablecoin_mcap_total_usd",
        "onchain_CapMrktCurUSD",
        "onchain_TxTfrValAdjUSD",
    ],
    # A3 (16.06.2026): Coinbase premium (source — get_coinbase_premium_df).
    "coinbase_premium": ["cb_premium_bps"],
    # A4/C2 (16.06.2026): Deribit options-implied (source — get_deribit_options_df).
    "deribit_options": ["dvol", "skew_25d", "put_call_oi_ratio"],
    # A1 (16.06.2026): OFI. Depth-уровень из уже собираемых total-depth;
    # best-уровень — из новых best-size полей (data-pending).
    "orderbook_ofi": [
        "ob_total_bid_depth",
        "ob_total_ask_depth",
        "ob_best_bid_price",
        "ob_best_bid_size",
        "ob_best_ask_price",
        "ob_best_ask_size",
    ],
    # C1 (16.06.2026): miner/network (GLOBAL). hashrate/difficulty mandatory,
    # mempool/fees optional (live-only).
    "miner": [
        "miner_hashrate",
        "miner_difficulty",
        "miner_mempool_vbytes",
        "miner_fee_fastest",
    ],
    # B2 (16.06.2026): perp basis / funding term structure (source —
    # get_funding_precise_df). basis/dispersion mandatory, spreads optional.
    "perp_basis": [
        "fp_funding_bybit",
        "fp_funding_binance",
        "fp_funding_okx",
        "fp_mark_price",
        "fp_predicted_bybit",
    ],
    # mtf / fracdiff / wavelet / signature / ou / range_vol / complexity
    # не требуют внешних source-колонок (работают от OHLC(V)).
    "mtf": [],
    "fracdiff": [],
    "wavelet": [],
    "signature": [],
    "ou": [],
    "range_vol": [],
    "complexity": [],
}


def _specs(
    block: str, phase: str, names: list[str], min_hist: int = 24, families: tuple = ("tree",)
) -> dict[str, FeatureSpec]:
    return {
        n: FeatureSpec(
            name=n,
            block=block,
            phase=phase,
            mandatory=True,
            model_families=families,
            min_history_hours=min_hist,
        )
        for n in names
    }


FEATURE_REGISTRY: dict[str, FeatureSpec] = {}

# Phase 2.1a — liquidations (cascade / squeeze / whale)
FEATURE_REGISTRY.update(
    _specs(
        "liquidation",
        "2.1a",
        [
            "liq_volume_usd_24h",
            "liq_volume_z_score_7d",
            "liq_volume_spike",
            "liq_imbalance_24h",
            "liq_imbalance_ma_6h",
            "liq_velocity_1h",
            "liq_cascade_risk_score",
            "liq_cascade_warning",
            "liq_long_squeeze_active",
            "liq_short_squeeze_active",
            "liq_whale_event_1h",
            "liq_whale_share_1h",
        ],
        min_hist=168,
    )
)

# Phase 2.1b — orderbook microstructure
FEATURE_REGISTRY.update(
    _specs(
        "orderbook",
        "2.1b",
        [
            "ob_spread_bps_ma_24h",
            "ob_spread_bps_z_score_24h",
            "ob_spread_bps_high",
            "ob_imbalance_top1_ma_6h",
            "ob_imbalance_top5_ma_6h",
            "ob_imbalance_top10_ma_6h",
            "ob_microprice_bias_z_score_24h",
            "ob_pressure_score",
            "ob_bullish_pressure",
            "ob_bearish_pressure",
        ],
        min_hist=24,
    )
)

# Phase 2.1c — cross-asset (BTC dominance, ETH/BTC, VIX, regime)
FEATURE_REGISTRY.update(
    _specs(
        "cross_asset",
        "2.1c",
        [
            "cross_btc_dominance_change_24h",
            "cross_btc_season",
            "cross_alt_season",
            "cross_eth_btc_ratio_change_24h",
            "cross_vix_z_score_30d",
            "cross_vix_high_fear",
            "cross_regime_score",
            "cross_regime_risk_on",
            "cross_regime_risk_off",
        ],
        min_hist=720,
    )
)

# Phase 2.1d — sentiment aggregate + news volume
FEATURE_REGISTRY.update(
    _specs(
        "sentiment",
        "2.1d",
        [
            "sentiment_aggregate_score",
            "sentiment_aggregate_z_score",
            "sentiment_sources_count",
            "sentiment_price_divergence_24h",
            "sentiment_regime_bullish",
            "sentiment_regime_bearish",
            "news_count_24h",
            "news_velocity_6h",
            "news_volume_spike",
        ],
        min_hist=24,
    )
)

# Phase 3.3 — FinBERT-derived sentiment (источник sentiment_finbert_score)
FEATURE_REGISTRY.update(
    _specs(
        "sentiment_finbert",
        "3.3",
        [
            "sentiment_finbert_z_score_24h",
            "sentiment_finbert_velocity_6h",
            "sentiment_finbert_extreme_pos",
            "sentiment_finbert_extreme_neg",
        ],
        min_hist=24,
    )
)

# Phase 2.1e — on-chain (netflow, MVRV, NUPL, addresses)
FEATURE_REGISTRY.update(
    _specs(
        "onchain",
        "2.1e",
        [
            "onchain_exchange_netflow_1d",
            "onchain_exchange_netflow_7d",
            "onchain_mvrv_z_score",
            "onchain_nupl_capitulation",
            "onchain_nupl_euphoria",
            "onchain_active_addresses_zscore",
            "onchain_accumulation_score",
            "onchain_regime_bullish",
            "onchain_regime_bearish",
        ],
        min_hist=720,
    )
)

# Phase 2.2 — funding-as-signal + cost
FEATURE_REGISTRY.update(
    _specs(
        "funding",
        "2.2",
        [
            "funding_rate_direction",
            "funding_rate_z_score_7d",
            "funding_rate_streak",
            "funding_expected_cost_24h",
            "funding_expected_cost_36h",
            "funding_crowding_long",
            "funding_crowding_short",
            "funding_payment_imminent",
            "funding_signal_score",
        ],
        min_hist=168,
    )
)

# Phase 3.1 — real MTF (true 4h/1d OHLC + consensus)
FEATURE_REGISTRY.update(
    _specs(
        "mtf",
        "3.1",
        [
            "mtf_4h_rsi",
            "mtf_4h_adx",
            "mtf_4h_trend_direction",
            "mtf_4h_bb_position",
            "mtf_1d_rsi",
            "mtf_1d_trend_direction",
            "mtf_alignment",
            "mtf_consensus_long",
            "mtf_consensus_short",
        ],
        min_hist=120,
    )
)

# Phase 3.0 — fractional differentiation (stationary, memory-preserving)
FEATURE_REGISTRY.update(
    _specs(
        "fracdiff",
        "3.0",
        [
            "fracdiff_close_price",
            "fracdiff_high_price",
            "fracdiff_low_price",
            "fracdiff_volume",
        ],
        min_hist=24,
    )
)

# Phase 3.5.2 — causal wavelet multi-resolution (trend/noise energy, entropy)
FEATURE_REGISTRY.update(
    _specs(
        "wavelet",
        "3.5.2",
        [
            "wav_lf_ratio",
            "wav_hf_ratio",
            "wav_energy_d2_ratio",
            "wav_energy_d3_ratio",
            "wav_entropy",
            "wav_trend_dev",
            "wav_trend_regime",
            "wav_noise_regime",
        ],
        min_hist=64,
    )
)

# Phase 3.5.3 — depth-2 path signatures (Lévy area, curvature, lead-lag)
FEATURE_REGISTRY.update(
    _specs(
        "signature",
        "3.5.3",
        [
            "sig_total_return",
            "sig_levy_price_time",
            "sig_levy_price_volume",
            "sig_path_length",
            "sig_curvature_sign",
        ],
        min_hist=24,
    )
)

# Phase 3.5.4 — Ornstein-Uhlenbeck mean-reversion / half-life
FEATURE_REGISTRY.update(
    _specs(
        "ou",
        "3.5.4",
        [
            "ou_phi",
            "ou_theta",
            "ou_half_life",
            "ou_zscore",
            "ou_equilibrium_dev",
            "ou_is_mean_reverting",
            "ou_is_trending",
        ],
        min_hist=72,
    )
)

# Phase 3.5.5 — range-based volatility (Garman-Klass / Rogers-Satchell / Parkinson)
FEATURE_REGISTRY.update(
    _specs(
        "range_vol",
        "3.5.5",
        [
            "rv_parkinson",
            "rv_garman_klass",
            "rv_rogers_satchell",
            "rv_gk_to_close_ratio",
            "rv_vol_of_vol",
        ],
        min_hist=24,
    )
)

# Phase 3.5.6 — complexity / long-memory (Hurst / Higuchi FD / permutation entropy)
FEATURE_REGISTRY.update(
    _specs(
        "complexity",
        "3.5.6",
        [
            "hurst_rs",
            "higuchi_fd",
            "perm_entropy",
            "hurst_regime",
        ],
        min_hist=128,
    )
)

# B3 (16.06.2026) — on-chain valuation. SSR обязателен (входы подтверждены);
# NVT необязателен (TxTfrValAdjUSD может быть Pro-gated/пустым на free-tier).
FEATURE_REGISTRY.update(
    _specs(
        "onchain_valuation",
        "2.1e-B3",
        [
            "ssr",
            "ssr_zscore",
            "ssr_change_7d",
        ],
        min_hist=720,
    )
)
for _nvt_feat in ("nvt", "nvt_signal", "nvt_zscore"):
    FEATURE_REGISTRY[_nvt_feat] = FeatureSpec(
        name=_nvt_feat,
        block="onchain_valuation",
        phase="2.1e-B3",
        mandatory=False,
        min_history_hours=720,
    )

# A3 (16.06.2026) — Coinbase Premium derivatives. Источник cb_premium_bps
# НЕ бэкфиллится → на реальных данных появится после старта коллектора;
# audit проверяет ПРОВОДКУ на синтетике (cb_premium_bps в build_audit_sample).
FEATURE_REGISTRY.update(
    _specs(
        "coinbase_premium",
        "2.1c-A3",
        [
            "cb_premium_ma_4h",
            "cb_premium_ma_24h",
            "cb_premium_zscore",
            "cb_premium_streak",
            "cb_premium_sign_flip",
        ],
        min_hist=168,
    )
)

# A4/C2 (16.06.2026) — Deribit options-implied. dvol бэкфиллится, skew/OI
# live-only → на реальных данных появятся после старта коллектора (BTC/ETH).
# audit проверяет проводку на синтетике (dvol/skew/pc в build_audit_sample).
FEATURE_REGISTRY.update(
    _specs(
        "deribit_options",
        "2.1f-A4",
        [
            "dvol_zscore",
            "dvol_change_24h",
            "vrp",
            "skew_25d_zscore",
            "pc_oi_ratio_zscore",
        ],
        min_hist=168,
    )
)

# A1 (16.06.2026) — OFI. Depth-уровень mandatory (источники уже собираются);
# best-level non-mandatory (новые best-size поля копятся с правки коллектора).
FEATURE_REGISTRY.update(
    _specs(
        "orderbook_ofi",
        "2.1b-A1",
        [
            "ofi_depth",
            "ofi_depth_norm",
            "ofi_depth_zscore",
            "ofi_depth_ma_6h",
            "ofi_sign_persistence",
        ],
        min_hist=24,
    )
)
for _ofi_best in ("ofi_best", "ofi_best_zscore"):
    FEATURE_REGISTRY[_ofi_best] = FeatureSpec(
        name=_ofi_best,
        block="orderbook_ofi",
        phase="2.1b-A1",
        mandatory=False,
        min_history_hours=24,
    )

# C1 (16.06.2026) — miner/network. Hash Ribbons + difficulty mandatory
# (бэкфиллятся); mempool/fee — optional (live-only).
FEATURE_REGISTRY.update(
    _specs(
        "miner",
        "2.1e-C1",
        [
            "hash_ribbon_ratio",
            "miner_capitulation",
            "miner_difficulty_change",
        ],
        min_hist=1440,
    )
)
for _miner_opt in ("mempool_congestion", "miner_fee_pressure"):
    FEATURE_REGISTRY[_miner_opt] = FeatureSpec(
        name=_miner_opt,
        block="miner",
        phase="2.1e-C1",
        mandatory=False,
        min_history_hours=168,
    )

# B2 (16.06.2026) — perp basis / funding term structure. basis/dispersion
# mandatory (есть bybit funding); spreads/surprise/mark-basis optional
# (зависят от binance/okx/predicted/mark, могут отсутствовать построчно).
FEATURE_REGISTRY.update(
    _specs(
        "perp_basis",
        "2.2-B2",
        [
            "basis_annualized",
            "basis_annualized_zscore",
            "funding_dispersion",
        ],
        min_hist=168,
    )
)
for _pb_opt in ("funding_spread_bin_by", "funding_predicted_surprise", "perp_mark_basis"):
    FEATURE_REGISTRY[_pb_opt] = FeatureSpec(
        name=_pb_opt,
        block="perp_basis",
        phase="2.2-B2",
        mandatory=False,
        min_history_hours=168,
    )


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
