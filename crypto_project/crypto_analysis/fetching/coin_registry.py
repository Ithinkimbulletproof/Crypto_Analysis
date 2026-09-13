"""
Единый справочник монет: внешние идентификаторы одной монеты в одном месте.

Раньше таблица «символ → CoinGecko id» жила в трёх экземплярах с разным
форматом ключа и разным охватом (21/21/30 записей), а «символ → репозиторий»
— в четвёртом. Добавление новой пары требовало правок в нескольких файлах,
и забытая правка давала тихий пропуск данных именно по новой монете.

``traded=True`` — монета входит в торгуемый набор (settings.CRYPTOPAIRS) и
по ней собирается полная история цен/объёмов. Остальные нужны только как
macro-контекст в on-chain коллекторе.
"""

from __future__ import annotations

from crypto_analysis.symbols import to_base

QUOTE = "USDT"


COIN_META: dict[str, dict] = {
    "BTC": {"cg_id": "bitcoin", "github": ("bitcoin", "bitcoin"), "traded": True},
    "ETH": {"cg_id": "ethereum", "github": ("ethereum", "go-ethereum"), "traded": True},
    "TON": {"cg_id": "the-open-network", "github": ("ton-blockchain", "ton"), "traded": True},
    "JUP": {
        "cg_id": "jupiter-exchange-solana",
        "github": ("jup-ag", "jupiter-core"),
        "traded": True,
    },
    "BNB": {"cg_id": "binancecoin", "github": ("bnb-chain", "bsc"), "traded": True},
    "SOL": {"cg_id": "solana", "github": ("solana-labs", "solana"), "traded": True},
    "NEAR": {"cg_id": "near", "github": ("near", "nearcore"), "traded": True},
    "DOGE": {"cg_id": "dogecoin", "github": ("dogecoin", "dogecoin"), "traded": True},
    "SUI": {"cg_id": "sui", "github": ("MystenLabs", "sui"), "traded": True},
    "APT": {"cg_id": "aptos", "github": ("aptos-labs", "aptos-core"), "traded": True},
    "AVAX": {"cg_id": "avalanche-2", "github": ("ava-labs", "avalanchego"), "traded": True},
    "TIA": {"cg_id": "celestia", "github": ("celestiaorg", "celestia-app"), "traded": True},
    "SEI": {"cg_id": "sei-network", "github": ("sei-protocol", "sei-chain"), "traded": True},
    "XRP": {"cg_id": "ripple", "github": ("XRPLF", "rippled"), "traded": True},
    "ADA": {"cg_id": "cardano", "github": ("IntersectMBO", "cardano-node"), "traded": True},
    "DOT": {"cg_id": "polkadot", "github": ("paritytech", "polkadot-sdk"), "traded": True},
    "LINK": {"cg_id": "chainlink", "github": ("smartcontractkit", "chainlink"), "traded": True},
    "INJ": {
        "cg_id": "injective-protocol",
        "github": ("InjectiveLabs", "injective-core"),
        "traded": True,
    },
    "RUNE": {"cg_id": "thorchain", "github": ("thorchain", "thornode"), "traded": True},
    "ATOM": {"cg_id": "cosmos", "github": ("cosmos", "cosmos-sdk"), "traded": True},
    "UNI": {"cg_id": "uniswap", "github": ("Uniswap", "v3-core"), "traded": True},
    # Не торгуем, но держим для macro-контекста (dominance, supply, mcap).
    "ARB": {"cg_id": "arbitrum", "github": None, "traded": False},
    "OP": {"cg_id": "optimism", "github": None, "traded": False},
    "MATIC": {"cg_id": "matic-network", "github": None, "traded": False},
    "LTC": {"cg_id": "litecoin", "github": None, "traded": False},
    "BCH": {"cg_id": "bitcoin-cash", "github": None, "traded": False},
    "TRX": {"cg_id": "tron", "github": None, "traded": False},
    "FIL": {"cg_id": "filecoin", "github": None, "traded": False},
    "ICP": {"cg_id": "internet-computer", "github": None, "traded": False},
    "ETC": {"cg_id": "ethereum-classic", "github": None, "traded": False},
}


#: BASE → CoinGecko id по всем известным монетам (включая неторгуемые).
CG_ID_BY_BASE: dict[str, str] = {base: meta["cg_id"] for base, meta in COIN_META.items()}

#: BASE → CoinGecko id только по торгуемым монетам.
CG_ID_BY_TRADED_BASE: dict[str, str] = {
    base: meta["cg_id"] for base, meta in COIN_META.items() if meta["traded"]
}

#: 'BTC/USDT' → CoinGecko id (формат ключа торгуемых пар).
CG_ID_BY_PAIR: dict[str, str] = {
    f"{base}/{QUOTE}": cg_id for base, cg_id in CG_ID_BY_TRADED_BASE.items()
}

#: BASE → (owner, repo) главного публичного репозитория.
GITHUB_REPO_BY_BASE: dict[str, tuple[str, str]] = {
    base: meta["github"] for base, meta in COIN_META.items() if meta["github"]
}

#: CoinGecko id → BASE (обратный поиск при разборе ответов API).
BASE_BY_CG_ID: dict[str, str] = {cg_id: base for base, cg_id in CG_ID_BY_BASE.items()}


def cg_id(base: str) -> str | None:
    """CoinGecko id по BASE-символу ('BTC' → 'bitcoin')."""
    meta = COIN_META.get(base.upper())
    return meta["cg_id"] if meta else None


def cg_id_for_pair(pair: str) -> str | None:
    """CoinGecko id по паре ('BTC/USDT' → 'bitcoin')."""
    return cg_id(to_base(pair))


def base_by_cg_id(coin_id: str) -> str | None:
    """BASE-символ по CoinGecko id ('bitcoin' → 'BTC')."""
    return BASE_BY_CG_ID.get(coin_id)


def github_repo(base: str) -> tuple[str, str] | None:
    """(owner, repo) главного репозитория монеты."""
    meta = COIN_META.get(base.upper())
    return meta["github"] if meta else None
