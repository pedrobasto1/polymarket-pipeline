"""
Central configuration for all Polymarket API endpoints and pipeline settings.
"""
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class APIConfig:
    """Base URLs for all Polymarket APIs."""
    GAMMA_BASE: str = "https://gamma-api.polymarket.com"
    CLOB_BASE: str = "https://clob.polymarket.com"
    DATA_BASE: str = "https://data-api.polymarket.com"
    WS_CLOB: str = "wss://ws-subscriptions-clob.polymarket.com/ws"
    WS_RTDS: str = "wss://ws-live-data.polymarket.com"

    # Rate limiting (requests per second)
    GAMMA_RPS: float = 10.0
    CLOB_RPS: float = 5.0
    DATA_RPS: float = 5.0

    # Pagination
    DEFAULT_PAGE_SIZE: int = 100
    MAX_PAGE_SIZE: int = 500

    # Timeouts
    REQUEST_TIMEOUT: float = 30.0
    WS_PING_INTERVAL: float = 25.0

    # Retries
    MAX_RETRIES: int = 3
    RETRY_BACKOFF: float = 1.0


@dataclass
class StorageConfig:
    """Storage paths and settings."""
    BASE_DIR: Path = field(default_factory=lambda: Path("data"))
    RAW_DIR: Path = field(default_factory=lambda: Path("data/raw"))
    PROCESSED_DIR: Path = field(default_factory=lambda: Path("data/processed"))
    MODELS_DIR: Path = field(default_factory=lambda: Path("models"))
    DB_PATH: Path = field(default_factory=lambda: Path("data/polymarket.db"))

    def ensure_dirs(self):
        for d in [self.BASE_DIR, self.RAW_DIR, self.PROCESSED_DIR, self.MODELS_DIR]:
            d.mkdir(parents=True, exist_ok=True)


@dataclass
class ModelConfig:
    """ML model hyperparameters."""
    TEST_SPLIT: float = 0.2
    RANDOM_STATE: int = 42
    CV_FOLDS: int = 5

    # XGBoost defaults
    XGB_MAX_DEPTH: int = 6
    XGB_LEARNING_RATE: float = 0.1
    XGB_N_ESTIMATORS: int = 300
    XGB_MIN_CHILD_WEIGHT: int = 3

    # LightGBM defaults
    LGB_NUM_LEAVES: int = 31
    LGB_LEARNING_RATE: float = 0.05
    LGB_N_ESTIMATORS: int = 500


# Singleton instances
api_config = APIConfig()
storage_config = StorageConfig()
model_config = ModelConfig()
