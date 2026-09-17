"""
Application configuration using Pydantic Settings.

Configuration is loaded from environment variables and/or .env files.
Clinical parameters are loaded from YAML configuration files.
"""

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application
    app_name: str = "Stroke Decision Engine"
    app_version: str = "0.1.0"
    debug: bool = False
    environment: str = "development"

    # Server
    host: str = "0.0.0.0"
    port: int = 8000

    # Database
    database_url: str = "sqlite:///./stroke_engine.db"

    # Supabase
    supabase_url: str | None = None
    supabase_anon_key: str | None = None
    supabase_service_role_key: str | None = None
    supabase_jwt_secret: str | None = None

    # Paths
    data_dir: Path = Field(default=Path("data"))
    models_dir: Path = Field(default=Path("models"))
    configs_dir: Path = Field(default=Path("configs"))

    # ML Model settings
    lvo_model_path: Path = Field(default=Path("models/lvo_detector.onnx"))
    lvo_threshold: float = 0.5
    inference_device: str = "cpu"  # "cpu" or "cuda"

    # Clinical configuration
    clinical_config_path: Path = Field(
        default=Path("src/stroke_engine/configs/clinical_parameters.yaml")
    )

    # Logging
    log_level: str = "INFO"
    log_format: str = "json"  # "json" or "console"

    # Security
    secret_key: str = "change-me-in-production"
    api_key_enabled: bool = False
    api_key: str | None = Field(
        default=None,
        description="Expected X-API-Key header when api_key_enabled=True; else secret_key is used",
    )
    api_key_roles: dict[str, str] = Field(
        default_factory=dict,
        description="Map of API key → role for WebSocket API-key auth. Empty = no key accepted.",
    )

    # Auth / demo
    demo_mode: bool = False

    # CHW PIN
    chw_pin: str | None = Field(
        default=None,
        description="Expected X-CHW-PIN header for the CHW screen endpoint. Must be set via env.",
    )

    # CORS
    cors_origins: list[str] = Field(
        default_factory=list,
        description="Explicit CORS origin list. Wildcard used only when empty + debug.",
    )


class ClinicalConfig:
    """
    Clinical parameters loaded from YAML configuration.

    All values must have documented evidence sources.
    """

    def __init__(self, config_path: Path):
        self._config: dict[str, Any] = {}
        self._load_config(config_path)

    def _load_config(self, config_path: Path) -> None:
        """Load clinical configuration from YAML file."""
        if config_path.exists():
            with open(config_path) as f:
                self._config = yaml.safe_load(f) or {}
        else:
            # Use defaults if config file doesn't exist
            self._config = self._default_config()

    def _default_config(self) -> dict[str, Any]:
        """Default clinical configuration with evidence sources."""
        return {
            "tpa_eligibility": {
                "time_window_hours": {
                    "value": 4.5,
                    "source": "ECASS III Trial; AHA/ASA 2019 Guidelines",
                    "evidence_level": "Class I, Level B-R",
                },
                "sbp_max_mmhg": {
                    "value": 185,
                    "source": "AHA/ASA 2019 Guidelines, Table 8",
                    "evidence_level": "Class I, Level B-NR",
                },
                "dbp_max_mmhg": {
                    "value": 110,
                    "source": "AHA/ASA 2019 Guidelines, Table 8",
                    "evidence_level": "Class I, Level B-NR",
                },
                "inr_max": {
                    "value": 1.7,
                    "source": "AHA/ASA 2019 Guidelines, Table 8",
                    "evidence_level": "Class III: Harm, Level C-EO",
                },
                "platelet_min": {
                    "value": 100,
                    "source": "AHA/ASA 2019 Guidelines, Table 8",
                    "evidence_level": "Class III: Harm, Level C-EO",
                },
                "glucose_min_mmol": {
                    "value": 2.8,
                    "source": "AHA/ASA 2019 Guidelines, Table 8 (glucose >50 mg/dL)",
                    "evidence_level": "Class I, Level A",
                },
                "glucose_max_mmol": {
                    "value": 22.2,
                    "source": "AHA/ASA 2019 Guidelines (relative)",
                    "evidence_level": "Class IIb, Level C-LD",
                },
            },
            "evt_eligibility": {
                "time_window_hours_standard": {
                    "value": 6,
                    "source": "Original EVT trials (MR CLEAN, etc.)",
                    "evidence_level": "Class I, Level A",
                },
                "time_window_hours_extended": {
                    "value": 24,
                    "source": "DAWN, DEFUSE 3 Trials; AHA/ASA 2019 Guidelines",
                    "evidence_level": "Class I, Level A (6-16 h); Class IIa, Level B-R (16-24 h)",
                },
                "aspects_min": {
                    "value": 6,
                    "source": "AHA/ASA 2019 Guidelines (0-6 h criteria)",
                    "evidence_level": "Class I, Level A",
                },
                "nihss_min": {
                    "value": 6,
                    "source": "AHA/ASA 2019 Guidelines (0-6 h criteria)",
                    "evidence_level": "Class I, Level A",
                },
            },
            "risk_calculations": {
                "sich_base_rate": {
                    "value": 0.062,
                    "source": "Author's approximation; NINDS tPA Trial reported 6.4%",
                    "notes": "Symptomatic ICH rate with tPA",
                },
                "benefit_decay_half_life_minutes": {
                    "value": 90,
                    "source": "Modelling assumption informed by Emberson et al. Lancet 2014",
                    "notes": "Time to 50% benefit reduction for tPA",
                },
                "evt_benefit_loss_per_minute": {
                    "value": 0.01,
                    "source": "Modelling assumption; not reported by Saver et al. JAMA 2016",
                    "notes": "Assumed relative reduction per minute delay",
                },
            },
            "utility_weights": {
                "good_outcome": 1.0,
                "poor_outcome": 0.0,
                "sich_penalty": 0.5,
                "time_penalty_per_minute": 0.005,
            },
        }

    def get(self, key: str, default: Any = None) -> Any:
        """Get a configuration value by dot-notation key."""
        keys = key.split(".")
        value: Any = self._config
        for k in keys:
            if isinstance(value, dict):
                value = value.get(k)
            else:
                return default
            if value is None:
                return default
        return value

    def get_threshold(self, category: str, parameter: str) -> Any:
        """Get a clinical threshold value."""
        param_config = self.get(f"{category}.{parameter}")
        if isinstance(param_config, dict):
            return param_config.get("value")
        return param_config

    def get_evidence(self, category: str, parameter: str) -> dict[str, str]:
        """Get the evidence source for a parameter."""
        param_config = self.get(f"{category}.{parameter}")
        if isinstance(param_config, dict):
            return {
                "source": param_config.get("source", "Not documented"),
                "evidence_level": param_config.get("evidence_level", "Unknown"),
                "notes": param_config.get("notes", ""),
            }
        return {"source": "Not documented", "evidence_level": "Unknown", "notes": ""}


@lru_cache
def get_settings() -> Settings:
    """Get cached application settings."""
    return Settings()


@lru_cache
def get_clinical_config() -> ClinicalConfig:
    """Get cached clinical configuration."""
    settings = get_settings()
    return ClinicalConfig(settings.clinical_config_path)
