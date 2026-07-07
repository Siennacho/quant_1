"""
config package — app config (config.py) + broker_config / app 설정 + broker_config 통합

Loads root config.py via importlib to avoid package name collision.
루트 config.py와 공존하기 위해 importlib로 로드합니다.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

from config.broker_config import BrokerLiveConfig, broker_config

# Load root config.py (avoid package name collision) / 루트 config.py 로드 (패키지명 충돌 회피)
_config_py = Path(__file__).resolve().parent.parent / "config.py"
_spec = importlib.util.spec_from_file_location("_app_config_py", _config_py)
_mod = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(_mod)

config = _mod.config
Config = _mod.Config
DataConfig = _mod.DataConfig
FeatureConfig = _mod.FeatureConfig
ScoringConfig = _mod.ScoringConfig
StrategyConfig = _mod.StrategyConfig
PortfolioConfig = _mod.PortfolioConfig
NotificationConfig = _mod.NotificationConfig
BrokerConfig = _mod.BrokerConfig

__all__ = [
    "config",
    "Config",
    "DataConfig",
    "FeatureConfig",
    "ScoringConfig",
    "StrategyConfig",
    "PortfolioConfig",
    "NotificationConfig",
    "BrokerConfig",
    "BrokerLiveConfig",
    "broker_config",
]
