"""
logger_utils.py - JSON/CSV logging for signals, orders, fills, errors / signals/orders/fills/errors JSON·CSV 로깅
"""

from __future__ import annotations

import csv
import json
import os
from datetime import datetime
from typing import Any, Dict, List, Optional

from config.broker_config import BrokerLiveConfig, broker_config


def _today() -> str:
    """Return today's date as YYYYMMDD / 오늘 날짜를 YYYYMMDD 형식으로 반환."""
    return datetime.now().strftime("%Y%m%d")


def _ensure_dir(path: str) -> None:
    """Create directory if missing / 디렉터리가 없으면 생성."""
    os.makedirs(path, exist_ok=True)


class _BaseLogger:
    """Shared JSONL + CSV append logger / 공통 JSONL + CSV append 로거."""

    def __init__(self, cfg: BrokerLiveConfig, subdir: str, csv_fields: List[str]):
        """Initialize base logger / 기본 로거 초기화."""
        self.cfg = cfg
        self.subdir = subdir
        self.csv_fields = csv_fields

    def _paths(self) -> tuple[str, str]:
        """Return today's JSONL and CSV paths / 오늘 JSONL·CSV 경로 반환."""
        base = getattr(self.cfg, f"log_dir_{self.subdir}", f"logs/{self.subdir}")
        _ensure_dir(base)
        day = _today()
        return (
            os.path.join(base, f"{day}.jsonl"),
            os.path.join(base, f"{day}.csv"),
        )

    def log(self, record: Dict[str, Any]) -> None:
        """Append record to JSONL and CSV / 레코드를 JSONL 및 CSV에 append."""
        record = {"timestamp": datetime.now().isoformat(), **record}
        json_path, csv_path = self._paths()

        with open(json_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

        write_header = not os.path.exists(csv_path)
        with open(csv_path, "a", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=["timestamp"] + self.csv_fields,
                extrasaction="ignore",
            )
            if write_header:
                writer.writeheader()
            writer.writerow(record)


class SignalLogger(_BaseLogger):
    """Signal log / 시그널 로그."""

    def __init__(self, cfg: Optional[BrokerLiveConfig] = None):
        """Initialize signal logger / 시그널 로거 초기화."""
        super().__init__(
            cfg or broker_config,
            "signals",
            ["ticker", "signal_type", "score", "regime", "price", "reason"],
        )


class OrderLogger(_BaseLogger):
    """Order log / 주문 로그."""

    def __init__(self, cfg: Optional[BrokerLiveConfig] = None):
        """Initialize order logger / 주문 로거 초기화."""
        super().__init__(
            cfg or broker_config,
            "orders",
            [
                "order_id",
                "broker_order_no",
                "ticker",
                "order_type",
                "side",
                "quantity",
                "requested_price",
                "submitted_time",
            ],
        )


class FillLogger(_BaseLogger):
    """Fill log / 체결 로그."""

    def __init__(self, cfg: Optional[BrokerLiveConfig] = None):
        """Initialize fill logger / 체결 로거 초기화."""
        super().__init__(
            cfg or broker_config,
            "fills",
            [
                "order_id",
                "broker_order_no",
                "ticker",
                "side",
                "fill_price",
                "fill_quantity",
                "slippage",
                "latency_ms",
                "status",
            ],
        )


class ErrorLogger(_BaseLogger):
    """Error log / 오류 로그."""

    def __init__(self, cfg: Optional[BrokerLiveConfig] = None):
        """Initialize error logger / 오류 로거 초기화."""
        super().__init__(
            cfg or broker_config,
            "errors",
            ["error_type", "attempt", "path", "message", "error"],
        )

    def log(self, error_type: str, details: Dict[str, Any]) -> None:
        """Record error type and details / 오류 유형과 상세 정보 기록."""
        super().log({"error_type": error_type, **details})


def read_today_records(subdir: str, cfg: Optional[BrokerLiveConfig] = None) -> List[Dict]:
    """Read today's JSONL records (for reports) / 오늘 JSONL 레코드 읽기 (리포트용)."""
    bcfg = cfg or broker_config
    base = getattr(bcfg, f"log_dir_{subdir}", f"logs/{subdir}")
    path = os.path.join(base, f"{_today()}.jsonl")
    if not os.path.exists(path):
        return []
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records
