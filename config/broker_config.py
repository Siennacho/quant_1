"""
broker_config.py - 한국투자증권 모의투자(Paper Trading) 전용 설정

[교육/연구 목적]
  이 설정은 실거래가 아닌 모의투자 API 연동 검증용입니다.
  투자 추천·수익 보장을 목적으로 하지 않습니다.

[필수 환경변수]
  KIS_APP_KEY, KIS_APP_SECRET, KIS_ACCOUNT, KIS_ACCOUNT_PRODUCT_CODE
  KIS_IS_PAPER_TRADING=True  (False면 시스템이 즉시 중단됩니다)
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Tuple

from dotenv import load_dotenv

load_dotenv()


def _env_bool(name: str, default: bool = False) -> bool:
    """환경변수를 bool로 변환합니다."""
    raw = os.getenv(name, str(default)).strip().lower()
    return raw in ("true", "1", "yes", "on")


def _resolve_account() -> Tuple[str, str]:
    """
    계좌번호(CANO)와 상품코드(ACNT_PRDT_CD)를 반환합니다.

    KIS_ACCOUNT + KIS_ACCOUNT_PRODUCT_CODE 우선,
    없으면 KIS_ACCOUNT_NUMBER(8+2자리)에서 분리합니다.
    """
    account = os.getenv("KIS_ACCOUNT", "").strip()
    product = os.getenv("KIS_ACCOUNT_PRODUCT_CODE", "01").strip() or "01"

    if account:
        return account[:8], product

    legacy = os.getenv("KIS_ACCOUNT_NUMBER", "").strip()
    if len(legacy) >= 8:
        return legacy[:8], legacy[8:] if len(legacy) > 8 else product

    return "", product


@dataclass
class BrokerLiveConfig:
    """브로커·라이브 트레이딩 통합 설정."""

    # ── 인증 ──────────────────────────────────────────────
    app_key: str = field(default_factory=lambda: os.getenv("KIS_APP_KEY", ""))
    app_secret: str = field(default_factory=lambda: os.getenv("KIS_APP_SECRET", ""))
    account_no: str = field(default_factory=lambda: _resolve_account()[0])
    account_product_code: str = field(
        default_factory=lambda: _resolve_account()[1]
    )
    is_paper_trading: bool = field(
        default_factory=lambda: _env_bool("KIS_IS_PAPER_TRADING", True)
    )

    # ── API URL (모의투자 전용 강제) ─────────────────────
    base_url_paper: str = "https://openapivts.koreainvestment.com:29443"
    base_url_real: str = "https://openapi.koreainvestment.com:9443"

    # ── REST 요청 ─────────────────────────────────────────
    request_timeout_sec: float = 10.0
    max_retries: int = 3
    retry_backoff_sec: float = 1.0
    min_request_interval_sec: float = 0.25  # rate limit 완화

    # ── 주문 정책 (지정가만) ─────────────────────────────
    buy_limit_offset: float = 0.001   # best_ask × (1 + offset)
    sell_limit_offset: float = 0.001  # best_bid × (1 - offset)
    order_poll_interval_sec: float = 2.0
    order_poll_max_attempts: int = 15
    min_execution_delay_sec: float = 1.0
    max_execution_delay_sec: float = 3.0
    spread_fill_fail_threshold: float = 0.005  # 스프레드 0.5% 이상 시 미체결 가능성

    # ── 장 시간 (KST) ─────────────────────────────────────
    market_open_hour: int = 9
    market_open_minute: int = 0
    market_close_hour: int = 15
    market_close_minute: int = 20
    pre_market_prep_minute: int = 30  # 장 시작 30분 전 universe 로드

    # ── 안전장치 ──────────────────────────────────────────
    max_daily_orders: int = 50
    max_daily_loss_pct: float = 0.03   # 일일 -3% 손실 시 중단
    max_positions: int = 10
    max_position_size_pct: float = 0.10
    low_liquidity_turnover_won: float = 500_000_000.0

    # ── 스케줄러 ──────────────────────────────────────────
    signal_scan_interval_sec: int = 300   # 5분
    monitor_interval_sec: int = 60

    # ── 로그 경로 ─────────────────────────────────────────
    log_dir_signals: str = "logs/signals"
    log_dir_orders: str = "logs/orders"
    log_dir_fills: str = "logs/fills"
    log_dir_errors: str = "logs/errors"
    daily_report_path: str = "results/daily_paper_report.csv"

    @property
    def base_url(self) -> str:
        """모의투자 URL만 사용합니다 (실전 URL은 safety에서 차단)."""
        return self.base_url_paper if self.is_paper_trading else self.base_url_real

    def validate_paper_only(self) -> None:
        """
        실거래 방지 검증. 조건 불충족 시 SystemExit.

        Raises:
            SystemExit: 모의투자가 아니거나 실전 URL 사용 시
        """
        if not self.is_paper_trading:
            raise SystemExit(
                "[SAFETY] KIS_IS_PAPER_TRADING=False 입니다. "
                "이 시스템은 모의투자 전용이며 실행을 중단합니다."
            )

        if self.base_url != self.base_url_paper:
            raise SystemExit(
                "[SAFETY] 실전 API URL이 감지되었습니다. 실행을 중단합니다."
            )

        if not self.app_key or not self.app_secret:
            raise SystemExit(
                "[SAFETY] KIS_APP_KEY / KIS_APP_SECRET이 설정되지 않았습니다."
            )

        if not self.account_no:
            raise SystemExit(
                "[SAFETY] KIS_ACCOUNT 또는 KIS_ACCOUNT_NUMBER가 필요합니다."
            )


broker_config = BrokerLiveConfig()
