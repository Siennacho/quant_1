"""
safety.py - Paper-trading safety guards / 모의투자 안전장치

Blocks live trading, enforces daily limits, panic_sell_all, etc.
실거래 방지, 일일 한도, panic_sell_all 등을 적용합니다.
"""

from __future__ import annotations

import logging
import sys
from datetime import datetime
from typing import Any, Dict, List, Optional

from broker.account_manager import AccountManager
from broker.order_manager import OrderManager
from config.broker_config import BrokerLiveConfig, broker_config

logger = logging.getLogger(__name__)


class SafetyGuard:
    """Paper-trading safety rules (mock only) / 모의투자 전용 안전 규칙."""

    def __init__(
        self,
        cfg: Optional[BrokerLiveConfig] = None,
        account: Optional[AccountManager] = None,
        orders: Optional[OrderManager] = None,
    ):
        """
        Args / 인자:
            cfg: Broker settings / 브로커 설정
            account: Account manager / 계좌 관리자
            orders: Order manager / 주문 관리자
        """
        self.cfg = cfg or broker_config
        self.account = account or AccountManager(cfg=self.cfg)
        self.orders = orders or OrderManager(cfg=self.cfg)
        self.daily_order_count: int = 0
        self._halted: bool = False
        self._halt_reason: str = ""

    def enforce_startup(self) -> None:
        """
        Validate paper-only mode at startup; exit process on failure.
        시작 시 paper-only 검증. 실패 시 프로세스 종료.

        Raises / 예외:
            SystemExit: Safety conditions not met / 안전 조건 불충족
        """
        self.cfg.validate_paper_only()
        logger.info(
            "[SAFETY] 모의투자 전용 모드 확인됨. 계좌=%s-%s",
            self.cfg.account_no,
            self.cfg.account_product_code,
        )

    def is_market_hours(self, now: Optional[datetime] = None) -> bool:
        """Whether within market hours (09:00~15:20 KST) / 장중(09:00~15:20 KST) 여부."""
        now = now or datetime.now()
        open_min = self.cfg.market_open_hour * 60 + self.cfg.market_open_minute
        close_min = self.cfg.market_close_hour * 60 + self.cfg.market_close_minute
        cur = now.hour * 60 + now.minute
        # Exclude weekends / 주말 제외
        if now.weekday() >= 5:
            return False
        return open_min <= cur <= close_min

    def can_place_order(self, balance: Optional[Dict[str, Any]] = None) -> tuple[bool, str]:
        """
        Check whether an order may be placed / 주문 가능 여부 검사.

        Returns / 반환값:
            (allowed, reason) / (허용 여부, 사유)
        """
        if self._halted:
            return False, f"halted: {self._halt_reason}"

        if not self.is_market_hours():
            return False, "outside market hours"

        if self.daily_order_count >= self.cfg.max_daily_orders:
            return False, f"daily order limit ({self.cfg.max_daily_orders})"

        bal = balance or self.account.refresh()
        if self.account.position_count(bal) >= self.cfg.max_positions:
            return False, f"max positions ({self.cfg.max_positions})"

        intraday = self.account.get_intraday_return(bal)
        if intraday <= -self.cfg.max_daily_loss_pct:
            self.halt(f"daily loss limit ({intraday:.2%})")
            return False, self._halt_reason

        return True, "ok"

    def record_order(self) -> None:
        """Increment daily order count by one / 주문 1건 카운트."""
        self.daily_order_count += 1

    def halt(self, reason: str) -> None:
        """Halt the system / 시스템 일시 중단."""
        self._halted = True
        self._halt_reason = reason
        logger.error("[SAFETY HALT] %s", reason)

    def panic_sell_all(self) -> List[str]:
        """
        Emergency full liquidation (paper trading) / 긴급 전량 매도 (모의투자).

        Returns / 반환값:
            List of submitted order internal_ids / 제출된 주문 internal_id 목록
        """
        logger.warning("[PANIC] 전량 매도 시작 (모의투자)")
        balance = self.account.refresh()
        submitted: List[str] = []

        for pos in balance.get("positions", []):
            ticker = pos["ticker"]
            qty = pos["qty"]
            if qty <= 0:
                continue
            ok, tracked, msg = self.orders.submit_limit_order(ticker, "SELL", qty)
            if ok and tracked:
                submitted.append(tracked.internal_id)
                self.record_order()
                logger.warning("[PANIC] %s %d주 매도 주문: %s", ticker, qty, msg)
            else:
                logger.error("[PANIC] %s 매도 실패: %s", ticker, msg)

        return submitted

    @property
    def is_halted(self) -> bool:
        """Whether the system is halted / 중단 상태."""
        return self._halted
