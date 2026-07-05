"""
account_manager.py - 계좌·포지션 조회 및 손익 집계
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from broker.kis_client import KISClient
from config.broker_config import BrokerLiveConfig, broker_config

logger = logging.getLogger(__name__)


class AccountManager:
    """모의투자 계좌 상태 관리."""

    def __init__(
        self,
        client: Optional[KISClient] = None,
        cfg: Optional[BrokerLiveConfig] = None,
    ):
        """
        Args:
            client: KIS REST 클라이언트
            cfg: 브로커 설정
        """
        self.cfg = cfg or broker_config
        self.client = client or KISClient(self.cfg)
        self._day_start_equity: Optional[float] = None

    def refresh(self) -> Dict[str, Any]:
        """
        잔고·포지션 최신화.

        Returns:
            get_account_balance()와 동일 구조
        """
        balance = self.client.get_account_balance()
        if self._day_start_equity is None and balance.get("total", 0) > 0:
            self._day_start_equity = balance["total"]
        return balance

    def get_cash_ratio(self, balance: Optional[Dict[str, Any]] = None) -> float:
        """현금 비중 (0~1)."""
        bal = balance or self.refresh()
        total = bal.get("total", 0.0)
        cash = bal.get("cash", 0.0)
        return cash / total if total > 0 else 1.0

    def get_unrealized_pnl(self, balance: Optional[Dict[str, Any]] = None) -> float:
        """미실현 손익 합계."""
        bal = balance or self.refresh()
        return sum(p.get("eval_profit", 0.0) for p in bal.get("positions", []))

    def get_intraday_return(self, balance: Optional[Dict[str, Any]] = None) -> float:
        """당일 시작 대비 수익률 (day_start_equity 기준)."""
        bal = balance or self.refresh()
        if not self._day_start_equity or self._day_start_equity <= 0:
            return 0.0
        return (bal.get("total", 0) - self._day_start_equity) / self._day_start_equity

    def set_day_start_equity(self, equity: float) -> None:
        """장 시작 시 기준 자산 설정."""
        self._day_start_equity = equity
        logger.info("당일 기준 자산 설정: %.0f원", equity)

    def position_count(self, balance: Optional[Dict[str, Any]] = None) -> int:
        """보유 종목 수."""
        bal = balance or self.refresh()
        return len(bal.get("positions", []))

    def get_position_map(
        self, balance: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Dict[str, Any]]:
        """ticker → position dict."""
        bal = balance or self.refresh()
        return {p["ticker"]: p for p in bal.get("positions", [])}
