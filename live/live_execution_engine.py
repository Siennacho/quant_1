"""
live_execution_engine.py - Mock order execution and fill validation / 모의 주문 실행 및 체결 환경 검증

Goal: validate execution/logging/monitoring, not profit chasing.
목적: 자동매매 수익이 아닌 execution/logging/monitoring 검증.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from broker.account_manager import AccountManager
from broker.kis_client import KISClient
from broker.order_manager import OrderManager, TrackedOrder
from config import config as app_config
from config.broker_config import BrokerLiveConfig, broker_config
from live.safety import SafetyGuard

logger = logging.getLogger(__name__)


class LiveExecutionEngine:
    """Signals → limit orders → fill polling / 시그널 → 지정가 주문 → 체결 폴링."""

    def __init__(
        self,
        cfg: Optional[BrokerLiveConfig] = None,
        app_cfg=None,
        client: Optional[KISClient] = None,
    ):
        """
        Args / 인자:
            cfg: Broker settings / 브로커 설정
            app_cfg: Portfolio/strategy settings / 포트폴리오/전략 설정
            client: KIS client / KIS 클라이언트
        """
        self.cfg = cfg or broker_config
        self.app_cfg = app_cfg or app_config
        self.client = client or KISClient(self.cfg)
        self.account = AccountManager(self.client, self.cfg)
        self.orders = OrderManager(self.client, self.cfg)
        self.safety = SafetyGuard(self.cfg, self.account, self.orders)
        self.executed_count: int = 0

    def execute_signals(self, signals: List[Dict[str, Any]]) -> List[TrackedOrder]:
        """
        Convert signal list to limit orders / 시그널 목록을 지정가 주문으로 변환.

        Args / 인자:
            signals: Output from live_signal_engine / live_signal_engine 출력

        Returns / 반환값:
            List of submitted TrackedOrder / 제출된 TrackedOrder 목록
        """
        submitted: List[TrackedOrder] = []
        balance = self.account.refresh()
        positions = self.account.get_position_map(balance)
        cash = balance.get("cash", 0.0)

        for sig in signals:
            can, reason = self.safety.can_place_order(balance)
            if not can:
                logger.info("주문 스킵: %s", reason)
                break

            ticker = sig["ticker"]
            signal_type = sig["signal_type"].upper()
            price = float(sig.get("price", 0))

            if signal_type == "SELL":
                pos = positions.get(ticker)
                if not pos:
                    continue
                qty = int(pos["qty"])
                ok, tracked, msg = self.orders.submit_limit_order(ticker, "SELL", qty)
                if ok and tracked:
                    submitted.append(tracked)
                    self.safety.record_order()
                    self.executed_count += 1
                    logger.info("매도 주문: %s %d주 — %s", ticker, qty, msg)

            elif signal_type == "BUY":
                if len(positions) >= self.cfg.max_positions:
                    logger.info("최대 포지션 도달 — 매수 중단")
                    break

                if price <= 0:
                    price = self.client.get_current_price(ticker)
                if price <= 0:
                    continue

                max_invest = min(
                    cash * self.app_cfg.portfolio.max_position_size,
                    cash * self.cfg.max_position_size_pct * 10,  # safety cap / 안전 상한
                )
                shares = int(max_invest / price)
                if shares <= 0:
                    continue

                # Low-liquidity warning / 저유동성 경고
                self._warn_low_liquidity(ticker)

                ok, tracked, msg = self.orders.submit_limit_order(
                    ticker, "BUY", shares
                )
                if ok and tracked:
                    submitted.append(tracked)
                    self.safety.record_order()
                    self.executed_count += 1
                    cash -= shares * price
                    logger.info("매수 주문: %s %d주 — %s", ticker, shares, msg)

        return submitted

    def poll_pending_orders(self) -> List[TrackedOrder]:
        """Refresh status of pending orders / 미체결 주문 상태 갱신."""
        return self.orders.poll_all_pending()

    def _warn_low_liquidity(self, ticker: str) -> None:
        """Warn when turnover is insufficient / 거래대금 부족 시 경고."""
        try:
            from execution import compute_avg_daily_turnover

            # Simple warning using KIS current price only (pykrx turnover omitted) / KIS 현재가만으로 간단 경고 (pykrx turnover proxy 생략)
            price = self.client.get_current_price(ticker)
            if price <= 0:
                logger.warning("[LOW LIQUIDITY?] %s — 현재가 조회 실패", ticker)
        except Exception:
            pass
