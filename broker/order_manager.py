"""
order_manager.py - Limit order create, track, poll / 지정가 주문 생성·추적·체결 폴링

Market orders are not allowed. / 시장가 주문은 허용하지 않습니다.
"""

from __future__ import annotations

import logging
import random
import time
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional, Tuple

from broker.kis_client import KISClient
from config.broker_config import BrokerLiveConfig, broker_config

logger = logging.getLogger(__name__)


def _order_logger(cfg: BrokerLiveConfig):
    """Lazy OrderLogger factory / OrderLogger 지연 생성."""
    from live.logger_utils import OrderLogger
    return OrderLogger(cfg)


def _fill_logger(cfg: BrokerLiveConfig):
    """Lazy FillLogger factory / FillLogger 지연 생성."""
    from live.logger_utils import FillLogger
    return FillLogger(cfg)


@dataclass
class TrackedOrder:
    """Internal order tracking record / 내부 추적용 주문 레코드."""

    internal_id: str
    broker_order_no: str
    ticker: str
    side: str
    quantity: int
    requested_price: int
    submitted_time: str
    status: str = "SUBMITTED"
    filled_qty: int = 0
    avg_fill_price: float = 0.0
    slippage: float = 0.0
    latency_ms: float = 0.0


class OrderManager:
    """Limit order execution and pending-order tracking / 지정가 주문 실행 및 미체결 추적."""

    def __init__(
        self,
        client: Optional[KISClient] = None,
        cfg: Optional[BrokerLiveConfig] = None,
    ):
        """
        Args / 인자:
            client: KIS REST client / KIS REST 클라이언트
            cfg: Broker settings / 브로커 설정
        """
        self.cfg = cfg or broker_config
        self.client = client or KISClient(self.cfg)
        self.order_logger = _order_logger(self.cfg)
        self.fill_logger = _fill_logger(self.cfg)
        self.pending_orders: Dict[str, TrackedOrder] = {}
        self.completed_orders: List[TrackedOrder] = []

    def _compute_limit_price(self, side: str, orderbook: Dict[str, float]) -> int:
        """
        Compute limit price from order book / 호가 기반 지정가 계산.

        BUY:  best_ask × (1 + offset) / 매도1호가 × (1 + offset)
        SELL: best_bid × (1 - offset) / 매수1호가 × (1 - offset)
        """
        best_bid = orderbook.get("best_bid", 0.0)
        best_ask = orderbook.get("best_ask", 0.0)
        current = orderbook.get("current_price", 0.0)

        if side.upper() == "BUY":
            ref = best_ask if best_ask > 0 else current
            price = ref * (1 + self.cfg.buy_limit_offset)
        else:
            ref = best_bid if best_bid > 0 else current
            price = ref * (1 - self.cfg.sell_limit_offset)

        return max(int(price), 1)

    def _simulate_spread_fill_risk(self, spread_pct: float) -> bool:
        """
        Wider spread increases simulated no-fill probability (for validation) / 호가 스프레드가 넓을수록 미체결 가능성을 높입니다 (검증용).

        Returns / 반환값:
            True to attempt fill, False to simulate no-fill / True면 체결 시도, False면 미체결 시뮬레이션
        """
        if spread_pct <= self.cfg.spread_fill_fail_threshold:
            return True
        fail_prob = min((spread_pct - self.cfg.spread_fill_fail_threshold) * 10, 0.5)
        return random.random() > fail_prob

    def submit_limit_order(
        self,
        ticker: str,
        side: str,
        quantity: int,
    ) -> Tuple[bool, Optional[TrackedOrder], str]:
        """
        Submit a limit order / 지정가 주문 제출.

        Args / 인자:
            ticker: Ticker code / 종목 코드
            side: BUY or SELL / BUY 또는 SELL
            quantity: Quantity / 수량

        Returns / 반환값:
            (success, TrackedOrder or None, message) / (성공 여부, TrackedOrder 또는 None, 메시지)
        """
        if quantity <= 0:
            return False, None, "quantity must be positive"

        orderbook = self.client.get_orderbook(ticker)
        spread_pct = orderbook.get("spread_pct", 0.0)

        if not self._simulate_spread_fill_risk(spread_pct):
            msg = f"spread too wide ({spread_pct:.2%}) — simulated no-fill"
            logger.warning("%s %s: %s", side, ticker, msg)
            return False, None, msg

        limit_price = self._compute_limit_price(side, orderbook)
        submitted_at = datetime.now()
        internal_id = str(uuid.uuid4())[:8]

        delay = random.uniform(
            self.cfg.min_execution_delay_sec,
            self.cfg.max_execution_delay_sec,
        )
        time.sleep(delay)

        t0 = time.time()
        ok, order_no = self.client.send_order(ticker, quantity, limit_price, side)
        latency_ms = (time.time() - t0) * 1000 + delay * 1000

        tracked = TrackedOrder(
            internal_id=internal_id,
            broker_order_no=order_no if ok else "",
            ticker=ticker,
            side=side.upper(),
            quantity=quantity,
            requested_price=limit_price,
            submitted_time=submitted_at.isoformat(),
            latency_ms=latency_ms,
        )

        self.order_logger.log(
            {
                "order_id": internal_id,
                "broker_order_no": tracked.broker_order_no,
                "ticker": ticker,
                "order_type": "LIMIT",
                "side": side.upper(),
                "quantity": quantity,
                "requested_price": limit_price,
                "submitted_time": tracked.submitted_time,
                "spread_pct": spread_pct,
            }
        )

        if not ok:
            return False, tracked, order_no

        self.pending_orders[internal_id] = tracked
        return True, tracked, order_no

    def poll_order(self, tracked: TrackedOrder) -> TrackedOrder:
        """
        Poll order status and log fills / 주문 상태 폴링 및 체결 로그 기록.

        Args / 인자:
            tracked: Order being tracked / 추적 중인 주문

        Returns / 반환값:
            Updated TrackedOrder / 업데이트된 TrackedOrder
        """
        if not tracked.broker_order_no:
            tracked.status = "REJECTED"
            return tracked

        status = self.client.get_order_status(tracked.broker_order_no)
        tracked.filled_qty = status.get("filled_qty", 0)
        tracked.avg_fill_price = status.get("avg_fill_price", 0.0)
        tracked.status = status.get("status", "UNKNOWN")

        ref_price = tracked.requested_price
        if ref_price > 0 and tracked.avg_fill_price > 0:
            if tracked.side == "BUY":
                tracked.slippage = (tracked.avg_fill_price - ref_price) / ref_price
            else:
                tracked.slippage = (ref_price - tracked.avg_fill_price) / ref_price

        if tracked.status in ("FILLED", "PARTIAL"):
            self.fill_logger.log(
                {
                    "order_id": tracked.internal_id,
                    "broker_order_no": tracked.broker_order_no,
                    "ticker": tracked.ticker,
                    "side": tracked.side,
                    "fill_price": tracked.avg_fill_price,
                    "fill_quantity": tracked.filled_qty,
                    "slippage": tracked.slippage,
                    "latency_ms": tracked.latency_ms,
                    "status": tracked.status,
                }
            )

        if tracked.status == "FILLED":
            self.pending_orders.pop(tracked.internal_id, None)

        return tracked

    def poll_all_pending(self) -> List[TrackedOrder]:
        """Poll all pending orders / 미체결 주문 일괄 폴링."""
        results = []
        for oid in list(self.pending_orders.keys()):
            tracked = self.pending_orders[oid]
            updated = self.poll_order(tracked)
            results.append(updated)
        return results

    def cancel_pending(self, internal_id: str) -> Tuple[bool, str]:
        """Cancel a pending order / 미체결 주문 취소."""
        tracked = self.pending_orders.get(internal_id)
        if not tracked:
            return False, "order not found"
        ok, msg = self.client.cancel_order(
            tracked.broker_order_no, tracked.ticker, tracked.quantity
        )
        if ok:
            tracked.status = "CANCELLED"
            self.pending_orders.pop(internal_id, None)
        return ok, msg
