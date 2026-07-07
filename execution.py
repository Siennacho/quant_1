"""
execution.py - Shared fill, cost, and next-day order logic / 체결·거래비용·익일 주문 공통

Look-ahead bias prevention / Look-ahead bias 방지:
  - Signal at T close → fill at T+1 open (default) or close / T일 종가 기준 신호 → T+1일 시가(기본) 또는 종가에 체결
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import logging

import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class Trade:
    """Single trade record (buy/sell) with cost breakdown / 거래 기록 (비용 상세 포함)."""

    ticker: str
    trade_type: str  # BUY | SELL / 매수 | 매도
    date: pd.Timestamp  # Actual fill date / 실제 체결일
    price: float  # execution_price (backward compat) / execution_price (하위 호환)
    shares: int
    amount: float  # Fill amount (execution_price × shares) / 체결 금액
    fee: float  # Commission only / 수수료만
    profit: float = 0.0
    profit_rate: float = 0.0
    reason: str = ""
    # Extended fields / 확장 필드
    raw_price: float = 0.0
    execution_price: float = 0.0
    tax: float = 0.0
    slippage_rate: float = 0.0
    total_cost: float = 0.0  # fee + tax + slippage amount / fee + tax + 슬리피지 금액
    is_low_liquidity: bool = False
    signal_date: Optional[pd.Timestamp] = None


@dataclass
class PendingOrder:
    """Pending order for next-day execution / 익일 체결 대기 주문."""

    ticker: str
    order_type: str  # BUY | SELL / 매수 | 매도
    signal_date: pd.Timestamp
    reason: str = ""
    sell_ratio: float = 1.0  # Sell ratio for partial take-profit / SELL 시 매도 비율 (분할 익절)
    score: float = 0.0  # Reference score for BUY / BUY 시 참고 점수


@dataclass
class ExecutionResult:
    """Fill price and cost calculation result / 체결 가격·비용 계산 결과."""

    raw_price: float
    execution_price: float
    slippage_rate: float
    fee: float
    tax: float
    slippage_amount: float
    total_cost: float
    is_low_liquidity: bool
    gross_amount: float


class TransactionCostCalculator:
    """
    Commission, tax, and slippage calculator. / 수수료·세금·슬리피지 계산.

    - Buy: 0.015% commission, 0.1% slippage (+ 0.2% for low-liquidity) / 매수: 수수료 0.015%, 슬리피지 0.1% (+ 소형주 0.2%)
    - Sell: 0.015% commission, 0.2% securities tax, 0.1% slippage (+ 0.2% for low-liquidity) / 매도: 수수료 0.015%, 증권거래세 0.2%, 슬리피지 0.1% (+ 소형주 0.2%)
    """

    def __init__(
        self,
        commission: float = 0.00015,
        tax: float = 0.002,
        base_slippage: float = 0.001,
        low_liquidity_slippage: float = 0.002,
        low_liquidity_threshold_won: float = 5e9,
        apply_costs: bool = True,
    ):
        self.commission = commission
        self.tax = tax
        self.base_slippage = base_slippage
        self.low_liquidity_slippage = low_liquidity_slippage
        self.low_liquidity_threshold_won = low_liquidity_threshold_won
        self.apply_costs = apply_costs

    def is_low_liquidity(self, avg_daily_turnover: float) -> bool:
        """
        Classify as low-liquidity if avg daily turnover < 5B KRW. / 일평균 거래대금 50억 원 미만이면 소형주(저유동)로 분류.
        """
        if avg_daily_turnover <= 0:
            return False
        return avg_daily_turnover < self.low_liquidity_threshold_won

    def slippage_rate(self, is_low_liquidity: bool) -> float:
        """Total slippage rate (base + low-liquidity extra) / 총 슬리피지율 (기본 + 저유동 추가)."""
        if not self.apply_costs:
            return 0.0
        extra = self.low_liquidity_slippage if is_low_liquidity else 0.0
        return self.base_slippage + extra

    def calc_buy(
        self,
        raw_price: float,
        shares: int,
        avg_daily_turnover: float = 0.0,
    ) -> ExecutionResult:
        """Calculate buy fill price and costs / 매수 체결가·비용 계산."""
        low_liq = self.is_low_liquidity(avg_daily_turnover)
        slip = self.slippage_rate(low_liq)
        exec_price = raw_price * (1 + slip) if self.apply_costs else raw_price
        gross = exec_price * shares
        fee = gross * self.commission if self.apply_costs else 0.0
        tax = 0.0
        slip_amt = abs(exec_price - raw_price) * shares if self.apply_costs else 0.0
        total = fee + tax + slip_amt
        return ExecutionResult(
            raw_price=raw_price,
            execution_price=exec_price,
            slippage_rate=slip,
            fee=fee,
            tax=tax,
            slippage_amount=slip_amt,
            total_cost=total,
            is_low_liquidity=low_liq,
            gross_amount=gross,
        )

    def calc_sell(
        self,
        raw_price: float,
        shares: int,
        avg_daily_turnover: float = 0.0,
    ) -> ExecutionResult:
        """Calculate sell fill price and costs / 매도 체결가·비용 계산."""
        low_liq = self.is_low_liquidity(avg_daily_turnover)
        slip = self.slippage_rate(low_liq)
        exec_price = raw_price * (1 - slip) if self.apply_costs else raw_price
        gross = exec_price * shares
        fee = gross * self.commission if self.apply_costs else 0.0
        tax = gross * self.tax if self.apply_costs else 0.0
        slip_amt = abs(raw_price - exec_price) * shares if self.apply_costs else 0.0
        total = fee + tax + slip_amt
        return ExecutionResult(
            raw_price=raw_price,
            execution_price=exec_price,
            slippage_rate=slip,
            fee=fee,
            tax=tax,
            slippage_amount=slip_amt,
            total_cost=total,
            is_low_liquidity=low_liq,
            gross_amount=gross,
        )


def build_trade_record(
    ticker: str,
    trade_type: str,
    signal_date: pd.Timestamp,
    exec_date: pd.Timestamp,
    shares: int,
    exec_result: ExecutionResult,
    reason: str = "",
    profit: float = 0.0,
    profit_rate: float = 0.0,
) -> Trade:
    """Convert ExecutionResult → Trade record / ExecutionResult → Trade 레코드 변환."""
    return Trade(
        ticker=ticker,
        trade_type=trade_type,
        date=exec_date,
        price=exec_result.execution_price,
        shares=shares,
        amount=exec_result.gross_amount,
        fee=exec_result.fee,
        profit=profit,
        profit_rate=profit_rate,
        reason=reason,
        raw_price=exec_result.raw_price,
        execution_price=exec_result.execution_price,
        tax=exec_result.tax,
        slippage_rate=exec_result.slippage_rate,
        total_cost=exec_result.total_cost,
        is_low_liquidity=exec_result.is_low_liquidity,
        signal_date=signal_date,
    )


def trades_to_dataframe(trades: List[Trade]) -> pd.DataFrame:
    """Convert Trade list to DataFrame / Trade 리스트를 DataFrame으로 변환."""
    if not trades:
        return pd.DataFrame()
    return pd.DataFrame([
        {
            "ticker": t.ticker,
            "trade_type": t.trade_type,
            "signal_date": t.signal_date,
            "date": t.date,
            "raw_price": t.raw_price,
            "execution_price": t.execution_price,
            "price": t.execution_price,
            "shares": t.shares,
            "amount": t.amount,
            "fee": t.fee,
            "tax": t.tax,
            "slippage_rate": t.slippage_rate,
            "total_cost": t.total_cost,
            "is_low_liquidity": t.is_low_liquidity,
            "profit": t.profit,
            "profit_rate": t.profit_rate,
            "reason": t.reason,
        }
        for t in trades
    ])


def compute_avg_daily_turnover(df: pd.DataFrame) -> float:
    """Compute avg daily turnover (KRW) from OHLCV DataFrame / 종목 OHLCV에서 일평균 거래대금(원) 계산."""
    if df is None or df.empty or "Volume" not in df.columns:
        return 0.0
    close = df["Close"] if "Close" in df.columns else df.iloc[:, 3]
    turnover = close * df["Volume"]
    return float(turnover.mean())


def get_execution_raw_price(
    featured_data: Dict[str, pd.DataFrame],
    ticker: str,
    exec_date: pd.Timestamp,
    price_field: str = "Open",
) -> Optional[float]:
    """Look up open/close price for fill date / 체결일 해당 종목의 시가/종가 조회."""
    df = featured_data.get(ticker)
    if df is None or exec_date not in df.index:
        return None
    if price_field not in df.columns:
        price_field = "Close"
    val = df.loc[exec_date, price_field]
    if pd.isna(val) or val <= 0:
        return None
    return float(val)


def next_trading_date(all_dates: List[pd.Timestamp], current: pd.Timestamp) -> Optional[pd.Timestamp]:
    """Return next business day after current / current 다음 영업일 반환."""
    for d in all_dates:
        if d > current:
            return d
    return None
