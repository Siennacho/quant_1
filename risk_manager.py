"""
risk_manager.py - Dynamic risk management / 동적 리스크 관리 모듈

[Problems solved / 해결하는 문제]

  Problem 1: MA20 exit too sensitive / MA20 exit 과민반응
  → ATR trailing stop adapts to volatility /
    ATR 트레일링 스탑으로 변동성에 자동 적응

  Problem 2: Fixed -3% stop ignores volatility / 고정 손절이 변동성 무시
  → Volatility-adjusted stop = ATR × multiplier /
    ATR × 배수로 손절 거리 자동 조정

  Problem 3: Fixed position size / 고정 포지션 크기
  → Volatility parity sizing — equal risk per name /
    등리스크 배분으로 포지션 크기 결정
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple
import logging

from regime_detector import Regime, RegimeParams

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────
# ATR trailing stop / ATR Trailing Stop 관리
# ──────────────────────────────────────────────────────────────

@dataclass
class TrailingStopState:
    """
    Track trailing stop state per position /
    개별 포지션의 Trailing Stop 상태를 추적합니다.

    [How it works / 작동 원리]
      1. On entry: stop_price = entry_price - ATR × multiplier /
         매수 시: stop_price = entry_price - ATR × multiplier
      2. Price rises: stop_price rises with peak /
         가격이 오르면: stop_price도 같이 올라감 (최고점 추적)
      3. Price falls: stop_price unchanged (never ratchets down) /
         가격이 내려가면: stop_price는 그대로 (하락 방향으로는 안 움직임)
      4. current_price < stop_price → sell /
         현재가 < stop_price → 매도

    [Benefits / 장점]
      - Protects profits along the trend / 추세를 따라 수익을 보호
      - No exit while price still rising / 상승 중에는 절대 청산 안 됨
      - Adapts to volatility / 변동성에 자동 적응
    """
    ticker: str
    entry_price: float
    atr_at_entry: float       # ATR at entry / 매수 시점 ATR
    atr_multiplier: float     # ATR multiple (regime-dependent) / ATR 배수 (체제에 따라 다름)
    highest_price: float      # Peak since entry / 진입 이후 최고가 (실시간 업데이트)
    current_stop: float       # Current trailing stop price / 현재 trailing stop 가격
    partial_sold: bool = False  # Partial TP executed / 분할 익절 실행 여부

    def update(self, current_price: float, current_atr: float) -> None:
        """
        Update trailing stop from current price /
        현재가로 trailing stop을 업데이트합니다.

        Stop rises with price; never falls /
        가격이 오르면 stop도 올라가고, 내리면 그대로 유지.
        """
        if current_price > self.highest_price:
            self.highest_price = current_price
            # stop = peak - ATR × multiplier / stop을 최고가 - ATR × 배수로 업데이트
            new_stop = self.highest_price - current_atr * self.atr_multiplier
            # Stop only moves up / stop은 올라갈 수만 있음 (하락 방향으로 안 움직임)
            self.current_stop = max(self.current_stop, new_stop)

    def is_triggered(self, current_price: float) -> bool:
        """True if price at or below trailing stop / 현재가가 trailing stop 아래로 내려갔는지 확인"""
        return current_price <= self.current_stop

    @property
    def unrealized_return(self) -> float:
        """Unrealized return vs stop / 현재 미실현 수익률 (trailing stop 기준)"""
        return (self.current_stop - self.entry_price) / self.entry_price

    @property
    def max_unrealized_return(self) -> float:
        """Peak unrealized return since entry / 현재까지 최대 수익률"""
        return (self.highest_price - self.entry_price) / self.entry_price


# ──────────────────────────────────────────────────────────────
# Dynamic position sizing (volatility parity) / 동적 포지션 사이징 (Volatility Parity)
# ──────────────────────────────────────────────────────────────

class PositionSizer:
    """
    Volatility-based position sizing /
    변동성 기반 동적 포지션 크기 결정 클래스

    [Volatility parity / Volatility Parity 원리]
      Goal: each name contributes equally to portfolio risk /
      목표: 각 종목이 포트폴리오 전체 변동성에 동일하게 기여하도록

      Formula / 계산식:
        position_size = (portfolio_capital × target_risk_per_trade) / (ATR × price)

      Example / 예시:
        Portfolio: 10M KRW, target risk 1% (= 100K) /
        포트폴리오 1,000만원, 종목당 1% (= 10만원)
        Samsung ATR: 2,500, price: 75,000 → 40 shares (~3M KRW) /
        삼성 ATR: 2,500원, 주가: 75,000원 → 40주 (~300만원)

    [Benefits / 장점]
      - Smaller size in high-vol names / 고변동성 종목에 자동으로 적은 금액 투자
      - Larger size in low-vol names / 저변동성 종목에 더 많이 투자
      - Stable portfolio risk / 포트폴리오 전체 리스크가 안정적
    """

    def __init__(
        self,
        target_risk_per_trade: float = 0.01,  # Target risk per name (% of capital) / 종목당 목표 리스크 (자본 대비 %)
        max_position_ratio: float = 0.20,      # Max weight per name / 종목당 최대 비중
        min_position_ratio: float = 0.02,      # Min weight per name / 종목당 최소 비중
    ):
        self.target_risk_per_trade = target_risk_per_trade
        self.max_position_ratio = max_position_ratio
        self.min_position_ratio = min_position_ratio

    def calc_position_size(
        self,
        capital: float,
        current_price: float,
        atr: float,
        atr_stop_multiplier: float = 2.5,
        regime_multiplier: float = 1.0,
    ) -> Tuple[int, float]:
        """
        Compute share count and notional /
        포지션 크기를 계산합니다.

        Args / 인자:
            capital              : Investable capital / 투자 가능 자본
            current_price        : Current price / 현재 주가
            atr                  : Current ATR / 현재 ATR
            atr_stop_multiplier  : Trailing stop ATR multiple / trailing stop ATR 배수
            regime_multiplier    : Regime size scale (BULL=1.0, BEAR=0.0) / 시장 체제 보정 배수

        Returns / 반환값:
            (shares, invest_amount) / (매수 수량, 투자 금액)
        """
        if atr <= 0 or current_price <= 0:
            return 0, 0.0

        # Target risk amount per name / 종목당 목표 리스크 금액
        risk_amount = capital * self.target_risk_per_trade

        # Stop distance = ATR × multiplier / stop 거리 = ATR × 배수
        stop_distance = atr * atr_stop_multiplier

        # Base shares = risk / stop distance / 기본 포지션 수량 = 리스크 금액 / stop 거리
        base_shares = risk_amount / stop_distance

        # Min/max weight caps / 최소/최대 비중 제한
        max_shares = (capital * self.max_position_ratio) / current_price
        min_shares = (capital * self.min_position_ratio) / current_price

        shares = int(
            np.clip(base_shares * regime_multiplier, min_shares, max_shares)
        )

        invest_amount = shares * current_price
        return shares, invest_amount

    def calc_volatility_parity_weights(
        self,
        tickers: list,
        atr_dict: Dict[str, float],
        price_dict: Dict[str, float],
    ) -> Dict[str, float]:
        """
        Inverse-volatility weights across names /
        여러 종목에 대해 변동성 역비례 가중치를 계산합니다.

        [Formula / 계산 방법]
          w_i = (1 / σ_i) / Σ(1 / σ_j), σ_i = ATR / price

        Returns / 반환값:
            {ticker: weight 0–1} / {종목코드: 가중치(0~1)} 딕셔너리
        """
        inv_vol = {}
        for ticker in tickers:
            atr = atr_dict.get(ticker, 0)
            price = price_dict.get(ticker, 1)
            if atr > 0 and price > 0:
                normalized_vol = atr / price  # Normalized ATR / 정규화 ATR
                inv_vol[ticker] = 1 / normalized_vol

        total_inv_vol = sum(inv_vol.values())
        if total_inv_vol == 0:
            # Equal weight fallback / 균등 배분 (fallback)
            return {t: 1/len(tickers) for t in tickers}

        weights = {ticker: iv / total_inv_vol for ticker, iv in inv_vol.items()}
        return weights


# ──────────────────────────────────────────────────────────────
# Exit logic manager / Exit Logic 통합 관리자
# ──────────────────────────────────────────────────────────────

class ExitManager:
    """
    Unified enhanced exit rules /
    향상된 매도 조건 통합 관리 클래스

    [Problem with v1 / 기존 전략의 문제]
      Simple MA20 break → too many whipsaw exits /
      단순 MA20 이탈 → 너무 민감, 잦은 매도

    [Exit stack / 개선된 Exit 계층 구조]
      1. ATR trailing stop: drawdown from peak > ATR×N (primary) /
         ATR Trailing Stop: 최고점 대비 낙폭이 ATR×N 초과 시 매도 (핵심)
      2. Hard stop loss: max loss from entry (last defense) /
         Hard Stop Loss: 진입가 대비 최대 손실 한도 (최후 방어선)
      3. MA break confirm: N consecutive days below MA /
         MA 이탈 확인: N일 연속 이탈 시 추세 붕괴로 판단
      4. Partial take-profit: sell half at partial target /
         분할 익절: 목표가의 절반에서 일부 매도
      5. Max holding period: opportunity cost /
         최대 보유 기간: 기회비용 관리

    [Partial TP / 분할 익절 전략]
      - 1st: sell 50% at 70% of target (e.g. +7% of +10%) /
        1차: 목표의 70%에서 50% 매도 (예: +10% 중 +7%)
      - 2nd: sell rest at full target /
        2nd: 나머지 전량 익절
      → Lock partial gain while keeping trend exposure /
        수익을 어느 정도 확보하면서 추세를 더 탈 기회 유지
    """

    def __init__(
        self,
        regime_params: RegimeParams = None,
        enable_partial_tp: bool = True,
        partial_tp_ratio: float = 0.50,      # Fraction sold on 1st TP / 1차 익절 시 매도 비율
        partial_tp_trigger: float = 0.70,    # Trigger at N% of target / 목표 수익의 N%에서 1차 익절
        ma_exit_confirm_days: int = 2,       # MA break confirm days / MA 이탈 확인 일수
        cooldown_days: int = 10,             # Re-entry cooldown (business days) / 재진입 금지 기간 (영업일)
    ):
        self.rp = regime_params
        self.enable_partial_tp = enable_partial_tp
        self.partial_tp_ratio = partial_tp_ratio
        self.partial_tp_trigger = partial_tp_trigger
        self.ma_exit_confirm_days = ma_exit_confirm_days
        self.cooldown_days = cooldown_days

        # Consecutive days below MA per ticker / 종목별 MA 이탈 연속 일수 추적
        self._ma_below_days: Dict[str, int] = {}
        # Last sell date for cooldown / 종목별 마지막 매도 날짜 (재진입 cooldown용)
        self._last_sell_date: Dict[str, pd.Timestamp] = {}

    def update_regime(self, regime_params: RegimeParams):
        """Refresh params when regime changes / 시장 체제가 변경될 때 파라미터 업데이트"""
        self.rp = regime_params

    def check_exit(
        self,
        ticker: str,
        trailing_stop: TrailingStopState,
        current_price: float,
        current_atr: float,
        stock_df: pd.DataFrame,
        current_date: pd.Timestamp,
        entry_price: float,
    ) -> Tuple[str, float, str]:
        """
        Decide hold vs partial/full exit /
        종합적인 매도 여부를 판단합니다.

        Returns / 반환값:
            ("HOLD"|"SELL_ALL"|"SELL_PARTIAL", sell ratio 0–1, reason) /
            ("HOLD"|"SELL_ALL"|"SELL_PARTIAL", 매도 비율 0~1, 이유)
        """
        rp = self.rp
        profit_rate = (current_price - entry_price) / entry_price

        # ── Step 1: Hard stop (always full exit) / Hard Stop Loss (무조건 전량 매도) ────────
        hard_stop = rp.stop_loss if rp else -0.05
        if profit_rate <= hard_stop:
            self._last_sell_date[ticker] = current_date
            return "SELL_ALL", 1.0, f"Hard Stop ({profit_rate:.1%})"

        # ── Step 2: ATR trailing stop / ATR 트레일링 스탑 ─────────────────────────
        trailing_stop.update(current_price, current_atr)
        if trailing_stop.is_triggered(current_price):
            self._last_sell_date[ticker] = current_date
            return "SELL_ALL", 1.0, (
                f"ATR Trailing Stop "
                f"(고점: {trailing_stop.highest_price:,.0f}, "
                f"stop: {trailing_stop.current_stop:,.0f})"
            )

        # ── Step 3: Partial take-profit / 분할 익절 ─────────────────────────────────
        if self.enable_partial_tp and not trailing_stop.partial_sold:
            take_profit = rp.take_profit if rp else 0.10
            partial_trigger = take_profit * self.partial_tp_trigger
            if profit_rate >= partial_trigger:
                trailing_stop.partial_sold = True
                return "SELL_PARTIAL", self.partial_tp_ratio, (
                    f"분할 익절 1차 ({profit_rate:.1%} ≥ {partial_trigger:.1%})"
                )

        # Full take-profit / 전량 익절
        take_profit = rp.take_profit if rp else 0.10
        if profit_rate >= take_profit:
            self._last_sell_date[ticker] = current_date
            return "SELL_ALL", 1.0, f"목표 수익 달성 ({profit_rate:.1%})"

        # ── Step 4: MA break confirm / MA 이탈 확인 (N일 연속 이탈 시만 매도) ───
        if rp and rp.use_ma_exit and stock_df is not None and len(stock_df) > 0:
            ma_period = rp.ma_exit_period
            confirm_days = rp.ma_exit_confirm_days

            # Compute MA / MA 계산
            if len(stock_df) >= ma_period:
                ma_val = stock_df["Close"].rolling(ma_period).mean().iloc[-1]

                if current_price < ma_val:
                    self._ma_below_days[ticker] = self._ma_below_days.get(ticker, 0) + 1
                else:
                    self._ma_below_days[ticker] = 0  # Reset / 리셋

                # Consecutive break / 연속 이탈 확인
                if self._ma_below_days.get(ticker, 0) >= confirm_days:
                    self._ma_below_days[ticker] = 0
                    self._last_sell_date[ticker] = current_date
                    return "SELL_ALL", 1.0, (
                        f"MA{ma_period} {confirm_days}일 연속 이탈"
                    )
            else:
                self._ma_below_days[ticker] = 0

        return "HOLD", 0.0, ""

    def can_enter(self, ticker: str, current_date: pd.Timestamp) -> bool:
        """
        Check re-entry cooldown after exit /
        같은 종목의 재진입 가능 여부 확인 (cooldown 체크)

        [Why cooldown? / 왜 cooldown이 필요한가?]
          Re-buying immediately after stop often repeats the same loss in a downtrend /
          손절 직후 같은 종목을 즉시 재매수하면 같은 하락 추세에서 또 손절이 날 가능성이 높습니다.
        """
        last_sell = self._last_sell_date.get(ticker)
        if last_sell is None:
            return True

        days_since_sell = (current_date - last_sell).days
        # Approx business days (×0.71) / 영업일 기준 대략 환산 (0.71배)
        business_days = days_since_sell * 0.71

        return business_days >= self.cooldown_days


# ──────────────────────────────────────────────────────────────
# Portfolio cash management / 포트폴리오 현금 관리
# ──────────────────────────────────────────────────────────────

class CashManager:
    """
    Maintain target cash weight by regime /
    체제에 맞는 현금 비중 유지 관리

    [Problem / 문제]
      Old strategy: invest all spare cash → full exposure in bear markets /
      현재 전략: 남은 현금을 모두 투자 → 하락장에서도 풀 투자 유지

    [Improvement / 개선]
      Regime-specific target cash; buy only when cash exceeds target /
      체제별 목표 현금 비중 설정, 초과분만 추가 매수
    """

    def __init__(self, target_cash_ratio: float = 0.10):
        self.target_cash_ratio = target_cash_ratio

    def get_investable_amount(
        self,
        cash: float,
        total_value: float,
        n_slots: int,
    ) -> float:
        """
        Investable amount per slot given cash target /
        투자 가능한 금액을 계산합니다.

        [Logic / 로직]
          Cash above target → invest excess; at/below target → no new buys /
          현재 현금이 목표 현금보다 많으면 → 초과분만 투자

        Args / 인자:
            cash       : Current cash / 현재 현금
            total_value: Total NAV / 총 자산
            n_slots    : Open slots / 투자 가능 슬롯 수

        Returns / 반환값:
            Per-slot investable amount / 투자 가능 금액 (슬롯당)
        """
        target_cash = total_value * self.target_cash_ratio
        investable = max(0, cash - target_cash)

        if n_slots <= 0:
            return 0

        return investable / n_slots

    def update_target(self, new_target: float):
        self.target_cash_ratio = new_target


# ──────────────────────────────────────────────────────────────
# Smoke test / 실행 테스트
# ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    from regime_detector import REGIME_PARAMS, Regime

    print("ATR Trailing Stop 시뮬레이션")
    print("-" * 50)

    # Entry 10,000, ATR 500, mult 2.5 / 매수가 10,000원, ATR 500원, 배수 2.5 설정
    entry_price = 10_000
    atr = 500
    multiplier = 2.5
    initial_stop = entry_price - atr * multiplier  # Initial stop = 8,750 / 초기 stop = 8,750

    state = TrailingStopState(
        ticker="TEST",
        entry_price=entry_price,
        atr_at_entry=atr,
        atr_multiplier=multiplier,
        highest_price=entry_price,
        current_stop=initial_stop,
    )

    # Rise then fall scenario / 가격 시나리오: 상승 후 하락
    prices = [10000, 10300, 10800, 11200, 11500, 11000, 10700, 10400]

    for price in prices:
        state.update(price, atr)
        triggered = "⚠️ SELL!" if state.is_triggered(price) else "보유"
        print(
            f"  현재가: {price:>7,} | 최고가: {state.highest_price:>7,} | "
            f"Stop: {state.current_stop:>7,.0f} | {triggered}"
        )

    print("\n변동성 기반 포지션 사이징")
    print("-" * 50)
    sizer = PositionSizer(target_risk_per_trade=0.01)

    test_cases = [
        ("저변동성", 10_000_000, 50_000, 800),    # Low vol ~1.6% daily / 일 변동성 1.6%
        ("중변동성", 10_000_000, 50_000, 2_000),   # Mid vol ~4% / 일 변동성 4%
        ("고변동성", 10_000_000, 50_000, 4_000),   # High vol ~8% / 일 변동성 8%
    ]

    for name, capital, price, atr_val in test_cases:
        shares, amount = sizer.calc_position_size(capital, price, atr_val, 2.5)
        ratio = amount / capital * 100
        print(f"  {name}: {shares}주 ({amount:,.0f}원 = 자본의 {ratio:.1f}%)")
