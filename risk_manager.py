"""
risk_manager.py - 동적 리스크 관리 모듈

[현재 전략의 핵심 실패 원인]

  문제 1: MA20 exit가 너무 민감함
  ─────────────────────────────────
  MA20은 20일 단순 평균이므로 변동성 큰 장에서는
  정상적인 가격 흔들림에도 이탈이 자주 발생합니다.

  해결: ATR trailing stop
  → 최고점에서 ATR × N만큼 내려가면 매도
  → ATR이 크면(변동성 높으면) stop도 자동으로 넓어짐
  → 추세를 따라 stop도 올라가므로 수익 보호

  문제 2: 고정 손절(-3%)이 변동성을 고려하지 않음
  ────────────────────────────────────────────────
  같은 -3%라도 변동성 낮은 종목(일 변동성 0.5%)에서는 큰 손실이고
  변동성 높은 종목(일 변동성 2%)에서는 하루 이틀 흔들림에 불과합니다.

  해결: 변동성 비례 손절 (Volatility-Adjusted Stop)
  → stop_distance = ATR × multiplier
  → 각 종목의 ATR에 맞게 손절 거리 자동 조정

  문제 3: 고정 포지션 크기 (Fixed Position Sizing)
  ─────────────────────────────────────────────────
  변동성이 높은 종목에 같은 금액을 투자하면
  포트폴리오 전체의 실제 리스크가 불균등해집니다.

  해결: Volatility Parity (등리스크 배분)
  → 각 종목의 변동성에 반비례하여 포지션 크기 결정
  → 모든 종목이 포트폴리오에 동일한 리스크 기여
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple
import logging

from regime_detector import Regime, RegimeParams

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────
# ATR Trailing Stop 관리
# ──────────────────────────────────────────────────────────────

@dataclass
class TrailingStopState:
    """
    개별 포지션의 Trailing Stop 상태를 추적합니다.

    [작동 원리]
      1. 매수 시: stop_price = entry_price - ATR × multiplier
      2. 가격이 오르면: stop_price도 같이 올라감 (최고점 추적)
      3. 가격이 내려가면: stop_price는 그대로 (하락 방향으로는 안 움직임)
      4. 현재가 < stop_price → 매도

    [장점]
      - 추세를 따라 수익을 보호
      - 상승 중에는 절대 청산 안 됨
      - 변동성에 자동 적응
    """
    ticker: str
    entry_price: float
    atr_at_entry: float       # 매수 시점 ATR
    atr_multiplier: float     # ATR 배수 (체제에 따라 다름)
    highest_price: float      # 진입 이후 최고가 (실시간 업데이트)
    current_stop: float       # 현재 trailing stop 가격
    partial_sold: bool = False  # 분할 익절 실행 여부

    def update(self, current_price: float, current_atr: float) -> None:
        """
        현재가로 trailing stop을 업데이트합니다.

        가격이 오르면 stop도 올라가고, 내리면 그대로 유지.
        """
        if current_price > self.highest_price:
            self.highest_price = current_price
            # stop을 최고가 - ATR × 배수로 업데이트
            new_stop = self.highest_price - current_atr * self.atr_multiplier
            # stop은 올라갈 수만 있음 (하락 방향으로 안 움직임)
            self.current_stop = max(self.current_stop, new_stop)

    def is_triggered(self, current_price: float) -> bool:
        """현재가가 trailing stop 아래로 내려갔는지 확인"""
        return current_price <= self.current_stop

    @property
    def unrealized_return(self) -> float:
        """현재 미실현 수익률 (trailing stop 기준)"""
        return (self.current_stop - self.entry_price) / self.entry_price

    @property
    def max_unrealized_return(self) -> float:
        """현재까지 최대 수익률"""
        return (self.highest_price - self.entry_price) / self.entry_price


# ──────────────────────────────────────────────────────────────
# 동적 포지션 사이징 (Volatility Parity)
# ──────────────────────────────────────────────────────────────

class PositionSizer:
    """
    변동성 기반 동적 포지션 크기 결정 클래스

    [Volatility Parity 원리]
      목표: 각 종목이 포트폴리오 전체 변동성에 동일하게 기여하도록

      계산:
        position_size = (portfolio_capital × target_risk_per_trade) / (ATR × 주가)

        예:
          포트폴리오: 1,000만원
          종목당 목표 리스크: 1% (= 10만원)
          삼성전자 ATR: 2,500원, 현재가: 75,000원
          포지션 크기: 100,000 / 2,500 = 40주 (= 300만원)

    [장점]
      - 고변동성 종목에 자동으로 적은 금액 투자
      - 저변동성 종목에 더 많이 투자
      - 포트폴리오 전체 리스크가 안정적
    """

    def __init__(
        self,
        target_risk_per_trade: float = 0.01,  # 종목당 목표 리스크 (자본 대비 %)
        max_position_ratio: float = 0.20,      # 종목당 최대 비중
        min_position_ratio: float = 0.02,      # 종목당 최소 비중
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
        포지션 크기를 계산합니다.

        Args:
            capital              : 투자 가능 자본
            current_price        : 현재 주가
            atr                  : 현재 ATR
            atr_stop_multiplier  : trailing stop ATR 배수
            regime_multiplier    : 시장 체제 보정 배수 (BULL=1.0, BEAR=0.0)

        Returns:
            (매수 수량, 투자 금액)
        """
        if atr <= 0 or current_price <= 0:
            return 0, 0.0

        # 종목당 목표 리스크 금액
        risk_amount = capital * self.target_risk_per_trade

        # stop 거리 = ATR × 배수
        stop_distance = atr * atr_stop_multiplier

        # 기본 포지션 수량 = 리스크 금액 / stop 거리
        base_shares = risk_amount / stop_distance

        # 최소/최대 비중 제한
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
        여러 종목에 대해 변동성 역비례 가중치를 계산합니다.

        [계산 방법]
          w_i = (1 / σ_i) / Σ(1 / σ_j)
          여기서 σ_i = ATR / 가격 (정규화된 변동성)

        Returns:
            {종목코드: 가중치(0~1)} 딕셔너리
        """
        inv_vol = {}
        for ticker in tickers:
            atr = atr_dict.get(ticker, 0)
            price = price_dict.get(ticker, 1)
            if atr > 0 and price > 0:
                normalized_vol = atr / price  # 정규화 ATR
                inv_vol[ticker] = 1 / normalized_vol

        total_inv_vol = sum(inv_vol.values())
        if total_inv_vol == 0:
            # 균등 배분 (fallback)
            return {t: 1/len(tickers) for t in tickers}

        weights = {ticker: iv / total_inv_vol for ticker, iv in inv_vol.items()}
        return weights


# ──────────────────────────────────────────────────────────────
# Exit Logic 통합 관리자
# ──────────────────────────────────────────────────────────────

class ExitManager:
    """
    향상된 매도 조건 통합 관리 클래스

    [기존 전략의 문제]
      단순 MA20 이탈 → 너무 민감, 잦은 매도

    [개선된 Exit 계층 구조]
      1. ATR Trailing Stop  : 최고점 대비 낙폭이 ATR×N 초과 시 매도 (핵심)
      2. Hard Stop Loss     : 진입가 대비 최대 손실 한도 (최후 방어선)
      3. MA 이탈 확인       : N일 연속 이탈 시 추세 붕괴로 판단 (단일 이탈 무시)
      4. 분할 익절          : 목표가의 절반에서 일부 매도 (수익 확보 + 나머지 운용)
      5. 최대 보유 기간     : 기회비용 관리

    [분할 익절 전략 (Partial Take Profit)]
      - 1차 익절: 수익률 +목표의 70% (예: +7%)에서 보유 50% 매도
      - 2차 익절: 수익률 +목표 100% (예: +10%)에서 나머지 매도
      → 수익을 어느 정도 확보하면서 추세를 더 탈 기회 유지
    """

    def __init__(
        self,
        regime_params: RegimeParams = None,
        enable_partial_tp: bool = True,
        partial_tp_ratio: float = 0.50,      # 1차 익절 시 매도 비율
        partial_tp_trigger: float = 0.70,    # 목표 수익의 N%에서 1차 익절
        ma_exit_confirm_days: int = 2,       # MA 이탈 확인 일수
        cooldown_days: int = 10,             # 같은 종목 재진입 금지 기간 (영업일)
    ):
        self.rp = regime_params
        self.enable_partial_tp = enable_partial_tp
        self.partial_tp_ratio = partial_tp_ratio
        self.partial_tp_trigger = partial_tp_trigger
        self.ma_exit_confirm_days = ma_exit_confirm_days
        self.cooldown_days = cooldown_days

        # 종목별 MA 이탈 연속 일수 추적
        self._ma_below_days: Dict[str, int] = {}
        # 종목별 마지막 매도 날짜 (재진입 cooldown용)
        self._last_sell_date: Dict[str, pd.Timestamp] = {}

    def update_regime(self, regime_params: RegimeParams):
        """시장 체제가 변경될 때 파라미터 업데이트"""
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
        종합적인 매도 여부를 판단합니다.

        Returns:
            ("HOLD"|"SELL_ALL"|"SELL_PARTIAL", 매도 비율 0~1, 이유)
        """
        rp = self.rp
        profit_rate = (current_price - entry_price) / entry_price

        # ── Step 1: Hard Stop Loss (무조건 전량 매도) ────────
        hard_stop = rp.stop_loss if rp else -0.05
        if profit_rate <= hard_stop:
            self._last_sell_date[ticker] = current_date
            return "SELL_ALL", 1.0, f"Hard Stop ({profit_rate:.1%})"

        # ── Step 2: ATR Trailing Stop ─────────────────────────
        trailing_stop.update(current_price, current_atr)
        if trailing_stop.is_triggered(current_price):
            self._last_sell_date[ticker] = current_date
            return "SELL_ALL", 1.0, (
                f"ATR Trailing Stop "
                f"(고점: {trailing_stop.highest_price:,.0f}, "
                f"stop: {trailing_stop.current_stop:,.0f})"
            )

        # ── Step 3: 분할 익절 ─────────────────────────────────
        if self.enable_partial_tp and not trailing_stop.partial_sold:
            take_profit = rp.take_profit if rp else 0.10
            partial_trigger = take_profit * self.partial_tp_trigger
            if profit_rate >= partial_trigger:
                trailing_stop.partial_sold = True
                return "SELL_PARTIAL", self.partial_tp_ratio, (
                    f"분할 익절 1차 ({profit_rate:.1%} ≥ {partial_trigger:.1%})"
                )

        # 전량 익절
        take_profit = rp.take_profit if rp else 0.10
        if profit_rate >= take_profit:
            self._last_sell_date[ticker] = current_date
            return "SELL_ALL", 1.0, f"목표 수익 달성 ({profit_rate:.1%})"

        # ── Step 4: MA 이탈 확인 (N일 연속 이탈 시만 매도) ───
        if rp and rp.use_ma_exit and stock_df is not None and len(stock_df) > 0:
            ma_period = rp.ma_exit_period
            confirm_days = rp.ma_exit_confirm_days

            # MA 계산
            if len(stock_df) >= ma_period:
                ma_val = stock_df["Close"].rolling(ma_period).mean().iloc[-1]

                if current_price < ma_val:
                    self._ma_below_days[ticker] = self._ma_below_days.get(ticker, 0) + 1
                else:
                    self._ma_below_days[ticker] = 0  # 리셋

                # 연속 이탈 확인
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
        같은 종목의 재진입 가능 여부 확인 (cooldown 체크)

        [왜 cooldown이 필요한가?]
          손절 직후 같은 종목을 즉시 재매수하면
          같은 하락 추세에서 또 손절이 날 가능성이 높습니다.
          일정 기간 관망 후 재진입하는 것이 합리적입니다.
        """
        last_sell = self._last_sell_date.get(ticker)
        if last_sell is None:
            return True

        days_since_sell = (current_date - last_sell).days
        # 영업일 기준 대략 환산 (0.71배)
        business_days = days_since_sell * 0.71

        return business_days >= self.cooldown_days


# ──────────────────────────────────────────────────────────────
# 포트폴리오 현금 관리
# ──────────────────────────────────────────────────────────────

class CashManager:
    """
    체제에 맞는 현금 비중 유지 관리

    [문제]
      현재 전략: 남은 현금을 모두 투자하려 함
      → 하락장에서도 풀 투자 유지 → 연속 손실

    [개선]
      체제별 목표 현금 비중 설정
      현금이 목표보다 많으면 → 추가 매수 허용
      현금이 목표보다 적으면 → 신규 매수 자제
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
        투자 가능한 금액을 계산합니다.

        [로직]
          현재 현금이 목표 현금보다 많으면 → 초과분만 투자
          목표 현금 이하면 → 신규 투자 금지

        Args:
            cash       : 현재 현금
            total_value: 총 자산
            n_slots    : 투자 가능 슬롯 수

        Returns:
            투자 가능 금액 (슬롯당)
        """
        target_cash = total_value * self.target_cash_ratio
        investable = max(0, cash - target_cash)

        if n_slots <= 0:
            return 0

        return investable / n_slots

    def update_target(self, new_target: float):
        self.target_cash_ratio = new_target


# ──────────────────────────────────────────────────────────────
# 실행 테스트
# ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    from regime_detector import REGIME_PARAMS, Regime

    print("ATR Trailing Stop 시뮬레이션")
    print("-" * 50)

    # 매수가 10,000원, ATR 500원, 배수 2.5 설정
    entry_price = 10_000
    atr = 500
    multiplier = 2.5
    initial_stop = entry_price - atr * multiplier  # = 8,750원

    state = TrailingStopState(
        ticker="TEST",
        entry_price=entry_price,
        atr_at_entry=atr,
        atr_multiplier=multiplier,
        highest_price=entry_price,
        current_stop=initial_stop,
    )

    # 가격 시나리오: 상승 후 하락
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
        ("저변동성", 10_000_000, 50_000, 800),    # 일 변동성 1.6%
        ("중변동성", 10_000_000, 50_000, 2_000),   # 일 변동성 4%
        ("고변동성", 10_000_000, 50_000, 4_000),   # 일 변동성 8%
    ]

    for name, capital, price, atr_val in test_cases:
        shares, amount = sizer.calc_position_size(capital, price, atr_val, 2.5)
        ratio = amount / capital * 100
        print(f"  {name}: {shares}주 ({amount:,.0f}원 = 자본의 {ratio:.1f}%)")
