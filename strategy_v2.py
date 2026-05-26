"""
strategy_v2.py - 개선된 전략: Momentum + Trend Following + Regime-Aware Risk Management

═══════════════════════════════════════════════════════════════════════════
  현재 전략의 핵심 실패 원인 분석
═══════════════════════════════════════════════════════════════════════════

  실패 원인 #1: MA20 Exit의 과민반응 [가장 큰 원인]
  ─────────────────────────────────────────────────
  MA20 이탈 1회로 즉시 매도 → 정상 조정을 "추세 붕괴"로 오인
  결과: "낮게 팔고 더 높게 재진입" 반복

  실패 원인 #2: 고정 손절(-3%)이 변동성 무시
  ──────────────────────────────────────────────
  변동성 높은 종목은 하루 만에 -3% 가능 → 즉시 손절
  실제 추세 붕괴가 아닌 일시적 흔들림

  실패 원인 #3: 시장 체제 무관 동일 파라미터 적용
  ───────────────────────────────────────────────────
  상승장/하락장/횡보장에 동일한 손절선, 진입 기준 → 환경에 부적합

  실패 원인 #4: RSI < 75 필터가 강세주 제외
  ──────────────────────────────────────────────
  강한 추세주는 RSI가 70~80 구간에서 오랫동안 머묾
  → RSI 상한으로 강세주를 모두 제외하는 역효과

  실패 원인 #5: 과도한 현금화 → 상승장 참여 부족
  ────────────────────────────────────────────────
  잦은 손절 → 현금 증가 → 신규 매수 느린 재진입 → 상승 놓침

═══════════════════════════════════════════════════════════════════════════
  개선 포인트 TOP 5
═══════════════════════════════════════════════════════════════════════════

  1. MA20 exit → ATR Trailing Stop으로 교체
     WHY: 변동성에 자동 적응, 추세 중 청산 방지

  2. 고정 손절 → 변동성 비례 손절 (ATR × multiplier)
     WHY: 각 종목의 실제 노이즈 수준에 맞는 손절

  3. 시장 체제 감지 → 체제별 파라미터 자동 전환
     WHY: 상승장엔 공격적으로, 하락장엔 방어적으로

  4. RSI 필터 완화 + ADX 추세 강도 추가
     WHY: RSI 높아도 강한 추세이면 유효, ADX로 추세 강도 확인

  5. 분할 익절 + 재진입 Cooldown
     WHY: 일부 수익 확보하면서 추세 더 탈 기회 유지

═══════════════════════════════════════════════════════════════════════════
  개선된 전략 Pseudo-Code
═══════════════════════════════════════════════════════════════════════════

  FOR each trading_day:

    # 1. 시장 체제 감지
    regime = detect_regime(kospi_data)
    params = get_params(regime)

    # 2. 기존 포지션 관리 (매도 먼저)
    FOR each position in portfolio:
      action, ratio, reason = exit_manager.check_exit(
        ticker, trailing_stop, current_price, atr, ...
      )
      IF action == SELL_ALL:
        execute_sell(100%)
      ELIF action == SELL_PARTIAL:
        execute_sell(50%)  # 분할 익절

    # 3. 신규 매수 (체제가 허용할 때만)
    IF regime != BEAR AND positions < params.max_positions:
      candidates = score_stocks(universe, date=today)
      FOR each candidate (highest score first):
        IF pass_entry_filters(candidate, regime):
          size = calc_position_size(capital, atr, regime)
          execute_buy(size)

  ENTRY FILTERS (v2):
    ✓ 종합 점수 ≥ params.min_score (체제별 다름)
    ✓ MA20 > MA60 (중기 정배열)
    ✓ MA60 > MA120 (장기 정배열)
    ✓ ADX > 20 (추세 확인)
    ✓ 현재가 > MA20
    ✓ RSI ≤ 80 (기존 75에서 완화)  ← 변경
    ✓ 변동성 ≤ 60% (기존 50%에서 완화)  ← 변경
    ✓ 재진입 cooldown 통과
    ✓ 체제가 매수 허용

  EXIT FILTERS (v2):
    ✓ ATR Trailing Stop (핵심)  ← 신규
    ✓ Hard Stop: -max_vol_adjusted_stop  ← 변경
    ✓ MA{params.ma_exit_period} N일 연속 이탈  ← 변경
    ✓ 분할 익절 (+7%, +10%)  ← 신규
    ✓ 목표 수익 달성
    ✓ 최대 보유 기간

═══════════════════════════════════════════════════════════════════════════
  추천 파라미터 범위
═══════════════════════════════════════════════════════════════════════════

  ATR Trailing Stop 배수:
    BULL: 2.5 ~ 3.5  (넓게 → 추세 유지)
    SIDEWAYS: 1.5 ~ 2.5
    BEAR: 1.0 ~ 1.5  (좁게 → 빠른 청산)

  MA Exit 확인 일수:
    2 ~ 4일 (1일은 너무 민감, 5일 이상은 너무 느림)

  ADX 임계값:
    20 ~ 30 (25가 가장 일반적으로 사용)

  RSI 상한:
    78 ~ 82 (기존 75 대신)

  재진입 Cooldown:
    7 ~ 15 영업일
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from datetime import datetime
import logging

from config import config
from feature_engineering import FeatureEngineer
from scoring import StockScorer
from regime_detector import RegimeDetector, Regime, REGIME_PARAMS
from risk_manager import (
    TrailingStopState,
    PositionSizer,
    ExitManager,
    CashManager,
)
from backtest import Trade, PortfolioSnapshot, BacktestResult

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────
# v2 전략 설정
# ──────────────────────────────────────────────────────────────

@dataclass
class StrategyV2Config:
    """
    개선된 전략 파라미터

    [파라미터 선택 근거]
      atr_multiplier_default = 2.5
        → 연구에 의하면 2~3 ATR이 추세추종 전략에 최적 범위
        → 너무 좁으면(1.5): 노이즈에 자주 청산
        → 너무 넓으면(4.0): 수익 반납이 많음

      adx_threshold = 22
        → ADX 25 이상이 교과서적 기준이나
        → 한국 시장 특성상 22 이상부터 유의미한 추세 형성

      rsi_upper = 78
        → 기존 75 → 78로 완화
        → 강세장에서 RSI 75~80 구간 주식 제외 방지

      ma_exit_confirm_days = 2
        → 단 1일 이탈은 무시 (노이즈)
        → 2일 연속 이탈 = 진짜 추세 붕괴 가능성 높음
    """
    # ── Entry 조건 ────────────────────────────────────────
    adx_threshold: float = 22.0          # 추세 확인 ADX 임계값
    rsi_upper: float = 78.0              # RSI 상한 완화 (기존 75)
    max_volatility_annual: float = 0.60  # 연 변동성 상한 완화 (기존 50%)
    min_score: float = 58.0             # 최소 종합 점수 (체제에 따라 override)

    # ── ATR Trailing Stop ─────────────────────────────────
    atr_multiplier_bull: float = 3.0     # 상승장: 넓은 trailing
    atr_multiplier_sideways: float = 2.5 # 횡보장: 중간
    atr_multiplier_bear: float = 1.5     # 하락장: 좁은 trailing
    atr_multiplier_highvol: float = 3.5  # 고변동: 아주 넓은 trailing

    # ── MA Exit ───────────────────────────────────────────
    ma_exit_period_bull: int = 60        # 상승장: MA60 기준 (덜 민감)
    ma_exit_period_default: int = 20     # 기본: MA20

    # ── 분할 익절 ─────────────────────────────────────────
    enable_partial_tp: bool = True
    partial_tp_trigger: float = 0.70     # 목표 수익의 70%에서 1차 익절
    partial_tp_ratio: float = 0.50       # 1차 익절 시 보유의 50% 매도

    # ── 재진입 Cooldown ───────────────────────────────────
    cooldown_days: int = 10              # 손절 후 N 영업일 재진입 금지

    # ── 포지션 사이징 ─────────────────────────────────────
    target_risk_per_trade: float = 0.008  # 거래당 목표 리스크 (자본 0.8%)
    max_position_ratio: float = 0.20
    min_position_ratio: float = 0.03


# ──────────────────────────────────────────────────────────────
# v2 포지션 (Trailing Stop 포함)
# ──────────────────────────────────────────────────────────────

@dataclass
class PositionV2:
    """개선된 포지션 (trailing stop 상태 포함)"""
    ticker: str
    entry_price: float
    entry_date: pd.Timestamp
    shares: int
    cost: float
    trailing_stop: TrailingStopState


# ──────────────────────────────────────────────────────────────
# v2 백테스트 엔진
# ──────────────────────────────────────────────────────────────

class BacktestEngineV2:
    """
    개선된 백테스트 엔진

    기존 BacktestEngine과의 차이:
      - 시장 체제 감지 → 체제별 파라미터 자동 변환
      - ATR Trailing Stop (MA20 단순 exit 대체)
      - 변동성 비례 포지션 사이징
      - 분할 익절 지원
      - 재진입 Cooldown
      - MA exit N일 연속 확인
    """

    def __init__(
        self,
        universe_data: Dict[str, pd.DataFrame],
        market_data: pd.DataFrame,
        cfg=None,
        v2cfg: StrategyV2Config = None,
    ):
        self.universe_data = universe_data
        self.market_data = market_data
        self.cfg = cfg or config
        self.v2cfg = v2cfg or StrategyV2Config()

        # 모듈 초기화
        self.fe = FeatureEngineer(cfg)
        self.scorer = StockScorer(cfg)
        self.regime_detector = RegimeDetector()
        self.position_sizer = PositionSizer(
            target_risk_per_trade=self.v2cfg.target_risk_per_trade,
            max_position_ratio=self.v2cfg.max_position_ratio,
        )
        # ExitManager는 체제가 바뀔 때마다 파라미터 업데이트
        self.exit_manager = ExitManager(
            regime_params=REGIME_PARAMS[Regime.SIDEWAYS],
            enable_partial_tp=self.v2cfg.enable_partial_tp,
            partial_tp_ratio=self.v2cfg.partial_tp_ratio,
            partial_tp_trigger=self.v2cfg.partial_tp_trigger,
            cooldown_days=self.v2cfg.cooldown_days,
        )
        self.cash_manager = CashManager(target_cash_ratio=0.10)

        # 포트폴리오 상태
        self.cash = self.cfg.portfolio.initial_capital
        self.positions: Dict[str, PositionV2] = {}

        # 기록
        self.trades: List[Trade] = []
        self.portfolio_history: List[PortfolioSnapshot] = []
        self.regime_history: List[Tuple[pd.Timestamp, Regime]] = []

        # 특징 생성
        logger.info("특징 생성 중 (v2)...")
        self.featured_data = self.fe.process_universe(universe_data)
        logger.info(f"특징 생성 완료: {len(self.featured_data)}개 종목")

        # 시장 체제 시계열 사전 계산
        logger.info("시장 체제 사전 분류 중...")
        self._regime_series = self.regime_detector.detect(market_data)

    # ── ATR 조회 헬퍼 ──────────────────────────────────────

    def _get_atr(self, ticker: str, date: pd.Timestamp) -> float:
        """특정 날짜의 ATR을 가져옵니다."""
        df = self.featured_data.get(ticker)
        if df is None:
            return 0.0
        df_at = df[df.index <= date]
        if df_at.empty:
            return 0.0
        atr = df_at["atr_14"].iloc[-1]
        return float(atr) if not pd.isna(atr) else df_at["Close"].iloc[-1] * 0.02

    def _get_atr_multiplier(self, regime: Regime) -> float:
        """체제별 ATR trailing stop 배수 반환"""
        v2 = self.v2cfg
        mapping = {
            Regime.BULL: v2.atr_multiplier_bull,
            Regime.BEAR: v2.atr_multiplier_bear,
            Regime.SIDEWAYS: v2.atr_multiplier_sideways,
            Regime.HIGH_VOL: v2.atr_multiplier_highvol,
        }
        return mapping.get(regime, v2.atr_multiplier_sideways)

    # ── 진입 필터 (v2) ─────────────────────────────────────

    def _check_entry_v2(
        self,
        ticker: str,
        score: float,
        current_date: pd.Timestamp,
        regime: Regime,
        regime_params,
        market_df: pd.DataFrame,
    ) -> Tuple[bool, str]:
        """
        개선된 매수 진입 필터

        v1 대비 변경 사항:
          - ADX 추세 강도 필터 추가
          - RSI 상한 완화 (75 → 78)
          - 변동성 상한 완화 (50% → 60%)
          - 재진입 Cooldown 체크 추가
          - 체제별 최소 점수 사용
        """
        v2 = self.v2cfg
        df = self.featured_data.get(ticker)
        if df is None:
            return False, "데이터 없음"

        df_at = df[df.index <= current_date]
        if len(df_at) < 60:
            return False, "데이터 부족"

        # ── 재진입 Cooldown 체크 ──────────────────────────
        if not self.exit_manager.can_enter(ticker, current_date):
            return False, f"Cooldown 기간 중"

        last = df_at.iloc[-1]

        # ── 체제별 최소 점수 ──────────────────────────────
        min_score = regime_params.min_score_threshold
        if score < min_score:
            return False, f"점수 부족 ({score:.1f} < {min_score})"

        # ── 시장 필터 ──────────────────────────────────────
        scfg = self.cfg.strategy
        if scfg.use_market_filter and len(market_df) >= 20:
            mkt_ma20 = market_df["Close"].rolling(20).mean().iloc[-1]
            if market_df["Close"].iloc[-1] < mkt_ma20:
                return False, "시장 하락 추세"

        # ── MA 정배열 (중장기) ────────────────────────────
        ma20 = last.get("MA20", np.nan)
        ma60 = last.get("MA60", np.nan)
        ma120 = last.get("MA120", np.nan)

        if not pd.isna(ma20) and not pd.isna(ma60) and ma20 <= ma60:
            return False, "MA 역배열 (MA20 < MA60)"

        if not pd.isna(ma60) and not pd.isna(ma120) and ma60 <= ma120:
            return False, "MA 역배열 (MA60 < MA120)"

        # ── 현재가 > MA20 ─────────────────────────────────
        if not pd.isna(ma20) and last["Close"] <= ma20:
            return False, "현재가 MA20 아래"

        # ── ADX 추세 강도 확인 (신규) ─────────────────────
        adx = last.get("adx", np.nan) if "adx" in df_at.columns else np.nan
        if not pd.isna(adx) and adx < v2.adx_threshold:
            return False, f"ADX 추세 약함 ({adx:.1f} < {v2.adx_threshold})"

        # ── RSI 상한 완화 (75 → 78) ───────────────────────
        rsi = last.get("rsi", np.nan)
        if not pd.isna(rsi) and rsi > v2.rsi_upper:
            return False, f"RSI 과매수 ({rsi:.1f} > {v2.rsi_upper})"

        # ── 변동성 필터 완화 (50% → 60%) ──────────────────
        vol = last.get("volatility_annual", np.nan)
        if not pd.isna(vol) and vol > v2.max_volatility_annual:
            return False, f"변동성 과다 ({vol:.1%})"

        return True, "v2 조건 충족"

    # ── 핵심: 백테스트 실행 ────────────────────────────────

    def run(self) -> BacktestResult:
        """v2 백테스트 실행"""
        all_dates = sorted(set().union(*[set(df.index) for df in self.featured_data.values()]))

        logger.info(f"v2 백테스트 시작: {all_dates[0].date()} ~ {all_dates[-1].date()} ({len(all_dates)}일)")

        for i, current_date in enumerate(all_dates):
            date_data = self._get_price_at_date(current_date)
            market_at_date = self.market_data[self.market_data.index <= current_date]

            if not date_data:
                continue

            # ── 현재 체제 조회 ─────────────────────────────
            regime_at_date = self._regime_series[self._regime_series.index <= current_date]
            if regime_at_date.empty:
                current_regime = Regime.SIDEWAYS
            else:
                current_regime = regime_at_date.iloc[-1]

            regime_params = REGIME_PARAMS[current_regime]

            # ExitManager 파라미터 업데이트
            self.exit_manager.update_regime(regime_params)
            self.cash_manager.update_target(regime_params.target_cash_ratio)

            self.regime_history.append((current_date, current_regime))

            # ── 기존 포지션 매도 처리 ──────────────────────
            self._process_sells_v2(date_data, current_date)

            # ── 시장 급락 체크 ──────────────────────────────
            if self._is_market_crash(market_at_date):
                self._emergency_sell_all(date_data, current_date)
                self._record_snapshot(current_date, date_data, current_regime)
                continue

            # ── 신규 매수 ──────────────────────────────────
            if (
                regime_params.allow_new_entries and
                len(self.positions) < regime_params.max_positions
            ):
                score_df = self.scorer.score_all(
                    {t: df for t, df in self.featured_data.items()
                     if t not in self.positions},
                    date=current_date,
                )
                if not score_df.empty:
                    top_stocks = self.scorer.get_top_stocks(score_df)
                    self._process_buys_v2(
                        top_stocks, date_data, market_at_date,
                        current_date, current_regime, regime_params
                    )

            # ── 스냅샷 기록 ────────────────────────────────
            self._record_snapshot(current_date, date_data, current_regime)

            if i % max(1, len(all_dates) // 10) == 0:
                total = self._calc_total_value(date_data)
                logger.info(
                    f"  {i/len(all_dates)*100:.0f}% | {current_date.date()} | "
                    f"총자산: {total:,.0f}원 | 종목: {len(self.positions)}개 | "
                    f"체제: {current_regime.value}"
                )

        logger.info("v2 백테스트 완료")
        return BacktestResult(
            portfolio_history=self.portfolio_history,
            trades=self.trades,
            initial_capital=self.cfg.portfolio.initial_capital,
            market_data=self.market_data,
        )

    def _process_buys_v2(
        self,
        top_stocks: pd.DataFrame,
        date_data: Dict[str, float],
        market_data: pd.DataFrame,
        current_date: pd.Timestamp,
        regime: Regime,
        regime_params,
    ):
        """v2 매수 처리"""
        pcfg = self.cfg.portfolio
        total_value = self._calc_total_value(date_data)
        slots = regime_params.max_positions - len(self.positions)

        # 투자 가능 금액 계산 (현금 관리 반영)
        investable = self.cash_manager.get_investable_amount(
            self.cash, total_value, slots
        )

        if investable < 10_000:  # 최소 투자 금액
            return

        atr_multiplier = self._get_atr_multiplier(regime)

        for ticker, row in top_stocks.iterrows():
            if slots <= 0 or self.cash < 100_000:
                break

            if ticker not in date_data:
                continue

            current_price = date_data[ticker]
            current_atr = self._get_atr(ticker, current_date)

            # v2 진입 필터
            ok, reason = self._check_entry_v2(
                ticker, row["total_score"], current_date,
                regime, regime_params, market_data
            )
            if not ok:
                continue

            # 변동성 비례 포지션 사이징
            shares, invest_amount = self.position_sizer.calc_position_size(
                capital=self.cash,
                current_price=current_price,
                atr=current_atr if current_atr > 0 else current_price * 0.02,
                atr_stop_multiplier=atr_multiplier,
                regime_multiplier=regime_params.position_size_multiplier,
            )

            # 투자 가능 금액 한도 적용
            if invest_amount > investable:
                shares = int(investable / current_price)
                invest_amount = shares * current_price

            if shares <= 0:
                continue

            # 수수료 포함 총 비용
            price_with_slip = current_price * (1 + pcfg.slippage)
            cost = shares * price_with_slip
            fee = cost * pcfg.commission
            total_cost = cost + fee

            if total_cost > self.cash:
                continue

            # Trailing Stop 초기화
            initial_stop = price_with_slip - current_atr * atr_multiplier
            trailing_stop = TrailingStopState(
                ticker=ticker,
                entry_price=price_with_slip,
                atr_at_entry=current_atr,
                atr_multiplier=atr_multiplier,
                highest_price=price_with_slip,
                current_stop=initial_stop,
            )

            # 포지션 추가
            self.cash -= total_cost
            self.positions[ticker] = PositionV2(
                ticker=ticker,
                entry_price=price_with_slip,
                entry_date=current_date,
                shares=shares,
                cost=total_cost,
                trailing_stop=trailing_stop,
            )

            self.trades.append(Trade(
                ticker=ticker, trade_type="BUY",
                date=current_date, price=price_with_slip, shares=shares,
                amount=cost, fee=fee, profit=0.0,
                reason=f"v2|{regime.value}|점수:{row['total_score']:.1f}",
            ))

            slots -= 1
            logger.debug(f"  [v2] 매수: {ticker} | {regime.value} | stop: {initial_stop:,.0f}")

    def _process_sells_v2(self, date_data: Dict[str, float], current_date: pd.Timestamp):
        """v2 매도 처리 (Trailing Stop + 분할 익절)"""
        to_sell = []
        to_partial = []

        for ticker, pos in list(self.positions.items()):
            if ticker not in date_data:
                to_sell.append((ticker, "데이터 없음", 1.0))
                continue

            current_price = date_data[ticker]
            current_atr = self._get_atr(ticker, current_date)
            df_at = self.featured_data.get(ticker)
            if df_at is not None:
                df_at = df_at[df_at.index <= current_date]

            action, ratio, reason = self.exit_manager.check_exit(
                ticker=ticker,
                trailing_stop=pos.trailing_stop,
                current_price=current_price,
                current_atr=current_atr,
                stock_df=df_at,
                current_date=current_date,
                entry_price=pos.entry_price,
            )

            if action == "SELL_ALL":
                to_sell.append((ticker, reason, 1.0))
            elif action == "SELL_PARTIAL":
                to_partial.append((ticker, reason, ratio))

        for ticker, reason, ratio in to_sell:
            self._execute_sell_v2(ticker, date_data.get(ticker, 0), current_date, reason, ratio=1.0)

        for ticker, reason, ratio in to_partial:
            self._execute_sell_v2(ticker, date_data.get(ticker, 0), current_date, reason, ratio=ratio)

    def _execute_sell_v2(
        self,
        ticker: str,
        current_price: float,
        current_date: pd.Timestamp,
        reason: str,
        ratio: float = 1.0,
    ):
        """분할 매도 지원 매도 실행"""
        if ticker not in self.positions:
            return

        pos = self.positions[ticker]
        pcfg = self.cfg.portfolio
        sell_price = current_price * (1 - pcfg.slippage)

        # 매도 수량 계산 (분할 매도 시 비율 적용)
        sell_shares = max(1, int(pos.shares * ratio))

        gross_revenue = sell_shares * sell_price
        fee = gross_revenue * pcfg.commission
        tax = gross_revenue * pcfg.tax
        net_revenue = gross_revenue - fee - tax

        # 비례 원가
        cost_ratio = sell_shares / pos.shares
        sell_cost = pos.cost * cost_ratio
        profit = net_revenue - sell_cost
        profit_rate = profit / sell_cost

        self.cash += net_revenue

        if ratio >= 1.0 or sell_shares >= pos.shares:
            # 전량 매도
            del self.positions[ticker]
        else:
            # 분할 매도 후 잔여 포지션 유지
            remaining_shares = pos.shares - sell_shares
            remaining_cost = pos.cost * (1 - cost_ratio)
            self.positions[ticker] = PositionV2(
                ticker=ticker,
                entry_price=pos.entry_price,
                entry_date=pos.entry_date,
                shares=remaining_shares,
                cost=remaining_cost,
                trailing_stop=pos.trailing_stop,
            )

        self.trades.append(Trade(
            ticker=ticker, trade_type="SELL",
            date=current_date, price=sell_price,
            shares=sell_shares, amount=gross_revenue,
            fee=fee + tax, profit=profit, profit_rate=profit_rate,
            reason=reason,
        ))

    def _emergency_sell_all(self, date_data, current_date):
        for ticker in list(self.positions.keys()):
            price = date_data.get(ticker, 0)
            if price > 0:
                self._execute_sell_v2(ticker, price, current_date, "시장 급락 긴급 청산")

    def _get_price_at_date(self, date):
        result = {}
        for ticker, df in self.featured_data.items():
            if date in df.index:
                result[ticker] = float(df.loc[date, "Close"])
        return result

    def _calc_total_value(self, date_data):
        pos_val = sum(
            p.shares * date_data.get(t, p.entry_price)
            for t, p in self.positions.items()
        )
        return self.cash + pos_val

    def _record_snapshot(self, date, date_data, regime=None):
        pos_val = sum(
            p.shares * date_data.get(t, p.entry_price)
            for t, p in self.positions.items()
        )
        self.portfolio_history.append(PortfolioSnapshot(
            date=date,
            cash=self.cash,
            positions_value=pos_val,
            total_value=self.cash + pos_val,
            num_positions=len(self.positions),
        ))

    def _is_market_crash(self, market_data):
        if len(market_data) < 5:
            return False
        threshold = self.cfg.portfolio.market_crash_threshold
        recent_return = market_data["Close"].pct_change(5).iloc[-1]
        return recent_return < threshold

    def get_regime_distribution(self) -> pd.DataFrame:
        """백테스트 중 체제 분포 요약"""
        if not self.regime_history:
            return pd.DataFrame()
        regime_series = pd.Series(
            [r.value for _, r in self.regime_history],
            index=[d for d, _ in self.regime_history],
        )
        counts = regime_series.value_counts()
        total = len(regime_series)
        return pd.DataFrame({
            "일수": counts,
            "비율": (counts / total * 100).round(1),
        })


# ──────────────────────────────────────────────────────────────
# v1 vs v2 성과 비교 함수
# ──────────────────────────────────────────────────────────────

def compare_strategies(result_v1, result_v2):
    """
    v1과 v2 전략 성과를 비교 출력합니다.
    """
    import pandas as pd

    metrics = {
        "총 수익률": (
            f"{result_v1.total_return:+.2%}",
            f"{result_v2.total_return:+.2%}",
        ),
        "CAGR": (
            f"{result_v1.cagr:+.2%}",
            f"{result_v2.cagr:+.2%}",
        ),
        "샤프 비율": (
            f"{result_v1.sharpe_ratio:.2f}",
            f"{result_v2.sharpe_ratio:.2f}",
        ),
        "최대낙폭(MDD)": (
            f"{result_v1.max_drawdown:.2%}",
            f"{result_v2.max_drawdown:.2%}",
        ),
        "승률": (
            f"{result_v1.win_rate:.1%}",
            f"{result_v2.win_rate:.1%}",
        ),
        "손익비": (
            f"{result_v1.profit_factor:.2f}",
            f"{result_v2.profit_factor:.2f}",
        ),
        "KOSPI 대비": (
            f"{result_v1.total_return - result_v1.kospi_return:+.2%}",
            f"{result_v2.total_return - result_v2.kospi_return:+.2%}",
        ),
        "총 거래 횟수": (
            str(len(result_v1.trades_df[result_v1.trades_df["trade_type"] == "SELL"]) if not result_v1.trades_df.empty else 0),
            str(len(result_v2.trades_df[result_v2.trades_df["trade_type"] == "SELL"]) if not result_v2.trades_df.empty else 0),
        ),
    }

    print("\n" + "=" * 60)
    print("  v1 기존 전략  vs  v2 개선 전략  성과 비교")
    print("=" * 60)
    print(f"  {'지표':<18} {'v1 (기존)':>12} {'v2 (개선)':>12}  {'변화':>8}")
    print("-" * 60)
    for metric, (v1_val, v2_val) in metrics.items():
        print(f"  {metric:<18} {v1_val:>12} {v2_val:>12}")
    print("=" * 60)


# ──────────────────────────────────────────────────────────────
# 실행 테스트 (v1 vs v2 비교)
# ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    from backtest import BacktestEngine
    from config import Config

    cfg = Config()
    n_days = 800
    dates = pd.date_range("2022-01-03", periods=n_days, freq="B")

    # ── 재현 가능한 시드 (numpy Generator 사용) ──────────
    rng = np.random.default_rng(2024)

    # ── 종목 생성 (강상승 12 / 약상승 10 / 횡보 5 / 하락 3) ──
    universe = {}
    patterns = ([(0.0007, 0.009)] * 12 + [(0.0003, 0.010)] * 10 +
                [(0.0001, 0.009)] * 5 + [(-0.0002, 0.012)] * 3)
    for i, (trend, vol) in enumerate(patterns):
        ret = trend + rng.standard_normal(n_days) * vol
        price = 30000 * np.exp(np.cumsum(ret))
        df = pd.DataFrame({
            "Open":   price * (1 - rng.uniform(0, 0.003, n_days)),
            "High":   price * (1 + rng.uniform(0.002, 0.010, n_days)),
            "Low":    price * (1 - rng.uniform(0.002, 0.010, n_days)),
            "Close":  price,
            "Volume": rng.integers(600_000, 3_000_000, n_days),
        }, index=dates)
        universe[f"A{i+1:05d}"] = df

    # ── KOSPI 지수 (전반 상승 / 중간 조정 / 후반 상승) ──
    k = np.zeros(n_days)
    k[:300]  = 0.0006 + rng.standard_normal(300) * 0.006   # 상승
    k[300:500] = -0.0003 + rng.standard_normal(200) * 0.009  # 조정
    k[500:]  = 0.0007 + rng.standard_normal(300) * 0.007   # 상승
    kospi_price = 2500 * np.exp(np.cumsum(k))
    market_data = pd.DataFrame({
        "Open": kospi_price * 0.999, "High": kospi_price * 1.004,
        "Low":  kospi_price * 0.996, "Close": kospi_price,
        "Volume": np.zeros(n_days),
    }, index=dates)

    print("=" * 60)
    print("  v1 기존 전략 백테스트 중...")
    print("=" * 60)
    engine_v1 = BacktestEngine(universe, market_data, cfg)
    result_v1 = engine_v1.run()

    print("\n" + "=" * 60)
    print("  v2 개선 전략 백테스트 중...")
    print("=" * 60)
    engine_v2 = BacktestEngineV2(universe, market_data, cfg)
    result_v2 = engine_v2.run()

    print("\n[v1 기존 전략 결과]")
    print(result_v1.summary())

    print("\n[v2 개선 전략 결과]")
    print(result_v2.summary())

    compare_strategies(result_v1, result_v2)

    print("\n[v2 시장 체제 분포]")
    print(engine_v2.get_regime_distribution())
