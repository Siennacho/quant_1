"""
strategy_v2.py - Improved strategy: Momentum + Trend + Regime-Aware Risk
                 개선 전략: Momentum + Trend Following + Regime-Aware Risk Management

═══════════════════════════════════════════════════════════════════════════
  v1 failure analysis / v1 핵심 실패 원인
═══════════════════════════════════════════════════════════════════════════

  #1 MA20 exit too sensitive → normal pullbacks trigger sell / MA20 이탈 즉시 매도 → 정상 조정을 추세 붕괴로 오인
  #2 Fixed -3% stop ignores volatility / 고정 손절이 변동성 무시
  #3 Same params in all regimes / 체제 무관 동일 파라미터
  #4 RSI < 75 excludes strong trends / RSI 필터가 강세주 제외
  #5 Frequent stops → cash drag in bull markets / 과도한 현금화

═══════════════════════════════════════════════════════════════════════════
  v2 improvements TOP 5 / 개선 포인트 TOP 5
═══════════════════════════════════════════════════════════════════════════

  1. ATR trailing stop (replaces MA20 exit) / ATR 트레일링 스탑 (MA20 exit 대체)
  2. Volatility-proportional stop (ATR × multiplier) / 변동성 비례 손절
  3. Regime detection → auto param switch / 시장 체제별 파라미터 자동 전환
  4. Relaxed RSI + ADX trend filter / RSI 완화 + ADX 추세 강도 필터
  5. Partial take-profit + re-entry cooldown / 분할 익절 + 재진입 Cooldown

═══════════════════════════════════════════════════════════════════════════
  Recommended ranges / 추천 파라미터 범위
═══════════════════════════════════════════════════════════════════════════

  ATR trailing: BULL 2.5–3.5 | SIDEWAYS 1.5–2.5 | BEAR 1.0–1.5 / ATR trailing: 상승 2.5–3.5 | 횡보 1.5–2.5 | 하락 1.0–1.5
  MA exit confirm: 2–4 days / MA Exit 확인: 2~4일
  ADX threshold: 20–30 (25 typical) / ADX 임계값: 20~30
  RSI cap: 78–82 / RSI 상한: 78~82
  Re-entry cooldown: 7–15 trading days / 재진입: 7~15 영업일
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from datetime import datetime
import logging

from config import config
from feature_engineering import FeatureEngineer
from scoring import StockScorer, SectorLimiter
from regime_detector import RegimeDetector, Regime, REGIME_PARAMS
from risk_manager import (
    TrailingStopState,
    PositionSizer,
    ExitManager,
    CashManager,
)
from backtest import PortfolioSnapshot, BacktestResult, BacktestEngine, print_comparison_table
from execution import (
    Trade,
    PendingOrder,
    TransactionCostCalculator,
    build_trade_record,
    compute_avg_daily_turnover,
    get_execution_raw_price,
    next_trading_date,
)

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────
# v2 strategy config / v2 전략 설정
# ──────────────────────────────────────────────────────────────

@dataclass
class StrategyV2Config:
    """
    Improved strategy parameters / 개선된 전략 파라미터

    [Parameter rationale / 파라미터 선택 근거]
      atr_multiplier_default = 2.5
        → Research suggests 2–3 ATR is optimal for trend-following /
        → 연구에 의하면 2~3 ATR이 추세추종 전략에 최적 범위
        → Too tight (1.5): frequent noise exits /
        → 너무 좁으면(1.5): 노이즈에 자주 청산
        → Too wide (4.0): give back too much profit /
        → 너무 넓으면(4.0): 수익 반납이 많음

      adx_threshold = 22
        → Textbook ADX ≥25, but Korean market trends form meaningfully from 22 /
        → ADX 25 이상이 교과서적 기준이나 한국 시장 특성상 22 이상부터 유의미한 추세 형성

      rsi_upper = 78
        → Relaxed from 75 → 78 to avoid excluding strong bull names /
        → 기존 75 → 78로 완화, 강세장에서 RSI 75~80 구간 주식 제외 방지

      ma_exit_confirm_days = 2
        → Ignore single-day break (noise); 2-day break = likely trend failure /
        → 단 1일 이탈은 무시 (노이즈), 2일 연속 이탈 = 진짜 추세 붕괴 가능성 높음
    """
    # ── Entry conditions / Entry 조건 ────────────────────────
    adx_threshold: float = 22.0          # ADX trend threshold / 추세 확인 ADX 임계값
    rsi_upper: float = 78.0              # RSI upper cap (was 75) / RSI 상한 완화 (기존 75)
    max_volatility_annual: float = 0.60  # Annual vol cap (was 50%) / 연 변동성 상한 완화 (기존 50%)
    min_score: float = 58.0             # Min composite score (regime may override) / 최소 종합 점수 (체제에 따라 override)

    # ── ATR Trailing Stop / ATR 트레일링 스탑 ─────────────────────────────────
    atr_multiplier_bull: float = 3.0     # Bull: wide trailing / 상승장: 넓은 trailing
    atr_multiplier_sideways: float = 2.5 # Sideways: medium / 횡보장: 중간
    atr_multiplier_bear: float = 1.5     # Bear: tight trailing / 하락장: 좁은 trailing
    atr_multiplier_highvol: float = 3.5  # High vol: very wide trailing / 고변동: 아주 넓은 trailing

    # ── MA Exit / MA 이탈 exit ───────────────────────────────────────────
    ma_exit_period_bull: int = 60        # Bull: MA60 (less sensitive) / 상승장: MA60 기준 (덜 민감)
    ma_exit_period_default: int = 20     # Default: MA20 / 기본: MA20

    # ── Partial take-profit / 분할 익절 ─────────────────────────────────────────
    enable_partial_tp: bool = True
    partial_tp_trigger: float = 0.70     # 1st TP at 70% of target / 목표 수익의 70%에서 1차 익절
    partial_tp_ratio: float = 0.50       # Sell 50% on 1st TP / 1차 익절 시 보유의 50% 매도

    # ── Re-entry cooldown / 재진입 Cooldown ───────────────────────────────────
    cooldown_days: int = 10              # No re-entry for N business days after stop / 손절 후 N 영업일 재진입 금지

    # ── Position sizing / 포지션 사이징 ─────────────────────────────────────
    target_risk_per_trade: float = 0.008  # Target risk per trade (0.8% of capital) / 거래당 목표 리스크 (자본 0.8%)
    max_position_ratio: float = 0.20
    min_position_ratio: float = 0.03


# ──────────────────────────────────────────────────────────────
# v2 position (with trailing stop) / v2 포지션 (Trailing Stop 포함)
# ──────────────────────────────────────────────────────────────

@dataclass
class PositionV2:
    """Improved position with trailing stop state / 개선된 포지션 (trailing stop 상태 포함)"""
    ticker: str
    entry_price: float
    entry_date: pd.Timestamp
    shares: int
    cost: float
    trailing_stop: TrailingStopState


# ──────────────────────────────────────────────────────────────
# v2 backtest engine / v2 백테스트 엔진
# ──────────────────────────────────────────────────────────────

class BacktestEngineV2:
    """
    Improved backtest engine /
    개선된 백테스트 엔진

    Differences from BacktestEngine / 기존 BacktestEngine과의 차이:
      - Regime detection → auto param switch by regime /
        시장 체제 감지 → 체제별 파라미터 자동 변환
      - ATR trailing stop (replaces simple MA20 exit) /
        ATR Trailing Stop (MA20 단순 exit 대체)
      - Volatility-proportional position sizing /
        변동성 비례 포지션 사이징
      - Partial take-profit support / 분할 익절 지원
      - Re-entry cooldown / 재진입 Cooldown
      - MA exit requires N consecutive days below MA /
        MA exit N일 연속 확인
    """

    def __init__(
        self,
        universe_data: Dict[str, pd.DataFrame],
        market_data: pd.DataFrame,
        cfg=None,
        v2cfg: StrategyV2Config = None,
        apply_costs: bool = True,
        sector_map: Optional[Dict[str, str]] = None,
        name_map: Optional[Dict[str, str]] = None,
    ):
        self.universe_data = universe_data
        self.market_data = market_data
        self.cfg = cfg or config
        self.v2cfg = v2cfg or StrategyV2Config()
        self.apply_costs = apply_costs

        pcfg = self.cfg.portfolio
        self.cost_calc = TransactionCostCalculator(
            commission=pcfg.commission,
            tax=pcfg.tax,
            base_slippage=pcfg.slippage,
            low_liquidity_slippage=pcfg.low_liquidity_slippage,
            low_liquidity_threshold_won=pcfg.low_liquidity_threshold_won,
            apply_costs=apply_costs,
        )

        self.sector_map = sector_map or {}
        self.name_map = name_map or {}
        self.sector_limiter = SectorLimiter(
            sector_map=self.sector_map,
            max_per_sector=self.cfg.scoring.max_sector_positions,
            name_map=self.name_map,
        )

        # Module init / 모듈 초기화
        self.fe = FeatureEngineer(cfg)
        self.scorer = StockScorer(cfg)
        self.regime_detector = RegimeDetector()
        self.position_sizer = PositionSizer(
            target_risk_per_trade=self.v2cfg.target_risk_per_trade,
            max_position_ratio=self.v2cfg.max_position_ratio,
        )
        self.exit_manager = ExitManager(
            regime_params=REGIME_PARAMS[Regime.SIDEWAYS],
            enable_partial_tp=self.v2cfg.enable_partial_tp,
            partial_tp_ratio=self.v2cfg.partial_tp_ratio,
            partial_tp_trigger=self.v2cfg.partial_tp_trigger,
            cooldown_days=self.v2cfg.cooldown_days,
        )
        self.cash_manager = CashManager(target_cash_ratio=0.10)

        self.cash = self.cfg.portfolio.initial_capital
        self.positions: Dict[str, PositionV2] = {}
        self.pending_orders: List[PendingOrder] = []
        self.trades: List[Trade] = []
        self.portfolio_history: List[PortfolioSnapshot] = []
        self.regime_history: List[Tuple[pd.Timestamp, Regime]] = []

        self.turnover_cache: Dict[str, float] = {
            t: compute_avg_daily_turnover(df) for t, df in universe_data.items()
        }

        logger.info("특징 생성 중 (v2)...")
        self.featured_data = self.fe.process_universe(universe_data)
        logger.info(f"특징 생성 완료: {len(self.featured_data)}개 종목")

        all_dates: set = set()
        for df in self.featured_data.values():
            all_dates.update(df.index.tolist())
        self.all_dates: List[pd.Timestamp] = sorted(all_dates)

        logger.info("시장 체제 사전 분류 중...")
        self._regime_series = self.regime_detector.detect(market_data)

    # ── ATR lookup helper / ATR 조회 헬퍼 ──────────────────────────────────────

    def _get_atr(self, ticker: str, date: pd.Timestamp) -> float:
        """Return ATR on a given date / 특정 날짜의 ATR을 가져옵니다."""
        df = self.featured_data.get(ticker)
        if df is None:
            return 0.0
        df_at = df[df.index <= date]
        if df_at.empty:
            return 0.0
        atr = df_at["atr_14"].iloc[-1]
        return float(atr) if not pd.isna(atr) else df_at["Close"].iloc[-1] * 0.02

    def _get_atr_multiplier(self, regime: Regime) -> float:
        """Return ATR trailing stop multiplier by regime / 체제별 ATR trailing stop 배수 반환"""
        v2 = self.v2cfg
        mapping = {
            Regime.BULL: v2.atr_multiplier_bull,
            Regime.BEAR: v2.atr_multiplier_bear,
            Regime.SIDEWAYS: v2.atr_multiplier_sideways,
            Regime.HIGH_VOL: v2.atr_multiplier_highvol,
        }
        return mapping.get(regime, v2.atr_multiplier_sideways)

    # ── Entry filter (v2) / 진입 필터 (v2) ─────────────────────────────────────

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
        Improved buy entry filter / 개선된 매수 진입 필터

        Changes vs v1 / v1 대비 변경 사항:
          - ADX trend strength filter added / ADX 추세 강도 필터 추가
          - RSI cap relaxed (75 → 78) / RSI 상한 완화 (75 → 78)
          - Vol cap relaxed (50% → 60%) / 변동성 상한 완화 (50% → 60%)
          - Re-entry cooldown check / 재진입 Cooldown 체크 추가
          - Regime-specific min score / 체제별 최소 점수 사용
        """
        v2 = self.v2cfg
        df = self.featured_data.get(ticker)
        if df is None:
            return False, "데이터 없음"

        df_at = df[df.index <= current_date]
        if len(df_at) < 60:
            return False, "데이터 부족"

        # ── Re-entry cooldown check / 재진입 Cooldown 체크 ──────────────────────────
        if not self.exit_manager.can_enter(ticker, current_date):
            return False, f"Cooldown 기간 중"

        last = df_at.iloc[-1]

        # ── Regime-specific min score / 체제별 최소 점수 ──────────────────────────────
        min_score = regime_params.min_score_threshold
        if score < min_score:
            return False, f"점수 부족 ({score:.1f} < {min_score})"

        # ── Market filter / 시장 필터 ──────────────────────────────────────
        scfg = self.cfg.strategy
        if scfg.use_market_filter and len(market_df) >= 20:
            mkt_ma20 = market_df["Close"].rolling(20).mean().iloc[-1]
            if market_df["Close"].iloc[-1] < mkt_ma20:
                return False, "시장 하락 추세"

        # ── MA bullish alignment (medium/long) / MA 정배열 (중장기) ────────────────────────────
        ma20 = last.get("MA20", np.nan)
        ma60 = last.get("MA60", np.nan)
        ma120 = last.get("MA120", np.nan)

        if not pd.isna(ma20) and not pd.isna(ma60) and ma20 <= ma60:
            return False, "MA 역배열 (MA20 < MA60)"

        if not pd.isna(ma60) and not pd.isna(ma120) and ma60 <= ma120:
            return False, "MA 역배열 (MA60 < MA120)"

        # ── Price > MA20 / 현재가 > MA20 ─────────────────────────────────
        if not pd.isna(ma20) and last["Close"] <= ma20:
            return False, "현재가 MA20 아래"

        # ── ADX trend strength (new) / ADX 추세 강도 확인 (신규) ─────────────────────
        adx = last.get("adx", np.nan) if "adx" in df_at.columns else np.nan
        if not pd.isna(adx) and adx < v2.adx_threshold:
            return False, f"ADX 추세 약함 ({adx:.1f} < {v2.adx_threshold})"

        # ── Relaxed RSI cap (75 → 78) / RSI 상한 완화 (75 → 78) ───────────────────────
        rsi = last.get("rsi", np.nan)
        if not pd.isna(rsi) and rsi > v2.rsi_upper:
            return False, f"RSI 과매수 ({rsi:.1f} > {v2.rsi_upper})"

        # ── Relaxed vol filter (50% → 60%) / 변동성 필터 완화 (50% → 60%) ──────────────────
        vol = last.get("volatility_annual", np.nan)
        if not pd.isna(vol) and vol > v2.max_volatility_annual:
            return False, f"변동성 과다 ({vol:.1%})"

        return True, "v2 조건 충족"

    # ── Core: run backtest / 핵심: 백테스트 실행 ────────────────────────────────

    def run(self) -> BacktestResult:
        """Run v2 backtest (signal=close, fill=next open) / v2 백테스트 실행 (신호=종가, 체결=익일 시가)."""
        all_dates = self.all_dates
        logger.info(f"v2 백테스트 시작: {all_dates[0].date()} ~ {all_dates[-1].date()} ({len(all_dates)}일)")

        for i, current_date in enumerate(all_dates):
            self._execute_pending_orders(current_date)

            close_prices = self._get_prices_at_date(current_date, "Close")
            if not close_prices:
                continue

            market_at_date = self.market_data[self.market_data.index <= current_date]
            regime_at_date = self._regime_series[self._regime_series.index <= current_date]
            current_regime = regime_at_date.iloc[-1] if not regime_at_date.empty else Regime.SIDEWAYS
            regime_params = REGIME_PARAMS[current_regime]

            self.exit_manager.update_regime(regime_params)
            self.cash_manager.update_target(regime_params.target_cash_ratio)
            self.regime_history.append((current_date, current_regime))

            self._queue_sells_v2(close_prices, current_date)

            if self._is_market_crash(market_at_date):
                self._queue_emergency_sells(close_prices, current_date)
                self._record_snapshot(current_date, close_prices, current_regime)
                continue

            pending_buys = [o.ticker for o in self.pending_orders if o.order_type == "BUY"]
            slots = regime_params.max_positions - len(self.positions) - len(pending_buys)
            if regime_params.allow_new_entries and slots > 0:
                score_df = self.scorer.score_all(
                    {t: df for t, df in self.featured_data.items() if t not in self.positions},
                    date=current_date,
                )
                if not score_df.empty:
                    top_stocks = self.scorer.get_top_stocks(score_df)
                    self._queue_buys_v2(
                        top_stocks, close_prices, market_at_date,
                        current_date, current_regime, regime_params, slots,
                    )

            self._record_snapshot(current_date, close_prices, current_regime)

            if i % max(1, len(all_dates) // 10) == 0:
                total = self._calc_total_value(close_prices)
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

    def _execution_price_field(self) -> str:
        return self.cfg.portfolio.execution_price_field

    def _queue_order(self, order: PendingOrder):
        if not self.cfg.portfolio.execution_on_next_day:
            return
        if next_trading_date(self.all_dates, order.signal_date) is None:
            return
        self.pending_orders = [
            o for o in self.pending_orders
            if not (o.ticker == order.ticker and o.order_type == order.order_type)
        ]
        self.pending_orders.append(order)

    def _execute_pending_orders(self, exec_date: pd.Timestamp):
        if not self.pending_orders:
            return
        price_field = self._execution_price_field()
        orders = [o for o in self.pending_orders if o.signal_date < exec_date]
        self.pending_orders = [o for o in self.pending_orders if o.signal_date >= exec_date]

        for order in [o for o in orders if o.order_type == "SELL"]:
            raw = get_execution_raw_price(self.featured_data, order.ticker, exec_date, price_field)
            if raw is not None:
                self._execute_sell_v2(
                    order.ticker, raw, exec_date, order.reason,
                    signal_date=order.signal_date, ratio=order.sell_ratio,
                )

        for order in [o for o in orders if o.order_type == "BUY"]:
            if order.ticker in self.positions:
                continue
            raw = get_execution_raw_price(self.featured_data, order.ticker, exec_date, price_field)
            if raw is not None:
                regime = self._regime_at(order.signal_date)
                self._execute_buy_v2(
                    order.ticker, raw, exec_date, order.reason,
                    signal_date=order.signal_date, score=order.score, regime=regime,
                )

    def _regime_at(self, date: pd.Timestamp) -> Regime:
        s = self._regime_series[self._regime_series.index <= date]
        return s.iloc[-1] if not s.empty else Regime.SIDEWAYS

    def _queue_sells_v2(self, close_prices: Dict[str, float], signal_date: pd.Timestamp):
        for ticker, pos in list(self.positions.items()):
            if ticker not in close_prices:
                self._queue_order(PendingOrder(ticker, "SELL", signal_date, "데이터 없음"))
                continue
            df_at = self.featured_data.get(ticker)
            if df_at is not None:
                df_at = df_at[df_at.index <= signal_date]
            action, ratio, reason = self.exit_manager.check_exit(
                ticker=ticker,
                trailing_stop=pos.trailing_stop,
                current_price=close_prices[ticker],
                current_atr=self._get_atr(ticker, signal_date),
                stock_df=df_at,
                current_date=signal_date,
                entry_price=pos.entry_price,
            )
            if action == "SELL_ALL":
                self._queue_order(PendingOrder(ticker, "SELL", signal_date, reason, sell_ratio=1.0))
            elif action == "SELL_PARTIAL":
                self._queue_order(PendingOrder(ticker, "SELL", signal_date, reason, sell_ratio=ratio))

    def _queue_emergency_sells(self, close_prices: Dict[str, float], signal_date: pd.Timestamp):
        for ticker in list(self.positions.keys()):
            if ticker in close_prices:
                self._queue_order(PendingOrder(ticker, "SELL", signal_date, "시장 급락 긴급 청산"))

    def _queue_buys_v2(
        self,
        top_stocks: pd.DataFrame,
        close_prices: Dict[str, float],
        market_data: pd.DataFrame,
        signal_date: pd.Timestamp,
        regime: Regime,
        regime_params,
        slots_available: int,
    ):
        pending_buys = [o.ticker for o in self.pending_orders if o.order_type == "BUY"]
        held = list(self.positions.keys())

        for ticker, row in top_stocks.iterrows():
            if slots_available <= 0:
                break
            if ticker in self.positions or ticker in pending_buys or ticker not in close_prices:
                continue

            ok, reason = self._check_entry_v2(
                ticker, row["total_score"], signal_date, regime, regime_params, market_data,
            )
            if not ok:
                continue

            can, sector, count = self.sector_limiter.can_add(ticker, held, pending_buys)
            if not can:
                self.sector_limiter.log_skip(
                    signal_date, ticker, self.name_map.get(ticker, ticker), sector, count,
                )
                continue

            self._queue_order(PendingOrder(
                ticker=ticker, order_type="BUY", signal_date=signal_date,
                reason=reason, score=float(row["total_score"]),
            ))
            pending_buys.append(ticker)
            slots_available -= 1

    def _execute_buy_v2(
        self,
        ticker: str,
        raw_price: float,
        exec_date: pd.Timestamp,
        reason: str,
        signal_date: pd.Timestamp,
        score: float,
        regime: Regime,
    ):
        total_value = self.cash + sum(
            p.shares * p.entry_price for p in self.positions.values()
        )
        slots = max(1, REGIME_PARAMS[regime].max_positions - len(self.positions))
        investable = self.cash_manager.get_investable_amount(self.cash, total_value, slots)
        if investable < 10_000:
            return

        current_atr = self._get_atr(ticker, signal_date)
        atr_mult = self._get_atr_multiplier(regime)
        shares, _ = self.position_sizer.calc_position_size(
            capital=self.cash,
            current_price=raw_price,
            atr=current_atr if current_atr > 0 else raw_price * 0.02,
            atr_stop_multiplier=atr_mult,
            regime_multiplier=REGIME_PARAMS[regime].position_size_multiplier,
        )
        if shares <= 0:
            return

        avg_turnover = self.turnover_cache.get(ticker, 0.0)
        exec_result = self.cost_calc.calc_buy(raw_price, shares, avg_turnover)
        total_cost = exec_result.gross_amount + exec_result.fee
        if total_cost > self.cash:
            shares = int(self.cash / (exec_result.execution_price * 1.001))
            if shares <= 0:
                return
            exec_result = self.cost_calc.calc_buy(raw_price, shares, avg_turnover)
            total_cost = exec_result.gross_amount + exec_result.fee

        initial_stop = exec_result.execution_price - current_atr * atr_mult
        trailing_stop = TrailingStopState(
            ticker=ticker,
            entry_price=exec_result.execution_price,
            atr_at_entry=current_atr,
            atr_multiplier=atr_mult,
            highest_price=exec_result.execution_price,
            current_stop=initial_stop,
        )

        self.cash -= total_cost
        self.positions[ticker] = PositionV2(
            ticker=ticker,
            entry_price=exec_result.execution_price,
            entry_date=exec_date,
            shares=shares,
            cost=total_cost,
            trailing_stop=trailing_stop,
        )
        self.trades.append(build_trade_record(
            ticker, "BUY", signal_date, exec_date, shares, exec_result,
            reason=f"v2|{regime.value}|점수:{score:.1f}|{reason}",
        ))

    def _execute_sell_v2(
        self,
        ticker: str,
        raw_price: float,
        exec_date: pd.Timestamp,
        reason: str,
        signal_date: Optional[pd.Timestamp] = None,
        ratio: float = 1.0,
    ):
        if ticker not in self.positions:
            return
        pos = self.positions[ticker]
        signal_date = signal_date or exec_date
        sell_shares = max(1, int(pos.shares * ratio))
        sell_shares = min(sell_shares, pos.shares)

        exec_result = self.cost_calc.calc_sell(
            raw_price, sell_shares, self.turnover_cache.get(ticker, 0.0),
        )
        net_revenue = exec_result.gross_amount - exec_result.fee - exec_result.tax
        cost_ratio = sell_shares / pos.shares
        sell_cost = pos.cost * cost_ratio
        profit = net_revenue - sell_cost
        profit_rate = profit / sell_cost if sell_cost > 0 else 0.0

        self.cash += net_revenue
        if ratio >= 1.0 or sell_shares >= pos.shares:
            del self.positions[ticker]
        else:
            self.positions[ticker] = PositionV2(
                ticker=ticker,
                entry_price=pos.entry_price,
                entry_date=pos.entry_date,
                shares=pos.shares - sell_shares,
                cost=pos.cost * (1 - cost_ratio),
                trailing_stop=pos.trailing_stop,
            )

        self.trades.append(build_trade_record(
            ticker, "SELL", signal_date, exec_date, sell_shares, exec_result,
            reason=reason, profit=profit, profit_rate=profit_rate,
        ))

    def _get_prices_at_date(self, date: pd.Timestamp, field: str = "Close") -> Dict[str, float]:
        """Price dict for a given date / 특정 날짜의 가격 딕셔너리."""
        result = {}
        for ticker, df in self.featured_data.items():
            if date in df.index and field in df.columns:
                val = df.loc[date, field]
                if not pd.isna(val) and val > 0:
                    result[ticker] = float(val)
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
        """Summarize regime distribution during backtest / 백테스트 중 체제 분포 요약"""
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
# v1 vs v2 performance comparison / v1 vs v2 성과 비교 함수
# ──────────────────────────────────────────────────────────────

def compare_strategies(result_v1, result_v2):
    """
    Print v1 vs v2 performance comparison / v1과 v2 전략 성과를 비교 출력합니다.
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


def run_v1_v2_real_comparison(
    start_date: str = "2020-01-01",
    end_date: str = "2024-12-31",
    cfg=None,
) -> pd.DataFrame:
    """
    Compare v1 vs v2 backtests on real KOSPI200 data /
    KOSPI200 실데이터로 v1 vs v2 백테스트 비교.

    Uses the same universe, period, initial capital, and sector map /
    동일 universe·기간·초기자본·섹터맵을 사용합니다.
    Results saved to results/v1_vs_v2_real.csv /
    결과는 results/v1_vs_v2_real.csv 에 저장됩니다.
    """
    import os
    from copy import deepcopy
    from data_collector import DataCollector
    from backtest import compare_cost_impact, metrics_row

    os.makedirs("results", exist_ok=True)
    cfg = cfg or deepcopy(config)
    cfg.data.start_date = start_date
    cfg.data.end_date = end_date
    cfg.data.universe = "KOSPI200"

    print("=" * 70)
    print(f"  KOSPI200 실데이터 v1 vs v2 비교 ({start_date} ~ {end_date})")
    print("=" * 70)

    collector = DataCollector(cfg)
    universe_raw = collector.get_universe_data(start_date, end_date, "KOSPI200")
    if not universe_raw:
        raise RuntimeError(
            "데이터 수집 실패. pip install pykrx 후 네트워크 연결을 확인하세요."
        )

    universe_raw = collector.filter_by_liquidity(universe_raw)
    universe_data, common_dates = DataCollector.align_universe_dates(universe_raw)
    if not universe_data:
        raise RuntimeError("공통 거래일이 없어 백테스트를 실행할 수 없습니다.")

    market_data = collector.get_index_data("1001", start_date, end_date)
    if market_data.empty:
        raise RuntimeError("KOSPI 지수 데이터 수집 실패")

    # Align market data to common dates / 공통 날짜로 시장 데이터 정렬
    market_data = market_data.loc[
        market_data.index.isin(common_dates)
    ].sort_index()

    tickers = list(universe_data.keys())
    sector_map = collector.get_sector_map(tickers, end_date.replace("-", ""))
    name_map = collector.get_name_map(tickers)

    print(f"  유니버스: {len(universe_data)}종목 | 공통 거래일: {len(common_dates)}일")

    print("\n[v1 기존 전략 백테스트]")
    engine_v1 = BacktestEngine(
        universe_data, market_data, cfg,
        sector_map=sector_map, name_map=name_map,
    )
    result_v1 = engine_v1.run()

    print("\n[v2 개선 전략 백테스트]")
    engine_v2 = BacktestEngineV2(
        universe_data, market_data, cfg,
        sector_map=sector_map, name_map=name_map,
    )
    result_v2 = engine_v2.run()

    print(result_v1.summary())
    print(result_v2.summary())
    compare_df = print_comparison_table(result_v1, result_v2)

    compare_df["data_source"] = "KOSPI200_real"
    compare_df["start_date"] = start_date
    compare_df["end_date"] = end_date
    compare_df["universe_size"] = len(universe_data)
    out_path = "results/v1_vs_v2_real.csv"
    compare_df.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"\n결과 저장: {out_path}")

    print("\n[거래비용 영향 분석 — v2 기준]")
    compare_cost_impact(universe_data, market_data, cfg, sector_map, name_map)

    if engine_v2.sector_limiter.skip_logs:
        skip_df = pd.DataFrame(engine_v2.sector_limiter.skip_logs)
        skip_path = "results/sector_skip_log.csv"
        skip_df.to_csv(skip_path, index=False, encoding="utf-8-sig")
        print(f"섹터 skip 로그: {skip_path} ({len(skip_df)}건)")

    print("\n[v2 시장 체제 분포]")
    print(engine_v2.get_regime_distribution())

    return compare_df


# ──────────────────────────────────────────────────────────────
# Entry point / 실행
# ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="v1 vs v2 backtest comparison / v1 vs v2 백테스트 비교")
    parser.add_argument("--mode", choices=["real", "demo"], default="real")
    parser.add_argument("--start", default="2020-01-01")
    parser.add_argument("--end", default="2024-12-31")
    args = parser.parse_args()

    if args.mode == "real":
        run_v1_v2_real_comparison(args.start, args.end)
    else:
        print("데모 모드는 python3 main.py --mode demo 를 사용하세요.")
