"""
backtest.py - Step 4: Backtest engine / 4단계: 백테스트 엔진

Features / 주요 기능:
  - Day-by-day simulation / 날짜별 시뮬레이션
  - Portfolio return tracking / 포트폴리오 수익률 계산
  - Metrics: CAGR, Sharpe, MDD / 성과 지표: CAGR, Sharpe, MDD
  - Trade log / 매수/매도 내역 기록

[Limitations / 백테스트 주의사항 및 한계]
  1. Survivorship bias: delisted stocks excluded → optimistic results / 생존 편향: 상장폐지 종목 제외 → 성과 과대평가 가능
  2. Look-ahead: signal at T close → fill at T+1 open (default) / 미래 참조: T일 종가 신호 → T+1일 시가 체결
  3. Slippage & fees configured in settings / 슬리피지 및 수수료는 설정에서 반영
  4. Overfitting risk — minimize params, use OOS validation / 과최적화 위험 — 파라미터 최소화, OOS 검증 필수
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass
from copy import deepcopy
from typing import Dict, List, Optional, Tuple
import logging

from config import config
from feature_engineering import FeatureEngineer
from scoring import StockScorer, SectorLimiter
from execution import (
    Trade,
    PendingOrder,
    TransactionCostCalculator,
    build_trade_record,
    trades_to_dataframe,
    compute_avg_daily_turnover,
    get_execution_raw_price,
    next_trading_date,
)

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────
# Data classes: position and trade records / 데이터 클래스: 포지션 및 거래 기록
# ──────────────────────────────────────────────────────────────

@dataclass
class Position:
    """Individual position (held stock) info. / 개별 포지션 (보유 종목) 정보."""

    ticker: str
    entry_price: float       # Entry price / 매수 가격
    entry_date: pd.Timestamp # Entry date / 매수 날짜
    shares: int              # Number of shares / 보유 수량
    cost: float              # Total cost including fees / 총 매수 금액 (수수료 포함)


@dataclass
class PortfolioSnapshot:
    """Daily portfolio snapshot. / 날짜별 포트폴리오 스냅샷."""

    date: pd.Timestamp
    cash: float              # Cash balance / 현금 잔고
    positions_value: float   # Positions market value / 보유 종목 평가액
    total_value: float       # Total assets (cash + positions) / 총 자산 (현금 + 평가액)
    num_positions: int       # Number of open positions / 보유 종목 수


class BacktestEngine:
    """
    Event-driven backtest engine. / 이벤트 기반 백테스트 엔진.

    How it works / 작동 원리:
      1. Process dates sequentially (day-by-day) / 날짜를 하나씩 순서대로 처리 (Day-by-Day)
      2. Each day / 각 날짜에서:
         a. Existing positions → check sell signals → sell / 기존 보유 종목 → 매도 신호 확인 → 매도
         b. Score and select top stocks / 스코어링으로 상위 종목 선별
         c. Check buy signals → buy / 매수 신호 확인 → 매수
         d. Record portfolio value / 포트폴리오 가치 기록
      3. Compute final performance metrics / 최종 성과 지표 계산

    Example / 사용 예시:
        engine = BacktestEngine(universe_data, market_data)
        result = engine.run()
        print(result.summary())
    """

    def __init__(
        self,
        universe_data: Dict[str, pd.DataFrame],
        market_data: pd.DataFrame,
        cfg=None,
        apply_costs: bool = True,
        sector_map: Optional[Dict[str, str]] = None,
        name_map: Optional[Dict[str, str]] = None,
    ):
        self.universe_data = universe_data
        self.market_data = market_data
        self.cfg = cfg or config
        self.apply_costs = apply_costs

        self.fe = FeatureEngineer(cfg)
        self.scorer = StockScorer(cfg)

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

        # Portfolio state / 포트폴리오 상태
        self.cash = self.cfg.portfolio.initial_capital
        self.positions: Dict[str, Position] = {}
        self.pending_orders: List[PendingOrder] = []

        # Records / 기록
        self.trades: List[Trade] = []
        self.portfolio_history: List[PortfolioSnapshot] = []

        # Liquidity cache (avg daily turnover) / 유동성 캐시 (일평균 거래대금)
        self.turnover_cache: Dict[str, float] = {
            t: compute_avg_daily_turnover(df) for t, df in universe_data.items()
        }

        # Prepare featured data / 특징 추가된 데이터 준비
        logger.info("특징 생성 중...")
        self.featured_data = self.fe.process_universe(universe_data)
        logger.info(f"특징 생성 완료: {len(self.featured_data)}개 종목")

        # Common trading dates (next-day fill to avoid lookahead) / 공통 거래일 (lookahead 방지용 익일 체결)
        all_dates: set = set()
        for df in self.featured_data.values():
            all_dates.update(df.index.tolist())
        self.all_dates: List[pd.Timestamp] = sorted(all_dates)

    # ──────────────────────────────────────────────────────────
    # Core: run backtest / 핵심: 백테스트 실행
    # ──────────────────────────────────────────────────────────

    def run(self) -> "BacktestResult":
        """
        Run the backtest. / 백테스트를 실행합니다.

        Signals at T close; fills at T+1 open (default). / 신호는 당일 종가 기준, 체결은 익일 시가(기본)로 처리합니다.
        """
        all_dates = self.all_dates
        logger.info(f"백테스트 시작: {all_dates[0]} ~ {all_dates[-1]} ({len(all_dates)}일)")

        for i, current_date in enumerate(all_dates):
            # Step 0: prior-day signals → fill today / 전일 신호 → 오늘 체결
            self._execute_pending_orders(current_date)

            close_prices = self._get_prices_at_date(current_date, "Close")
            if not close_prices:
                continue

            market_at_date = self.market_data[self.market_data.index <= current_date]

            # Step 1: sell signals → queue for next-day fill / 매도 신호 → 익일 체결 대기열
            self._queue_sells(close_prices, current_date)

            # Step 2: market crash → emergency sell queue / 시장 급락 → 긴급 매도 대기열
            if self._is_market_crash(market_at_date):
                logger.warning(f"{current_date.date()} 시장 급락 감지 - 전 포지션 청산 예약")
                self._queue_emergency_sells(close_prices, current_date)
                self._record_snapshot(current_date, close_prices)
                continue

            # Step 3: buy signals → queue for next-day fill / 매수 신호 → 익일 체결 대기열
            pending_buys = [o.ticker for o in self.pending_orders if o.order_type == "BUY"]
            slots = self.cfg.portfolio.max_positions - len(self.positions) - len(pending_buys)
            if slots > 0:
                score_df = self.scorer.score_all(
                    {t: df for t, df in self.featured_data.items() if t not in self.positions},
                    date=current_date,
                )
                if not score_df.empty:
                    top_stocks = self.scorer.get_top_stocks(score_df)
                    self._queue_buys(top_stocks, close_prices, market_at_date, current_date, slots)

            # Step 4: snapshot / 스냅샷
            self._record_snapshot(current_date, close_prices)

            if i % max(1, len(all_dates) // 10) == 0:
                pct = i / len(all_dates) * 100
                total_val = self._calc_total_value(close_prices)
                logger.info(
                    f"  진행: {pct:.0f}% | {current_date.date()} | "
                    f"총자산: {total_val:,.0f}원 | 보유: {len(self.positions)}개"
                )

        logger.info("백테스트 완료")
        return BacktestResult(
            portfolio_history=self.portfolio_history,
            trades=self.trades,
            initial_capital=self.cfg.portfolio.initial_capital,
            market_data=self.market_data,
        )

    # ──────────────────────────────────────────────────────────
    # Next-day order queue and execution / 익일 체결 대기열 및 실행
    # ──────────────────────────────────────────────────────────

    def _execution_price_field(self) -> str:
        """Execution price column (Open or Close). / 체결 가격 컬럼 (Open 또는 Close)."""
        return self.cfg.portfolio.execution_price_field

    def _execute_pending_orders(self, exec_date: pd.Timestamp):
        """Fill pending orders at today's open (or close). Sells first, then buys. / 당일 시가(또는 종가)로 대기 주문 체결. 매도 먼저, 매수 후."""
        if not self.pending_orders:
            return

        price_field = self._execution_price_field()
        orders = [o for o in self.pending_orders if o.signal_date < exec_date]
        self.pending_orders = [o for o in self.pending_orders if o.signal_date >= exec_date]

        sell_orders = [o for o in orders if o.order_type == "SELL"]
        buy_orders = [o for o in orders if o.order_type == "BUY"]

        for order in sell_orders:
            raw = get_execution_raw_price(self.featured_data, order.ticker, exec_date, price_field)
            if raw is None:
                continue
            self._execute_sell(
                order.ticker, raw, exec_date, order.reason,
                signal_date=order.signal_date, sell_ratio=order.sell_ratio,
            )

        for order in buy_orders:
            if order.ticker in self.positions:
                continue
            raw = get_execution_raw_price(self.featured_data, order.ticker, exec_date, price_field)
            if raw is None:
                continue
            self._execute_buy(
                order.ticker, raw, exec_date, order.reason,
                signal_date=order.signal_date, score=order.score,
            )

    def _queue_order(self, order: PendingOrder):
        """Add next-day fill order (dedupe BUY/SELL). / 익일 체결 주문 추가 (중복 BUY/SELL 방지)."""
        if not self.cfg.portfolio.execution_on_next_day:
            return
        nxt = next_trading_date(self.all_dates, order.signal_date)
        if nxt is None:
            return
        # Remove duplicate pending orders for same ticker/type / 동일 종목·유형 중복 대기 주문 제거
        self.pending_orders = [
            o for o in self.pending_orders
            if not (o.ticker == order.ticker and o.order_type == order.order_type)
        ]
        self.pending_orders.append(order)

    def _queue_sells(self, close_prices: Dict[str, float], signal_date: pd.Timestamp):
        """Queue sell signals at close for next-day fill. / 종가 기준 매도 신호 → 익일 체결 예약."""
        for ticker, position in list(self.positions.items()):
            if ticker not in close_prices:
                self._queue_order(PendingOrder(ticker, "SELL", signal_date, "데이터 없음"))
                continue

            ticker_df = self.featured_data.get(ticker)
            if ticker_df is None:
                continue

            df_at = ticker_df[ticker_df.index <= signal_date]
            sell_signal, reason = self.scorer.check_sell_signal(
                df_at, position.entry_price, position.entry_date, signal_date,
            )
            if sell_signal:
                self._queue_order(PendingOrder(ticker, "SELL", signal_date, reason))

    def _queue_emergency_sells(self, close_prices: Dict[str, float], signal_date: pd.Timestamp):
        """Queue full liquidation on market crash. / 시장 급락 시 전 포지션 매도 예약."""
        for ticker in list(self.positions.keys()):
            if ticker in close_prices:
                self._queue_order(PendingOrder(
                    ticker, "SELL", signal_date, "시장 급락 긴급 청산",
                ))

    def _queue_buys(
        self,
        top_stocks: pd.DataFrame,
        close_prices: Dict[str, float],
        market_data: pd.DataFrame,
        signal_date: pd.Timestamp,
        slots_available: int,
    ):
        """Queue buy signals at close for next-day fill. / 종가 기준 매수 신호 → 익일 체결 예약."""
        pending_buys = [o.ticker for o in self.pending_orders if o.order_type == "BUY"]
        held = list(self.positions.keys())

        for ticker, row in top_stocks.iterrows():
            if slots_available <= 0:
                break
            if ticker in self.positions or ticker in pending_buys:
                continue
            if ticker not in close_prices:
                continue

            ticker_df = self.featured_data[ticker]
            df_at = ticker_df[ticker_df.index <= signal_date]
            buy_signal, reason = self.scorer.check_buy_signal(
                df_at, row["total_score"], market_data,
            )
            if not buy_signal:
                continue

            ok, sector, count = self.sector_limiter.can_add(
                ticker, held, pending_buys,
            )
            if not ok:
                self.sector_limiter.log_skip(
                    signal_date, ticker,
                    self.name_map.get(ticker, ticker), sector, count,
                )
                continue

            self._queue_order(PendingOrder(
                ticker=ticker,
                order_type="BUY",
                signal_date=signal_date,
                reason=reason,
                score=float(row["total_score"]),
            ))
            pending_buys.append(ticker)
            slots_available -= 1

    def _execute_buy(
        self,
        ticker: str,
        raw_price: float,
        exec_date: pd.Timestamp,
        reason: str,
        signal_date: pd.Timestamp,
        score: float = 0.0,
    ):
        """Execute buy (costs and slippage applied). / 매수 체결 (비용·슬리피지 반영)."""
        pcfg = self.cfg.portfolio
        avg_turnover = self.turnover_cache.get(ticker, 0.0)

        max_invest = self.cash * pcfg.max_position_size
        slots = max(1, pcfg.max_positions - len(self.positions))
        invest_amount = min(max_invest, self.cash / slots)

        # Rough share estimate then precise calculation / 대략적 수량 추정 후 정밀 계산
        est_shares = int(invest_amount / (raw_price * 1.01))
        if est_shares <= 0:
            return

        exec_result = self.cost_calc.calc_buy(raw_price, est_shares, avg_turnover)
        total_cost = exec_result.gross_amount + exec_result.fee

        if total_cost > self.cash:
            est_shares = int(self.cash / (exec_result.execution_price * (1 + pcfg.commission)))
            if est_shares <= 0:
                return
            exec_result = self.cost_calc.calc_buy(raw_price, est_shares, avg_turnover)
            total_cost = exec_result.gross_amount + exec_result.fee

        self.cash -= total_cost
        self.positions[ticker] = Position(
            ticker=ticker,
            entry_price=exec_result.execution_price,
            entry_date=exec_date,
            shares=est_shares,
            cost=total_cost,
        )

        self.trades.append(build_trade_record(
            ticker, "BUY", signal_date, exec_date, est_shares, exec_result,
            reason=f"점수:{score:.1f}|{reason}",
        ))

    def _execute_sell(
        self,
        ticker: str,
        raw_price: float,
        exec_date: pd.Timestamp,
        reason: str,
        signal_date: Optional[pd.Timestamp] = None,
        sell_ratio: float = 1.0,
    ):
        """Execute sell (costs, tax, slippage applied). / 매도 체결 (비용·세금·슬리피지 반영)."""
        if ticker not in self.positions:
            return

        position = self.positions[ticker]
        signal_date = signal_date or exec_date
        avg_turnover = self.turnover_cache.get(ticker, 0.0)

        sell_shares = max(1, int(position.shares * sell_ratio))
        sell_shares = min(sell_shares, position.shares)

        exec_result = self.cost_calc.calc_sell(raw_price, sell_shares, avg_turnover)
        net_revenue = exec_result.gross_amount - exec_result.fee - exec_result.tax
        cost_ratio = sell_shares / position.shares
        sell_cost = position.cost * cost_ratio
        profit = net_revenue - sell_cost
        profit_rate = profit / sell_cost if sell_cost > 0 else 0.0

        self.cash += net_revenue

        if sell_ratio >= 1.0 or sell_shares >= position.shares:
            del self.positions[ticker]
        else:
            self.positions[ticker] = Position(
                ticker=ticker,
                entry_price=position.entry_price,
                entry_date=position.entry_date,
                shares=position.shares - sell_shares,
                cost=position.cost * (1 - cost_ratio),
            )

        self.trades.append(build_trade_record(
            ticker, "SELL", signal_date, exec_date, sell_shares, exec_result,
            reason=reason, profit=profit, profit_rate=profit_rate,
        ))

    # ──────────────────────────────────────────────────────────
    # Helper functions / 헬퍼 함수들
    # ──────────────────────────────────────────────────────────

    def _get_prices_at_date(self, date: pd.Timestamp, field: str = "Close") -> Dict[str, float]:
        """Return price dict for a given date. / 특정 날짜의 가격 딕셔너리 반환."""
        result = {}
        for ticker, df in self.featured_data.items():
            if date in df.index and field in df.columns:
                val = df.loc[date, field]
                if not pd.isna(val) and val > 0:
                    result[ticker] = float(val)
        return result

    def _get_data_at_date(self, date: pd.Timestamp) -> Dict[str, float]:
        """Backward compat: close price dict. / 하위 호환: 종가 딕셔너리."""
        return self._get_prices_at_date(date, "Close")

    def _calc_total_value(self, date_data: Dict[str, float]) -> float:
        """Compute current total portfolio value. / 현재 총 자산 계산."""
        positions_value = sum(
            pos.shares * date_data.get(ticker, pos.entry_price)
            for ticker, pos in self.positions.items()
        )
        return self.cash + positions_value

    def _record_snapshot(self, date: pd.Timestamp, date_data: Dict[str, float]):
        """Record portfolio snapshot. / 포트폴리오 스냅샷 기록."""
        positions_value = sum(
            pos.shares * date_data.get(ticker, pos.entry_price)
            for ticker, pos in self.positions.items()
        )
        total = self.cash + positions_value

        self.portfolio_history.append(PortfolioSnapshot(
            date=date,
            cash=self.cash,
            positions_value=positions_value,
            total_value=total,
            num_positions=len(self.positions),
        ))

    def _is_market_crash(self, market_data: pd.DataFrame) -> bool:
        """Check whether market is in crash mode. / 시장 급락 여부 확인."""
        if len(market_data) < 5:
            return False

        threshold = self.cfg.portfolio.market_crash_threshold
        # Recent 5-day return / 최근 5일 수익률
        recent_return = market_data["Close"].pct_change(5).iloc[-1]

        return recent_return < threshold


# ──────────────────────────────────────────────────────────────
# Backtest result class / 백테스트 결과 클래스
# ──────────────────────────────────────────────────────────────

class BacktestResult:
    """
    Backtest result analysis. / 백테스트 결과 분석 클래스.

    Key metrics / 주요 성과 지표:
      - CAGR (compound annual growth rate) / 연평균 복리 수익률
      - Sharpe Ratio (return per unit risk) / 위험 대비 수익률
      - MDD (maximum drawdown) / 최대낙폭
      - Win Rate / 승률
    """

    def __init__(
        self,
        portfolio_history: List[PortfolioSnapshot],
        trades: List[Trade],
        initial_capital: float,
        market_data: pd.DataFrame,
    ):
        self.portfolio_history = portfolio_history
        self.trades = trades
        self.initial_capital = initial_capital
        self.market_data = market_data

        # Convert to DataFrame / DataFrame으로 변환
        self.portfolio_df = pd.DataFrame([
            {
                "date": s.date,
                "cash": s.cash,
                "positions_value": s.positions_value,
                "total_value": s.total_value,
                "num_positions": s.num_positions,
            }
            for s in portfolio_history
        ]).set_index("date")

        self.trades_df = trades_to_dataframe(trades)

    # ── Performance metrics / 성과 지표 계산 ──────────────────

    @property
    def final_value(self) -> float:
        """Final portfolio value. / 최종 자산 가치."""
        if self.portfolio_df.empty:
            return self.initial_capital
        return self.portfolio_df["total_value"].iloc[-1]

    @property
    def total_return(self) -> float:
        """Total return. / 총 수익률."""
        return (self.final_value - self.initial_capital) / self.initial_capital

    @property
    def cagr(self) -> float:
        """
        CAGR (Compound Annual Growth Rate). / 연평균 복리 수익률 (CAGR).

        [Formula / 계산 방법]
          CAGR = (final / initial) ^ (1 / years) - 1 / CAGR = (최종자산 / 초기자산) ^ (1 / 투자기간(년)) - 1

        [Interpretation / 해석]
          CAGR 10% ≈ growing 10% per year compounded. / CAGR 10% = 매년 복리로 10%씩 성장한 것과 동일
          KOSPI long-term average ~7–8% for reference. / 코스피 장기 평균 수익률 약 7~8% 수준 참고
        """
        if self.portfolio_df.empty:
            return 0.0

        start_date = self.portfolio_df.index[0]
        end_date = self.portfolio_df.index[-1]
        years = (end_date - start_date).days / 365.25

        if years <= 0:
            return 0.0

        return (self.final_value / self.initial_capital) ** (1 / years) - 1

    @property
    def sharpe_ratio(self, risk_free_rate: float = 0.035) -> float:
        """
        Sharpe Ratio. / 샤프 비율 (Sharpe Ratio).

        [Formula / 계산 방법]
          Sharpe = (portfolio return - risk-free rate) / portfolio std dev / 샤프 비율 = (포트폴리오 수익률 - 무위험 수익률) / 포트폴리오 표준편차

        [Interpretation / 해석]
          > 1.0: good / 우수 (위험 대비 수익이 좋음)
          > 1.5: very good / 매우 우수
          < 0.5: weak / 미흡

        [Risk-free rate / 무위험 수익률]
          Treasury yield benchmark (~3.5% default). / 국채 금리 기준 (현재 약 3.5% 설정)
        """
        if self.portfolio_df.empty or len(self.portfolio_df) < 20:
            return 0.0

        # Daily returns / 일 수익률
        daily_returns = self.portfolio_df["total_value"].pct_change().dropna()

        if daily_returns.std() == 0:
            return 0.0

        # Annualize (252 trading days) / 연 환산 (영업일 252일 기준)
        annual_return = daily_returns.mean() * 252
        annual_vol = daily_returns.std() * np.sqrt(252)

        return (annual_return - risk_free_rate) / annual_vol

    @property
    def max_drawdown(self) -> float:
        """
        MDD (Maximum Drawdown). / 최대낙폭 (MDD).

        [Formula / 계산 방법]
          Max decline from peak: MDD = (trough - peak) / peak / 고점 대비 최대 하락폭: MDD = (저점 - 고점) / 고점

        [Interpretation / 해석]
          MDD -20% = worst peak-to-trough loss was 20%. / MDD -20% = 투자 중 최악의 시점에 자산이 20% 줄었다는 의미
          Lower MDD = more stable strategy. / MDD가 작을수록 안정적인 전략
        """
        if self.portfolio_df.empty:
            return 0.0

        values = self.portfolio_df["total_value"]
        cummax = values.cummax()
        drawdown = (values - cummax) / cummax
        return float(drawdown.min())

    @property
    def win_rate(self) -> float:
        """Win rate on sells (profitable sells / all sells). / 매도 거래 승률 (수익 매도 / 전체 매도)."""
        if self.trades_df.empty:
            return 0.0

        sell_trades = self.trades_df[self.trades_df["trade_type"] == "SELL"]
        if len(sell_trades) == 0:
            return 0.0

        winning = (sell_trades["profit"] > 0).sum()
        return winning / len(sell_trades)

    @property
    def profit_factor(self) -> float:
        """Profit factor (gross profit / gross loss). / 손익비 (총 수익 / 총 손실)."""
        if self.trades_df.empty:
            return 0.0

        sell_trades = self.trades_df[self.trades_df["trade_type"] == "SELL"]
        total_profit = sell_trades[sell_trades["profit"] > 0]["profit"].sum()
        total_loss = abs(sell_trades[sell_trades["profit"] < 0]["profit"].sum())

        if total_loss == 0:
            return float("inf")
        return total_profit / total_loss

    @property
    def kospi_return(self) -> float:
        """Benchmark: KOSPI return. / 비교 기준: KOSPI 수익률."""
        if self.market_data.empty or self.portfolio_df.empty:
            return 0.0

        start_date = self.portfolio_df.index[0]
        end_date = self.portfolio_df.index[-1]

        mkt = self.market_data[
            (self.market_data.index >= start_date) &
            (self.market_data.index <= end_date)
        ]

        if mkt.empty:
            return 0.0

        return (mkt["Close"].iloc[-1] - mkt["Close"].iloc[0]) / mkt["Close"].iloc[0]

    def summary(self) -> str:
        """Return performance summary string. / 성과 요약 문자열 반환."""
        total_trades = len(self.trades_df[self.trades_df["trade_type"] == "SELL"]) if not self.trades_df.empty else 0

        lines = [
            "=" * 60,
            "  백테스트 성과 요약",
            "=" * 60,
            f"  초기 자본       : {self.initial_capital:>15,.0f} 원",
            f"  최종 자산       : {self.final_value:>15,.0f} 원",
            f"  총 수익률       : {self.total_return:>+14.2%}",
            f"  CAGR (연수익률) : {self.cagr:>+14.2%}",
            "-" * 60,
            f"  샤프 비율       : {self.sharpe_ratio:>+14.2f}",
            f"  최대낙폭 (MDD)  : {self.max_drawdown:>+14.2%}",
            f"  승률            : {self.win_rate:>14.1%}",
            f"  손익비          : {self.profit_factor:>14.2f}",
            "-" * 60,
            f"  KOSPI 수익률    : {self.kospi_return:>+14.2%}",
            f"  초과 수익률     : {self.total_return - self.kospi_return:>+14.2%}",
            "-" * 60,
            f"  총 거래 횟수    : {total_trades:>14} 회",
            "=" * 60,
        ]
        return "\n".join(lines)

    def print_trade_history(self, n: int = 20):
        """Print last N trades. / 최근 N건 거래 내역 출력."""
        if self.trades_df.empty:
            print("거래 내역 없음")
            return

        sell_trades = self.trades_df[self.trades_df["trade_type"] == "SELL"].copy()
        sell_trades = sell_trades.tail(n)

        print(f"\n최근 {n}건 매도 내역:")
        print("-" * 80)
        for _, row in sell_trades.iterrows():
            print(
                f"  {str(row['date'])[:10]} | {row['ticker']} | "
                f"가격: {row['price']:>8,.0f} | "
                f"수익: {row['profit']:>+10,.0f}원 ({row['profit_rate']:>+6.1%}) | "
                f"이유: {row['reason']}"
            )


# ──────────────────────────────────────────────────────────────
# Standalone performance metric utilities / 성과 지표 계산 유틸리티 함수 (독립 사용 가능)
# ──────────────────────────────────────────────────────────────

def calc_cagr(initial: float, final: float, years: float) -> float:
    """Compute CAGR. / CAGR 계산."""
    if years <= 0 or initial <= 0:
        return 0.0
    return (final / initial) ** (1 / years) - 1


def calc_sharpe(returns: pd.Series, risk_free: float = 0.035) -> float:
    """Compute Sharpe ratio. / 샤프 비율 계산."""
    if len(returns) < 2 or returns.std() == 0:
        return 0.0
    annual_ret = returns.mean() * 252
    annual_vol = returns.std() * np.sqrt(252)
    return (annual_ret - risk_free) / annual_vol


def calc_mdd(values: pd.Series) -> float:
    """Compute maximum drawdown (MDD). / 최대낙폭(MDD) 계산."""
    cummax = values.cummax()
    drawdown = (values - cummax) / cummax
    return float(drawdown.min())


def extract_metrics(result: "BacktestResult") -> Dict[str, float]:
    """Extract key metrics dict from BacktestResult. / BacktestResult에서 핵심 지표 dict 추출."""
    sell_n = 0
    if not result.trades_df.empty:
        sell_n = len(result.trades_df[result.trades_df["trade_type"] == "SELL"])
    return {
        "win_rate": result.win_rate,
        "mdd": result.max_drawdown,
        "profit_factor": result.profit_factor if result.profit_factor != float("inf") else 999.0,
        "cagr": result.cagr,
        "sharpe": result.sharpe_ratio,
        "total_return": result.total_return,
        "trade_count": sell_n,
    }


def metrics_row(strategy: str, result: "BacktestResult") -> Dict:
    """Build one row for comparison table. / 비교표용 한 행 생성."""
    m = extract_metrics(result)
    return {
        "strategy": strategy,
        "win_rate": m["win_rate"],
        "mdd": m["mdd"],
        "profit_factor": m["profit_factor"],
        "cagr": m["cagr"],
        "sharpe": m["sharpe"],
        "trade_count": m["trade_count"],
        "total_return": m["total_return"],
    }


def compare_cost_impact(
    universe_data: Dict[str, pd.DataFrame],
    market_data: pd.DataFrame,
    cfg=None,
    sector_map: Optional[Dict[str, str]] = None,
    name_map: Optional[Dict[str, str]] = None,
) -> pd.DataFrame:
    """
    Compare performance with and without transaction costs. / 거래비용 반영 전/후 성과 비교.

    Returns / 반환값:
        DataFrame comparing cost ON vs OFF metrics. / 비용 ON vs OFF 지표 비교 DataFrame.
    """
    cfg = cfg or config
    rows = []

    for label, apply_costs in [("비용 반영", True), ("비용 미반영", False)]:
        engine = BacktestEngine(
            universe_data, market_data, cfg,
            apply_costs=apply_costs,
            sector_map=sector_map,
            name_map=name_map,
        )
        result = engine.run()
        row = metrics_row(label, result)
        rows.append(row)

    df = pd.DataFrame(rows)
    print("\n" + "=" * 70)
    print("  거래비용 반영 전/후 비교")
    print("=" * 70)
    for _, r in df.iterrows():
        print(
            f"  [{r['strategy']}] "
            f"승률:{r['win_rate']:.1%} | MDD:{r['mdd']:.2%} | "
            f"손익비:{r['profit_factor']:.2f} | CAGR:{r['cagr']:.2%} | "
            f"Sharpe:{r['sharpe']:.2f} | 거래:{int(r['trade_count'])}회"
        )
    print("=" * 70)
    return df


def print_comparison_table(result_v1: "BacktestResult", result_v2: "BacktestResult"):
    """Print v1 vs v2 comparison table. / v1 vs v2 비교표 출력."""
    rows = [metrics_row("v1", result_v1), metrics_row("v2", result_v2)]
    df = pd.DataFrame(rows)
    print("\n" + "=" * 70)
    print("  v1 vs v2 성과 비교")
    print("=" * 70)
    print(f"  {'지표':<14} {'v1':>12} {'v2':>12}")
    print("-" * 70)
    labels = [
        ("win_rate", "승률", "{:.1%}"),
        ("mdd", "MDD", "{:.2%}"),
        ("profit_factor", "손익비", "{:.2f}"),
        ("cagr", "CAGR", "{:.2%}"),
        ("sharpe", "Sharpe", "{:.2f}"),
        ("trade_count", "거래 횟수", "{:.0f}"),
    ]
    for key, label, fmt in labels:
        v1 = df.loc[df["strategy"] == "v1", key].iloc[0]
        v2 = df.loc[df["strategy"] == "v2", key].iloc[0]
        print(f"  {label:<14} {fmt.format(v1):>12} {fmt.format(v2):>12}")
    print("=" * 70)
    return df


# ──────────────────────────────────────────────────────────────
# Run smoke test / 실행 테스트
# ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import numpy as np
    from feature_engineering import FeatureEngineer

    np.random.seed(42)
    fe = FeatureEngineer()

    # Generate synthetic universe data / 가상 유니버스 데이터 생성
    universe = {}
    for i, ticker in enumerate(["A001", "A002", "A003", "A004", "A005"]):
        n = 500
        dates = pd.date_range("2022-01-01", periods=n, freq="B")
        trend = 1 + (i - 2) * 0.0003
        price = 50000 * np.cumprod(trend + np.random.randn(n) * 0.012)

        df = pd.DataFrame({
            "Open": price * 0.99,
            "High": price * 1.015,
            "Low":  price * 0.985,
            "Close": price,
            "Volume": np.random.randint(500000, 2000000, n),
        }, index=dates)
        universe[ticker] = df

    # Synthetic KOSPI data / 가상 KOSPI 데이터
    n = 500
    dates = pd.date_range("2022-01-01", periods=n, freq="B")
    kospi_price = 2500 * np.cumprod(1.0003 + np.random.randn(n) * 0.008)
    market_data = pd.DataFrame({
        "Open": kospi_price * 0.99,
        "High": kospi_price * 1.01,
        "Low":  kospi_price * 0.99,
        "Close": kospi_price,
        "Volume": np.zeros(n),
    }, index=dates)

    print("백테스트 실행 중...")
    engine = BacktestEngine(universe, market_data)
    result = engine.run()

    print(result.summary())
    result.print_trade_history(10)
