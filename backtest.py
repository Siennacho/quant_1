"""
backtest.py - 4단계: 백테스트 엔진

주요 기능:
  - 날짜별 시뮬레이션 (Day-by-Day 방식)
  - 포트폴리오 수익률 계산
  - 성과 지표 계산: CAGR, Sharpe Ratio, MDD
  - 매수/매도 내역 기록

[백테스트 주의사항 및 한계]
  1. 생존 편향(Survivorship Bias):
     현재 상장된 종목만 분석하므로 과거에 상장폐지된 종목은 제외됨
     → 실제보다 성과가 과대평가될 수 있음

  2. 미래 참조 문제(Look-Ahead Bias):
     백테스트 시 "오늘의 데이터로 오늘 거래" 하도록 설계해야 함
     → 이 코드에서는 당일 종가로 거래 (다음날 시가로 거래가 더 현실적)

  3. 슬리피지 및 수수료:
     실제 거래에서는 원하는 가격에 못 살 수 있음
     → 설정에서 slippage, commission 반영

  4. 과최적화(Overfitting):
     파라미터를 많이 튜닝하면 백테스트 성과는 좋아지지만
     실전에서는 실패할 가능성이 높음
     → 파라미터 수를 최소화하고, Out-of-Sample 검증 필수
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

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────
# 데이터 클래스: 포지션 및 거래 기록
# ──────────────────────────────────────────────────────────────

@dataclass
class Position:
    """개별 포지션 (보유 종목) 정보"""
    ticker: str
    entry_price: float       # 매수 가격
    entry_date: pd.Timestamp # 매수 날짜
    shares: int              # 보유 수량
    cost: float              # 총 매수 금액 (수수료 포함)


@dataclass
class Trade:
    """거래 기록 (매수 또는 매도 1건)"""
    ticker: str
    trade_type: str           # "BUY" 또는 "SELL"
    date: pd.Timestamp
    price: float
    shares: int
    amount: float             # 거래 금액
    fee: float                # 수수료 + 세금
    profit: float = 0.0       # 실현 손익 (매도 시)
    profit_rate: float = 0.0  # 수익률 (매도 시)
    reason: str = ""          # 매도 이유


@dataclass
class PortfolioSnapshot:
    """날짜별 포트폴리오 스냅샷"""
    date: pd.Timestamp
    cash: float              # 현금 잔고
    positions_value: float   # 보유 종목 평가액
    total_value: float       # 총 자산 (현금 + 평가액)
    num_positions: int       # 보유 종목 수


class BacktestEngine:
    """
    이벤트 기반 백테스트 엔진

    작동 원리:
      1. 날짜를 하나씩 순서대로 처리 (Day-by-Day)
      2. 각 날짜에서:
         a. 기존 보유 종목 → 매도 신호 확인 → 매도
         b. 스코어링으로 상위 종목 선별
         c. 매수 신호 확인 → 매수
         d. 포트폴리오 가치 기록
      3. 최종 성과 지표 계산

    사용 예시:
        engine = BacktestEngine(universe_data, market_data)
        result = engine.run()
        print(result.summary())
    """

    def __init__(
        self,
        universe_data: Dict[str, pd.DataFrame],
        market_data: pd.DataFrame,
        cfg=None,
    ):
        self.universe_data = universe_data
        self.market_data = market_data
        self.cfg = cfg or config

        self.fe = FeatureEngineer(cfg)
        self.scorer = StockScorer(cfg)

        # 포트폴리오 상태
        self.cash = self.cfg.portfolio.initial_capital
        self.positions: Dict[str, Position] = {}

        # 기록
        self.trades: List[Trade] = []
        self.portfolio_history: List[PortfolioSnapshot] = []

        # 특징 추가된 데이터 준비
        logger.info("특징 생성 중...")
        self.featured_data = self.fe.process_universe(universe_data)
        logger.info(f"특징 생성 완료: {len(self.featured_data)}개 종목")

    # ──────────────────────────────────────────────────────────
    # 핵심: 백테스트 실행
    # ──────────────────────────────────────────────────────────

    def run(self) -> "BacktestResult":
        """
        백테스트를 실행합니다.

        날짜별로 순서대로 처리하며, 매수/매도를 시뮬레이션합니다.

        Returns:
            BacktestResult 객체
        """
        # 전체 날짜 범위 생성
        all_dates = set()
        for df in self.featured_data.values():
            all_dates.update(df.index.tolist())
        all_dates = sorted(all_dates)

        logger.info(f"백테스트 시작: {all_dates[0]} ~ {all_dates[-1]} ({len(all_dates)}일)")

        for i, current_date in enumerate(all_dates):
            # 해당 날짜 데이터 추출
            date_data = self._get_data_at_date(current_date)
            market_at_date = self.market_data[self.market_data.index <= current_date]

            if not date_data:
                continue

            # ─── Step 1: 기존 보유 종목 매도 검토 ───────────
            self._process_sells(date_data, current_date)

            # ─── Step 2: 시장 급락 체크 ─────────────────────
            if self._is_market_crash(market_at_date):
                logger.warning(f"{current_date.date()} 시장 급락 감지 - 전 포지션 청산")
                self._emergency_sell_all(date_data, current_date)
                self._record_snapshot(current_date, date_data)
                continue

            # ─── Step 3: 새 종목 스코어링 ───────────────────
            if len(self.positions) < self.cfg.portfolio.max_positions:
                score_df = self.scorer.score_all(
                    {t: df for t, df in self.featured_data.items()
                     if t not in self.positions},
                    date=current_date,
                )

                if not score_df.empty:
                    top_stocks = self.scorer.get_top_stocks(score_df)
                    self._process_buys(top_stocks, date_data, market_at_date, current_date)

            # ─── Step 4: 포트폴리오 스냅샷 기록 ────────────
            self._record_snapshot(current_date, date_data)

            # 진행상황 로그 (10%마다)
            if i % max(1, len(all_dates) // 10) == 0:
                pct = i / len(all_dates) * 100
                total_val = self._calc_total_value(date_data)
                logger.info(
                    f"  진행: {pct:.0f}% | 날짜: {current_date.date()} | "
                    f"총자산: {total_val:,.0f}원 | 보유종목: {len(self.positions)}개"
                )

        logger.info("백테스트 완료")
        return BacktestResult(
            portfolio_history=self.portfolio_history,
            trades=self.trades,
            initial_capital=self.cfg.portfolio.initial_capital,
            market_data=self.market_data,
        )

    # ──────────────────────────────────────────────────────────
    # 매수 처리
    # ──────────────────────────────────────────────────────────

    def _process_buys(
        self,
        top_stocks: pd.DataFrame,
        date_data: Dict[str, float],
        market_data: pd.DataFrame,
        current_date: pd.Timestamp,
    ):
        """상위 종목에 대해 매수 조건을 확인하고 주문을 실행합니다."""
        pcfg = self.cfg.portfolio
        slots_available = pcfg.max_positions - len(self.positions)

        for ticker, row in top_stocks.iterrows():
            if slots_available <= 0:
                break

            if ticker not in date_data:
                continue

            current_price = date_data[ticker]

            # 매수 신호 확인
            ticker_df = self.featured_data[ticker]
            ticker_df_at_date = ticker_df[ticker_df.index <= current_date]

            buy_signal, reason = self.scorer.check_buy_signal(
                ticker_df_at_date,
                row["total_score"],
                market_data,
            )

            if not buy_signal:
                continue

            # 매수 수량 계산
            # 종목당 최대 비중을 넘지 않도록
            max_invest = self.cash * pcfg.max_position_size
            # 균등 분배 (남은 슬롯으로 나누기)
            invest_amount = min(max_invest, self.cash / max(slots_available, 1))

            # 수수료 포함 실제 투자액
            price_with_slippage = current_price * (1 + pcfg.slippage)
            shares = int(invest_amount / price_with_slippage)

            if shares <= 0:
                continue

            # 실제 투자 금액
            cost = shares * price_with_slippage
            fee = cost * pcfg.commission
            total_cost = cost + fee

            if total_cost > self.cash:
                continue

            # 포지션 추가 및 현금 차감
            self.cash -= total_cost
            self.positions[ticker] = Position(
                ticker=ticker,
                entry_price=price_with_slippage,
                entry_date=current_date,
                shares=shares,
                cost=total_cost,
            )

            # 거래 기록
            self.trades.append(Trade(
                ticker=ticker,
                trade_type="BUY",
                date=current_date,
                price=price_with_slippage,
                shares=shares,
                amount=cost,
                fee=fee,
                reason=f"점수: {row['total_score']:.1f}",
            ))

            slots_available -= 1
            logger.debug(
                f"  매수: {ticker} | 가격: {current_price:,.0f} | "
                f"수량: {shares}주 | 금액: {total_cost:,.0f}원"
            )

    # ──────────────────────────────────────────────────────────
    # 매도 처리
    # ──────────────────────────────────────────────────────────

    def _process_sells(
        self,
        date_data: Dict[str, float],
        current_date: pd.Timestamp,
    ):
        """기존 보유 종목에 대해 매도 조건을 확인하고 주문을 실행합니다."""
        tickers_to_sell = []

        for ticker, position in self.positions.items():
            if ticker not in date_data:
                tickers_to_sell.append((ticker, "데이터 없음"))
                continue

            ticker_df = self.featured_data.get(ticker)
            if ticker_df is None:
                tickers_to_sell.append((ticker, "데이터 없음"))
                continue

            ticker_df_at_date = ticker_df[ticker_df.index <= current_date]

            sell_signal, reason = self.scorer.check_sell_signal(
                ticker_df_at_date,
                position.entry_price,
                position.entry_date,
                current_date,
            )

            if sell_signal:
                tickers_to_sell.append((ticker, reason))

        for ticker, reason in tickers_to_sell:
            self._execute_sell(ticker, date_data.get(ticker, 0), current_date, reason)

    def _execute_sell(
        self,
        ticker: str,
        current_price: float,
        current_date: pd.Timestamp,
        reason: str,
    ):
        """실제 매도 실행"""
        if ticker not in self.positions:
            return

        position = self.positions[ticker]
        pcfg = self.cfg.portfolio

        # 슬리피지 반영 (매도 시에는 가격이 낮아짐)
        sell_price = current_price * (1 - pcfg.slippage)

        # 수익 계산
        gross_revenue = position.shares * sell_price
        fee = gross_revenue * pcfg.commission
        tax = gross_revenue * pcfg.tax          # 증권거래세
        net_revenue = gross_revenue - fee - tax

        # 실현 손익
        profit = net_revenue - position.cost
        profit_rate = profit / position.cost

        # 현금 추가
        self.cash += net_revenue

        # 포지션 제거
        del self.positions[ticker]

        # 거래 기록
        self.trades.append(Trade(
            ticker=ticker,
            trade_type="SELL",
            date=current_date,
            price=sell_price,
            shares=position.shares,
            amount=gross_revenue,
            fee=fee + tax,
            profit=profit,
            profit_rate=profit_rate,
            reason=reason,
        ))

        logger.debug(
            f"  매도: {ticker} | 가격: {current_price:,.0f} | "
            f"수익: {profit:+,.0f}원 ({profit_rate:+.1%}) | 이유: {reason}"
        )

    def _emergency_sell_all(
        self,
        date_data: Dict[str, float],
        current_date: pd.Timestamp,
    ):
        """시장 급락 시 전 포지션 긴급 청산"""
        for ticker in list(self.positions.keys()):
            price = date_data.get(ticker, 0)
            if price > 0:
                self._execute_sell(ticker, price, current_date, "시장 급락 긴급 청산")

    # ──────────────────────────────────────────────────────────
    # 헬퍼 함수들
    # ──────────────────────────────────────────────────────────

    def _get_data_at_date(self, date: pd.Timestamp) -> Dict[str, float]:
        """특정 날짜의 종가 딕셔너리 반환"""
        result = {}
        for ticker, df in self.featured_data.items():
            if date in df.index:
                result[ticker] = df.loc[date, "Close"]
        return result

    def _calc_total_value(self, date_data: Dict[str, float]) -> float:
        """현재 총 자산 계산"""
        positions_value = sum(
            pos.shares * date_data.get(ticker, pos.entry_price)
            for ticker, pos in self.positions.items()
        )
        return self.cash + positions_value

    def _record_snapshot(self, date: pd.Timestamp, date_data: Dict[str, float]):
        """포트폴리오 스냅샷 기록"""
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
        """시장 급락 여부 확인"""
        if len(market_data) < 5:
            return False

        threshold = self.cfg.portfolio.market_crash_threshold
        # 최근 5일 수익률
        recent_return = market_data["Close"].pct_change(5).iloc[-1]

        return recent_return < threshold


# ──────────────────────────────────────────────────────────────
# 백테스트 결과 클래스
# ──────────────────────────────────────────────────────────────

class BacktestResult:
    """
    백테스트 결과 분석 클래스

    주요 성과 지표:
      - CAGR (연평균 복리 수익률)
      - Sharpe Ratio (위험 대비 수익률)
      - MDD (최대낙폭)
      - Win Rate (승률)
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

        # DataFrame 변환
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

        self.trades_df = pd.DataFrame([
            {
                "ticker": t.ticker,
                "trade_type": t.trade_type,
                "date": t.date,
                "price": t.price,
                "shares": t.shares,
                "amount": t.amount,
                "fee": t.fee,
                "profit": t.profit,
                "profit_rate": t.profit_rate,
                "reason": t.reason,
            }
            for t in trades
        ])

    # ── 성과 지표 계산 ────────────────────────────────────────

    @property
    def final_value(self) -> float:
        """최종 자산 가치"""
        if self.portfolio_df.empty:
            return self.initial_capital
        return self.portfolio_df["total_value"].iloc[-1]

    @property
    def total_return(self) -> float:
        """총 수익률"""
        return (self.final_value - self.initial_capital) / self.initial_capital

    @property
    def cagr(self) -> float:
        """
        CAGR (Compound Annual Growth Rate, 연평균 복리 수익률)

        [계산 방법]
          CAGR = (최종자산 / 초기자산) ^ (1 / 투자기간(년)) - 1

        [해석]
          CAGR 10% = 매년 복리로 10%씩 성장한 것과 동일
          코스피 장기 평균 수익률 약 7~8% 수준 참고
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
        샤프 비율 (Sharpe Ratio)

        [계산 방법]
          샤프 비율 = (포트폴리오 수익률 - 무위험 수익률) / 포트폴리오 표준편차

        [해석]
          > 1.0: 우수 (위험 대비 수익이 좋음)
          > 1.5: 매우 우수
          < 0.5: 미흡

        [무위험 수익률]
          국채 금리 기준 (현재 약 3.5% 설정)
        """
        if self.portfolio_df.empty or len(self.portfolio_df) < 20:
            return 0.0

        # 일 수익률
        daily_returns = self.portfolio_df["total_value"].pct_change().dropna()

        if daily_returns.std() == 0:
            return 0.0

        # 연 환산 (영업일 252일 기준)
        annual_return = daily_returns.mean() * 252
        annual_vol = daily_returns.std() * np.sqrt(252)

        return (annual_return - risk_free_rate) / annual_vol

    @property
    def max_drawdown(self) -> float:
        """
        MDD (Maximum Drawdown, 최대낙폭)

        [계산 방법]
          고점 대비 최대 하락폭
          MDD = (저점 - 고점) / 고점

        [해석]
          MDD -20% = 투자 중 최악의 시점에 자산이 20% 줄었다는 의미
          MDD가 작을수록 안정적인 전략
        """
        if self.portfolio_df.empty:
            return 0.0

        values = self.portfolio_df["total_value"]
        cummax = values.cummax()
        drawdown = (values - cummax) / cummax
        return float(drawdown.min())

    @property
    def win_rate(self) -> float:
        """매도 거래 승률 (수익 매도 / 전체 매도)"""
        if self.trades_df.empty:
            return 0.0

        sell_trades = self.trades_df[self.trades_df["trade_type"] == "SELL"]
        if len(sell_trades) == 0:
            return 0.0

        winning = (sell_trades["profit"] > 0).sum()
        return winning / len(sell_trades)

    @property
    def profit_factor(self) -> float:
        """손익비 (총 수익 / 총 손실)"""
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
        """비교 기준: KOSPI 수익률"""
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
        """성과 요약 문자열 반환"""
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
        """최근 N건 거래 내역 출력"""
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
# 성과 지표 계산 유틸리티 함수 (독립 사용 가능)
# ──────────────────────────────────────────────────────────────

def calc_cagr(initial: float, final: float, years: float) -> float:
    """CAGR 계산"""
    if years <= 0 or initial <= 0:
        return 0.0
    return (final / initial) ** (1 / years) - 1


def calc_sharpe(returns: pd.Series, risk_free: float = 0.035) -> float:
    """샤프 비율 계산"""
    if len(returns) < 2 or returns.std() == 0:
        return 0.0
    annual_ret = returns.mean() * 252
    annual_vol = returns.std() * np.sqrt(252)
    return (annual_ret - risk_free) / annual_vol


def calc_mdd(values: pd.Series) -> float:
    """최대낙폭(MDD) 계산"""
    cummax = values.cummax()
    drawdown = (values - cummax) / cummax
    return float(drawdown.min())


# ──────────────────────────────────────────────────────────────
# 실행 테스트
# ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import numpy as np
    from feature_engineering import FeatureEngineer

    np.random.seed(42)
    fe = FeatureEngineer()

    # 가상 유니버스 데이터 생성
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

    # 가상 KOSPI 데이터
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
