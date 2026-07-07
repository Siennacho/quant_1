"""
visualization.py - Step 5: Charts and reports / 5단계: 시각화 모듈

Features / 주요 기능:
  1. Cumulative return vs KOSPI / 누적 수익률 그래프
  2. Candlestick with buy/sell markers / 매수/매도 시점 캔들차트
  3. Portfolio value over time / 포트폴리오 가치 변화
  4. Per-stock contribution / 종목별 수익 기여도
  5. Monthly return heatmap / 월별 수익률 히트맵
  6. MDD chart / 최대낙폭 차트
  7. Score distribution / 스코어 분포 시각화
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
import seaborn as sns
from typing import Dict, List, Optional
import os
import logging

# Default matplotlib style
COLORS = {
    "strategy": "#2196F3",   # Strategy return: blue / 전략 수익률: 파란색
    "kospi": "#FF5722",      # KOSPI: orange / KOSPI: 주황색
    "buy": "#4CAF50",        # Buy: green / 매수: 초록색
    "sell_profit": "#E91E63", # Profitable sell: pink / 수익 매도: 분홍색
    "sell_loss": "#9C27B0",  # Loss sell: purple / 손실 매도: 보라색
    "drawdown": "#F44336",   # Drawdown: red / 낙폭: 빨간색
    "cash": "#9E9E9E",       # Cash: gray / 현금: 회색
}

logger = logging.getLogger(__name__)


class BacktestVisualizer:
    """
    Backtest result visualization class / 백테스트 결과 시각화 클래스

    Usage example / 사용 예시:
        viz = BacktestVisualizer(result)
        viz.plot_all()  # Generate all charts / 전체 차트 생성
    """

    def __init__(self, result, save_dir: str = "results"):
        """
        Initialize with backtest result and save directory / 백테스트 결과와 차트 저장 경로로 초기화합니다.

        Args / 인자:
            result  : BacktestResult object / BacktestResult 객체
            save_dir: Chart save directory / 차트 저장 디렉토리
        """
        self.result = result
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)

    # ──────────────────────────────────────────────────────────
    # 1. Cumulative returns + KOSPI comparison / 누적 수익률 + KOSPI 비교 차트
    # ──────────────────────────────────────────────────────────

    def plot_cumulative_returns(self, save: bool = True):
        """
        Plot strategy cumulative returns compared to KOSPI / 전략 누적 수익률을 KOSPI와 비교하는 차트를 그립니다.

        Chart layout / 차트 구성:
          Top: Cumulative returns (strategy vs KOSPI) / 위: 누적 수익률 (전략 vs KOSPI)
          Bottom: Daily drawdown / 아래: 일별 낙폭 (Drawdown)
        """
        fig, axes = plt.subplots(2, 1, figsize=(14, 9),
                                  gridspec_kw={"height_ratios": [3, 1]})
        fig.suptitle("Strategy Cumulative Returns vs KOSPI", fontsize=16, fontweight="bold")

        portfolio_df = self.result.portfolio_df
        market_data = self.result.market_data

        if portfolio_df.empty:
            logger.warning("포트폴리오 데이터 없음")
            return

        # Cumulative return calculation / 누적 수익률 계산
        initial = self.result.initial_capital
        strategy_returns = (portfolio_df["total_value"] / initial - 1) * 100

        # KOSPI returns / KOSPI 수익률
        mkt = market_data[
            (market_data.index >= portfolio_df.index[0]) &
            (market_data.index <= portfolio_df.index[-1])
        ]
        if not mkt.empty:
            kospi_returns = (mkt["Close"] / mkt["Close"].iloc[0] - 1) * 100
        else:
            kospi_returns = pd.Series()

        ax1 = axes[0]
        ax1.plot(strategy_returns.index, strategy_returns.values,
                 color=COLORS["strategy"], linewidth=2, label="Strategy")

        if not kospi_returns.empty:
            ax1.plot(kospi_returns.index, kospi_returns.values,
                     color=COLORS["kospi"], linewidth=1.5,
                     linestyle="--", label="KOSPI", alpha=0.8)

        ax1.axhline(y=0, color="black", linewidth=0.8, linestyle="-")
        ax1.fill_between(strategy_returns.index, strategy_returns.values, 0,
                          where=(strategy_returns.values >= 0),
                          alpha=0.1, color=COLORS["strategy"])
        ax1.fill_between(strategy_returns.index, strategy_returns.values, 0,
                          where=(strategy_returns.values < 0),
                          alpha=0.1, color=COLORS["drawdown"])

        ax1.set_ylabel("Cumulative Return (%)", fontsize=11)
        ax1.legend(fontsize=11)
        ax1.grid(True, alpha=0.3)
        ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:+.1f}%"))

        # Display performance summary text / 성과 요약 텍스트 표시
        summary_text = (
            f"Total Return: {self.result.total_return:+.1%}\n"
            f"CAGR: {self.result.cagr:+.1%}\n"
            f"Sharpe: {self.result.sharpe_ratio:.2f}\n"
            f"MDD: {self.result.max_drawdown:.1%}"
        )
        ax1.text(0.02, 0.95, summary_text, transform=ax1.transAxes,
                 fontsize=10, verticalalignment="top",
                 bbox=dict(boxstyle="round", facecolor="white", alpha=0.8))

        # Drawdown chart / 낙폭 차트
        ax2 = axes[1]
        cummax = portfolio_df["total_value"].cummax()
        drawdown = (portfolio_df["total_value"] - cummax) / cummax * 100

        ax2.fill_between(drawdown.index, drawdown.values, 0,
                          color=COLORS["drawdown"], alpha=0.5)
        ax2.set_ylabel("Drawdown (%)", fontsize=10)
        ax2.set_xlabel("Date", fontsize=10)
        ax2.grid(True, alpha=0.3)
        ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.1f}%"))

        plt.tight_layout()

        if save:
            path = os.path.join(self.save_dir, "01_cumulative_returns.png")
            plt.savefig(path, dpi=150, bbox_inches="tight")
            logger.info(f"차트 저장: {path}")

        plt.show()
        return fig

    # ──────────────────────────────────────────────────────────
    # 2. Portfolio composition over time / 포트폴리오 구성 변화
    # ──────────────────────────────────────────────────────────

    def plot_portfolio_composition(self, save: bool = True):
        """
        Plot daily portfolio composition (cash vs stocks) and number of holdings / 날짜별 포트폴리오 구성 (현금 vs 주식)과 보유 종목 수를 그립니다.
        """
        portfolio_df = self.result.portfolio_df
        if portfolio_df.empty:
            return

        fig, axes = plt.subplots(2, 1, figsize=(14, 8))
        fig.suptitle("Portfolio Composition Over Time", fontsize=15, fontweight="bold")

        # Top: stacked asset composition chart / 위: 자산 구성 스택 차트
        ax1 = axes[0]
        ax1.stackplot(
            portfolio_df.index,
            portfolio_df["cash"],
            portfolio_df["positions_value"],
            labels=["Cash", "Equity Value"],
            colors=[COLORS["cash"], COLORS["strategy"]],
            alpha=0.7,
        )
        ax1.set_ylabel("Assets (KRW)", fontsize=11)
        ax1.legend(loc="upper left", fontsize=10)
        ax1.grid(True, alpha=0.3)
        ax1.yaxis.set_major_formatter(
            plt.FuncFormatter(lambda x, _: f"{x/1e6:.0f}M")
        )

        # Bottom: number of holdings / 아래: 보유 종목 수
        ax2 = axes[1]
        ax2.bar(portfolio_df.index, portfolio_df["num_positions"],
                color=COLORS["strategy"], alpha=0.6, width=1)
        ax2.set_ylabel("Number of Holdings", fontsize=11)
        ax2.set_xlabel("Date", fontsize=11)
        ax2.grid(True, alpha=0.3)
        ax2.yaxis.set_major_locator(plt.MaxNLocator(integer=True))

        plt.tight_layout()

        if save:
            path = os.path.join(self.save_dir, "02_portfolio_composition.png")
            plt.savefig(path, dpi=150, bbox_inches="tight")

        plt.show()
        return fig

    # ──────────────────────────────────────────────────────────
    # 3. Per-stock profit contribution / 종목별 수익 기여도
    # ──────────────────────────────────────────────────────────

    def plot_trade_analysis(self, save: bool = True):
        """
        Trade analysis: per-stock profit, win rate, and return distribution / 거래 분석: 종목별 수익, 승률, 수익 분포
        """
        trades_df = self.result.trades_df
        if trades_df.empty:
            return

        sell_trades = trades_df[trades_df["trade_type"] == "SELL"].copy()
        if sell_trades.empty:
            return

        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle("Trade Analysis", fontsize=15, fontweight="bold")

        # (1) Per-stock profit contribution (top 15) / 종목별 수익 기여도 (상위 15개)
        ax1 = axes[0, 0]
        ticker_profit = sell_trades.groupby("ticker")["profit"].sum().sort_values()
        top_tickers = ticker_profit.tail(15) if len(ticker_profit) > 15 else ticker_profit

        colors = [COLORS["strategy"] if v >= 0 else COLORS["drawdown"]
                  for v in top_tickers.values]
        bars = ax1.barh(top_tickers.index, top_tickers.values / 1000,
                        color=colors, alpha=0.8)
        ax1.set_xlabel("Profit (K KRW)", fontsize=10)
        ax1.set_title("Profit Contribution by Ticker (Top 15)", fontsize=11)
        ax1.axvline(x=0, color="black", linewidth=0.8)
        ax1.grid(True, alpha=0.3, axis="x")

        # (2) Return distribution histogram / 수익률 분포 히스토그램
        ax2 = axes[0, 1]
        profit_rates = sell_trades["profit_rate"] * 100
        ax2.hist(profit_rates, bins=30, color=COLORS["strategy"],
                 edgecolor="white", alpha=0.7)
        ax2.axvline(x=0, color=COLORS["drawdown"], linewidth=2, linestyle="--")
        ax2.axvline(x=profit_rates.mean(), color="orange",
                    linewidth=2, linestyle="-", label=f"Mean: {profit_rates.mean():.1f}%")
        ax2.set_xlabel("Return (%)", fontsize=10)
        ax2.set_ylabel("Trade Count", fontsize=10)
        ax2.set_title("Return Distribution", fontsize=11)
        ax2.legend(fontsize=9)
        ax2.grid(True, alpha=0.3)

        # (3) Cumulative profit over time / 시간별 누적 수익
        ax3 = axes[1, 0]
        sell_trades_sorted = sell_trades.sort_values("date")
        cumulative_profit = sell_trades_sorted["profit"].cumsum()
        ax3.plot(sell_trades_sorted["date"], cumulative_profit / 1000,
                 color=COLORS["strategy"], linewidth=2)
        ax3.fill_between(sell_trades_sorted["date"], cumulative_profit / 1000, 0,
                          where=(cumulative_profit >= 0), alpha=0.2, color=COLORS["strategy"])
        ax3.fill_between(sell_trades_sorted["date"], cumulative_profit / 1000, 0,
                          where=(cumulative_profit < 0), alpha=0.2, color=COLORS["drawdown"])
        ax3.axhline(y=0, color="black", linewidth=0.8)
        ax3.set_xlabel("Date", fontsize=10)
        ax3.set_ylabel("Cumulative Profit (K KRW)", fontsize=10)
        ax3.set_title("Cumulative Realized Profit", fontsize=11)
        ax3.grid(True, alpha=0.3)

        # (4) Sell reason distribution pie chart / 매도 이유 분포 파이차트
        ax4 = axes[1, 1]
        reason_counts = sell_trades["reason"].value_counts()
        ax4.pie(reason_counts.values,
                labels=[r[:15] for r in reason_counts.index],
                autopct="%1.1f%%",
                colors=plt.cm.Set3(np.linspace(0, 1, len(reason_counts))))
        ax4.set_title("Sell Reason Distribution", fontsize=11)

        plt.tight_layout()

        if save:
            path = os.path.join(self.save_dir, "03_trade_analysis.png")
            plt.savefig(path, dpi=150, bbox_inches="tight")

        plt.show()
        return fig

    # ──────────────────────────────────────────────────────────
    # 4. Monthly return heatmap / 월별 수익률 히트맵
    # ──────────────────────────────────────────────────────────

    def plot_monthly_returns_heatmap(self, save: bool = True):
        """
        Display monthly returns as a heatmap / 월별 수익률을 히트맵으로 표시합니다.

        Green = profit, red = loss / 초록색 = 수익, 빨간색 = 손실
        Each cell shows return (%) / 각 셀에 수익률(%) 표시
        """
        portfolio_df = self.result.portfolio_df
        if portfolio_df.empty:
            return

        # Compute monthly returns from month-end values / 월말 가치로 월별 수익률 계산
        monthly = portfolio_df["total_value"].resample("ME").last()
        monthly_returns = monthly.pct_change() * 100

        # Build year × month pivot table / 연도 × 월 피벗 테이블 생성
        df_monthly = pd.DataFrame({
            "year": monthly_returns.index.year,
            "month": monthly_returns.index.month,
            "return": monthly_returns.values,
        }).dropna()

        if df_monthly.empty:
            return

        pivot = df_monthly.pivot(index="year", columns="month", values="return")
        pivot.columns = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                         "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

        fig, ax = plt.subplots(figsize=(14, max(4, len(pivot) * 0.8)))
        fig.suptitle("Monthly Return Heatmap", fontsize=14, fontweight="bold")

        # Set color scale based on max absolute value / 최대값 기준으로 색상 스케일 설정
        max_val = max(abs(pivot.values[~np.isnan(pivot.values)].max()), 5)
        sns.heatmap(
            pivot,
            ax=ax,
            cmap="RdYlGn",
            center=0,
            vmin=-max_val,
            vmax=max_val,
            annot=True,
            fmt=".1f",
            annot_kws={"size": 9},
            linewidths=0.5,
            cbar_kws={"label": "Return (%)"},
        )

        ax.set_xlabel("Month", fontsize=11)
        ax.set_ylabel("Year", fontsize=11)

        plt.tight_layout()

        if save:
            path = os.path.join(self.save_dir, "04_monthly_heatmap.png")
            plt.savefig(path, dpi=150, bbox_inches="tight")

        plt.show()
        return fig

    # ──────────────────────────────────────────────────────────
    # 5. Per-stock candlestick + buy/sell markers / 개별 종목 캔들차트 + 매수/매도 시점
    # ──────────────────────────────────────────────────────────

    def plot_stock_chart(
        self,
        ticker: str,
        stock_df: pd.DataFrame,
        save: bool = True,
    ):
        """
        Plot per-stock candlestick chart with buy/sell markers / 개별 종목 캔들차트와 매수/매도 시점을 표시합니다.

        Args / 인자:
            ticker  : Stock ticker code / 종목 코드
            stock_df: OHLCV + technical indicators DataFrame / 해당 종목의 OHLCV + 기술적 지표 DataFrame
        """
        if stock_df is None or len(stock_df) < 20:
            return

        # Filter trades for this ticker / 해당 종목 거래 내역 필터
        trades_df = self.result.trades_df
        if not trades_df.empty:
            ticker_trades = trades_df[trades_df["ticker"] == ticker]
        else:
            ticker_trades = pd.DataFrame()

        fig = plt.figure(figsize=(16, 10))
        gs = gridspec.GridSpec(3, 1, height_ratios=[3, 1, 1], hspace=0.05)
        ax1 = fig.add_subplot(gs[0])
        ax2 = fig.add_subplot(gs[1], sharex=ax1)
        ax3 = fig.add_subplot(gs[2], sharex=ax1)

        fig.suptitle(f"{ticker} Price Chart", fontsize=14, fontweight="bold")

        # Candlestick (simplified: line chart) / 캔들차트 (간단 버전: 라인)
        ax1.plot(stock_df.index, stock_df["Close"],
                 color=COLORS["strategy"], linewidth=1.5, label="Close")

        # Moving averages / 이동평균선
        for ma, color, lw in [("MA5", "#FFC107", 1), ("MA20", "#FF5722", 1.5),
                                ("MA60", "#4CAF50", 1.5), ("MA120", "#9C27B0", 1.5)]:
            if ma in stock_df.columns:
                ax1.plot(stock_df.index, stock_df[ma],
                         color=color, linewidth=lw, label=ma, alpha=0.8)

        # Mark buy/sell points / 매수/매도 시점 표시
        if not ticker_trades.empty:
            buy_trades = ticker_trades[ticker_trades["trade_type"] == "BUY"]
            sell_profit = ticker_trades[
                (ticker_trades["trade_type"] == "SELL") & (ticker_trades["profit"] >= 0)
            ]
            sell_loss = ticker_trades[
                (ticker_trades["trade_type"] == "SELL") & (ticker_trades["profit"] < 0)
            ]

            ax1.scatter(buy_trades["date"], buy_trades["price"],
                        marker="^", color=COLORS["buy"], s=120, zorder=5,
                        label="Buy", edgecolors="white", linewidth=1)
            ax1.scatter(sell_profit["date"], sell_profit["price"],
                        marker="v", color=COLORS["sell_profit"], s=120, zorder=5,
                        label="Profitable Sell", edgecolors="white", linewidth=1)
            ax1.scatter(sell_loss["date"], sell_loss["price"],
                        marker="v", color=COLORS["sell_loss"], s=120, zorder=5,
                        label="Loss Sell", edgecolors="white", linewidth=1)

        ax1.legend(fontsize=9, ncol=4)
        ax1.set_ylabel("Price (KRW)", fontsize=10)
        ax1.grid(True, alpha=0.3)
        ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:,.0f}"))

        # Volume chart / 거래량 차트
        ax2.bar(stock_df.index, stock_df["Volume"],
                color=COLORS["strategy"], alpha=0.5, width=1)
        if "volume_ma20" in stock_df.columns:
            ax2.plot(stock_df.index, stock_df["volume_ma20"],
                     color=COLORS["kospi"], linewidth=1.5, label="Volume MA20")
        ax2.set_ylabel("Volume", fontsize=9)
        ax2.grid(True, alpha=0.3)
        ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x/1e6:.1f}M"))

        # RSI chart / RSI 차트
        if "rsi" in stock_df.columns:
            ax3.plot(stock_df.index, stock_df["rsi"],
                     color="#FF9800", linewidth=1.5, label="RSI")
            ax3.axhline(y=70, color=COLORS["drawdown"], linewidth=1, linestyle="--", alpha=0.7)
            ax3.axhline(y=30, color=COLORS["buy"], linewidth=1, linestyle="--", alpha=0.7)
            ax3.fill_between(stock_df.index, stock_df["rsi"], 70,
                              where=(stock_df["rsi"] > 70), alpha=0.2, color=COLORS["drawdown"])
            ax3.fill_between(stock_df.index, stock_df["rsi"], 30,
                              where=(stock_df["rsi"] < 30), alpha=0.2, color=COLORS["buy"])
            ax3.set_ylim(0, 100)
            ax3.set_ylabel("RSI", fontsize=9)
            ax3.grid(True, alpha=0.3)

        plt.setp(ax1.xaxis.get_majorticklabels(), visible=False)
        plt.setp(ax2.xaxis.get_majorticklabels(), visible=False)
        ax3.set_xlabel("Date", fontsize=10)

        if save:
            path = os.path.join(self.save_dir, f"stock_{ticker}.png")
            plt.savefig(path, dpi=150, bbox_inches="tight")

        plt.show()
        return fig

    # ──────────────────────────────────────────────────────────
    # 6. Generate all charts at once / 전체 차트 한 번에 생성
    # ──────────────────────────────────────────────────────────

    def plot_all(self, universe_data: Optional[Dict] = None, top_n: int = 3):
        """
        Generate all visualization charts / 모든 시각화 차트를 생성합니다.

        Args / 인자:
            universe_data: Data for per-stock charts / 개별 종목 차트 생성을 위한 데이터
            top_n        : Number of stocks for per-stock charts / 개별 종목 차트를 그릴 종목 수
        """
        print("시각화 생성 중...")

        print("  [1/4] 누적 수익률 차트...")
        self.plot_cumulative_returns()

        print("  [2/4] 포트폴리오 구성 차트...")
        self.plot_portfolio_composition()

        print("  [3/4] 거래 분석 차트...")
        self.plot_trade_analysis()

        print("  [4/4] 월별 수익률 히트맵...")
        self.plot_monthly_returns_heatmap()

        # Per-stock charts (top N by trade volume) / 개별 종목 차트 (거래가 많은 상위 N개 종목)
        if universe_data and not self.result.trades_df.empty:
            trades_df = self.result.trades_df
            top_tickers = (
                trades_df[trades_df["trade_type"] == "SELL"]
                .groupby("ticker")["amount"]
                .sum()
                .nlargest(top_n)
                .index
            )
            for ticker in top_tickers:
                if ticker in universe_data:
                    print(f"  종목 차트: {ticker}")
                    self.plot_stock_chart(ticker, universe_data[ticker])

        print(f"차트 저장 완료: ./{self.save_dir}/")


class ScoreVisualizer:
    """
    Stock score distribution visualization (usable independently of backtest) / 종목 스코어 분포 시각화 (백테스트와 별개로 사용 가능)
    """

    @staticmethod
    def plot_score_distribution(score_df: pd.DataFrame, save_dir: str = "results"):
        """
        Visualize overall stock score distribution / 전체 종목 점수 분포를 시각화합니다.
        """
        if score_df.empty:
            return

        os.makedirs(save_dir, exist_ok=True)

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle("Stock Score Distribution", fontsize=14, fontweight="bold")

        score_cols = ["trend_score", "stability_score", "momentum_score", "volume_score"]
        titles = ["Trend Score", "Stability Score", "Momentum Score", "Volume Score"]
        colors_list = [COLORS["strategy"], COLORS["buy"], COLORS["kospi"], "#FF9800"]

        for ax, col, title, color in zip(axes.flatten(), score_cols, titles, colors_list):
            if col in score_df.columns:
                ax.hist(score_df[col].dropna(), bins=20,
                        color=color, edgecolor="white", alpha=0.7)
                ax.axvline(x=score_df[col].mean(), color="black",
                           linewidth=2, linestyle="--",
                           label=f"Mean: {score_df[col].mean():.1f}")
                ax.set_title(title, fontsize=11)
                ax.set_xlabel("Score", fontsize=10)
                ax.set_ylabel("Ticker Count", fontsize=10)
                ax.legend(fontsize=9)
                ax.grid(True, alpha=0.3)

        plt.tight_layout()
        path = os.path.join(save_dir, "05_score_distribution.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.show()


# ──────────────────────────────────────────────────────────────
# Execution test / 실행 테스트
# ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("시각화 모듈 테스트")
    print("  실제 차트 생성은 main.py에서 백테스트 실행 후 확인하세요.")
