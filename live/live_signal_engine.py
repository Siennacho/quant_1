"""
live_signal_engine.py - Live signal generation (reuses backtest logic) / 실시간 시그널 생성 (백테스트 로직 재사용)

Look-ahead prevention: use data through the prior day until today's close is final.
당일 종가 확정 전에는 전일까지 데이터만 사용합니다.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from config import config as app_config
from config.broker_config import BrokerLiveConfig, broker_config
from data_collector import DataCollector
from feature_engineering import FeatureEngineer
from live.logger_utils import SignalLogger
from regime_detector import RegimeDetector
from scoring import StockScorer, SectorLimiter

logger = logging.getLogger(__name__)


class LiveSignalEngine:
    """Real-time buy/sell signal engine / 실시간 매수/매도 시그널 엔진."""

    def __init__(
        self,
        cfg: Optional[BrokerLiveConfig] = None,
        app_cfg=None,
    ):
        """
        Args / 인자:
            cfg: Broker settings / 브로커 설정
            app_cfg: Strategy/data settings (config.Config) / 전략/데이터 설정 (config.Config)
        """
        self.cfg = cfg or broker_config
        self.app_cfg = app_cfg or app_config
        self.collector = DataCollector(self.app_cfg)
        self.fe = FeatureEngineer(self.app_cfg)
        self.scorer = StockScorer(self.app_cfg)
        self.regime_detector = RegimeDetector()
        self.sector_limiter = SectorLimiter(
            sector_map={},
            max_per_sector=self.app_cfg.scoring.max_sector_positions,
        )
        self.signal_logger = SignalLogger(self.cfg)

        self.universe_data: Dict[str, pd.DataFrame] = {}
        self.featured_data: Dict[str, pd.DataFrame] = {}
        self.market_data: Optional[pd.DataFrame] = None
        self.current_regime: str = "UNKNOWN"
        self.sector_map: Dict[str, str] = {}
        self.signals_today: int = 0

    def load_universe(self, lookback_days: int = 365) -> int:
        """
        Load universe and feature data before market open / 장 시작 전 universe 및 특징 데이터 로드.

        Args / 인자:
            lookback_days: Number of past days of data / 과거 데이터 일수

        Returns / 반환값:
            Number of loaded tickers / 로드된 종목 수
        """
        end_date = datetime.now().strftime("%Y-%m-%d")
        start_date = (
            datetime.now() - timedelta(days=lookback_days)
        ).strftime("%Y-%m-%d")

        logger.info("Universe 로드: %s ~ %s", start_date, end_date)

        raw = self.collector.get_universe_data(
            start_date=start_date,
            end_date=end_date,
            market=self.app_cfg.data.universe,
        )
        if not raw:
            logger.error("Universe 데이터 수집 실패")
            return 0

        self.universe_data = self.collector.filter_by_liquidity(raw)
        self.sector_map = self.collector.get_sector_map(
            list(self.universe_data.keys())
        )
        self.sector_limiter = SectorLimiter(
            sector_map=self.sector_map,
            max_per_sector=self.app_cfg.scoring.max_sector_positions,
        )

        self.featured_data = {}
        for ticker, df in self.universe_data.items():
            featured = self.fe.add_all_features(df.copy())
            if featured is not None and len(featured) >= 60:
                self.featured_data[ticker] = featured

        self.market_data = self.collector.get_index_data(
            index_ticker="1001",
            start_date=start_date,
            end_date=end_date,
        )

        logger.info(
            "Universe 준비 완료: %d종목, featured %d",
            len(self.universe_data),
            len(self.featured_data),
        )
        return len(self.featured_data)

    def update_regime(self) -> str:
        """Compute current market regime (data through prior day) / 현재 시장 체제 계산 (전일까지 데이터 기준)."""
        if self.market_data is None or self.market_data.empty:
            self.current_regime = "UNKNOWN"
            return self.current_regime

        # Look-ahead prevention: optionally exclude last row (today not finalized) / Look-ahead 방지: 마지막 행(당일 미확정) 제외 가능
        md = self.market_data.iloc[:-1] if len(self.market_data) > 1 else self.market_data
        regime_series = self.regime_detector.detect(md)
        last = regime_series.iloc[-1]
        self.current_regime = last.value if hasattr(last, "value") else str(last)
        logger.info("현재 체제: %s", self.current_regime)
        return self.current_regime

    def _truncate_for_live(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Fallback when live data is insufficient / 실시간 데이터 부족 시 fallback.

        During market hours, today's OHLCV is incomplete so use data through prior day.
        장중에는 당일 OHLCV가 불완전하므로 전일까지 사용.
        """
        if df is None or df.empty:
            return df
        if len(df) <= 1:
            return df
        return df.iloc[:-1]

    def scan_signals(
        self,
        held_tickers: Optional[List[str]] = None,
        price_fetcher=None,
    ) -> List[Dict[str, Any]]:
        """
        Scan for buy/sell signals / 매수/매도 시그널 스캔.

        Args / 인자:
            held_tickers: Currently held tickers / 현재 보유 종목
            price_fetcher: ticker → current price function (KISClient.get_current_price) / ticker → 현재가 함수 (KISClient.get_current_price)

        Returns / 반환값:
            List of signal dicts / 시그널 dict 리스트
        """
        held_tickers = held_tickers or []
        signals: List[Dict[str, Any]] = []
        regime = self.update_regime()

        if regime == "BEAR":
            logger.info("BEAR 체제 — 신규 매수 스킵")

        # ── Sell signals (held positions) / 매도 시그널 (보유 종목) ──
        for ticker in held_tickers:
            if ticker not in self.featured_data:
                continue
            df = self._truncate_for_live(self.featured_data[ticker])
            if df is None or len(df) < 20:
                continue

            current_price = 0.0
            if price_fetcher:
                current_price = price_fetcher(ticker)
            if current_price <= 0:
                current_price = float(df.iloc[-1]["Close"])

            sell_ok, reason = self.scorer.check_sell_signal(
                df, entry_price=float(df.iloc[-1]["Close"]), current_price=current_price
            )
            if sell_ok:
                sig = self._emit_signal(ticker, "SELL", 0.0, regime, current_price, reason)
                signals.append(sig)

        # ── Buy signals / 매수 시그널 ──
        if regime != "BEAR" and self.featured_data:
            truncated = {
                t: self._truncate_for_live(df)
                for t, df in self.featured_data.items()
            }
            score_df = self.scorer.score_all(truncated)
            if not score_df.empty:
                top = self.scorer.get_top_stocks(score_df)
                pending_buys: List[str] = []

                for ticker, row in top.iterrows():
                    if ticker in held_tickers:
                        continue

                    can_sector, _, _ = self.sector_limiter.can_add(
                        ticker, held_tickers, pending_buys
                    )
                    if not can_sector:
                        continue

                    df = truncated.get(ticker)
                    if df is None:
                        continue

                    buy_ok, reason = self.scorer.check_buy_signal(
                        df, row["total_score"], self.market_data
                    )
                    if not buy_ok:
                        continue

                    current_price = 0.0
                    if price_fetcher:
                        current_price = price_fetcher(ticker)
                    if current_price <= 0:
                        current_price = float(df.iloc[-1]["Close"])

                    sig = self._emit_signal(
                        ticker, "BUY", float(row["total_score"]), regime, current_price, reason
                    )
                    signals.append(sig)
                    pending_buys.append(ticker)

        logger.info("시그널 스캔 완료: %d건", len(signals))
        return signals

    def _emit_signal(
        self,
        ticker: str,
        signal_type: str,
        score: float,
        regime: str,
        price: float,
        reason: str,
    ) -> Dict[str, Any]:
        """Create signal and log it / 시그널 생성 및 로그."""
        record = {
            "ticker": ticker,
            "signal_type": signal_type,
            "score": score,
            "regime": regime,
            "price": price,
            "reason": reason,
        }
        self.signal_logger.log(record)
        self.signals_today += 1
        return record
