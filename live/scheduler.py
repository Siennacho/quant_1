"""
scheduler.py - Daily paper-trading scheduler / 모의투자 일일 스케줄러

Pre-market universe/regime → intraday signal/execution → post-market report.
장 전 universe/regime → 장중 signal/execution/monitor → 장후 리포트.
"""

from __future__ import annotations

import csv
import logging
import os
import time
from datetime import datetime
from typing import Any, Dict, List, Optional

from broker.kis_client import KISClient
from config import config as app_config
from config.broker_config import BrokerLiveConfig, broker_config
from live.live_execution_engine import LiveExecutionEngine
from live.live_signal_engine import LiveSignalEngine
from live.logger_utils import read_today_records
from live.portfolio_monitor import PortfolioMonitor
from live.safety import SafetyGuard

logger = logging.getLogger(__name__)


class DailyReportGenerator:
    """Generate end-of-day paper trading report / 하루 종료 후 리포트 생성."""

    def __init__(self, cfg: Optional[BrokerLiveConfig] = None):
        """Initialize report generator / 리포트 생성기 초기화."""
        self.cfg = cfg or broker_config

    def generate(
        self,
        balance_snap: Dict[str, Any],
        executed_orders: int,
    ) -> Dict[str, Any]:
        """
        Append one row to daily_paper_report.csv / daily_paper_report.csv에 한 줄 append.

        Returns / 반환값:
            Report dict / 리포트 dict
        """
        signals = read_today_records("signals", self.cfg)
        orders = read_today_records("orders", self.cfg)
        fills = read_today_records("fills", self.cfg)

        total_signals = len(signals)
        total_orders = len(orders)
        filled = [f for f in fills if f.get("status") in ("FILLED", "PARTIAL")]
        fill_rate = len(filled) / total_orders if total_orders else 0.0

        slippages = [float(f.get("slippage", 0) or 0) for f in filled]
        latencies = [float(f.get("latency_ms", 0) or 0) for f in filled]
        avg_slippage = sum(slippages) / len(slippages) if slippages else 0.0
        avg_latency = sum(latencies) / len(latencies) if latencies else 0.0

        report = {
            "date": datetime.now().strftime("%Y-%m-%d"),
            "total_signals": total_signals,
            "executed_orders": executed_orders,
            "submitted_orders": total_orders,
            "fill_rate": round(fill_rate, 4),
            "avg_slippage": round(avg_slippage, 6),
            "avg_latency_ms": round(avg_latency, 1),
            "realized_pnl": balance_snap.get("realized_pnl", 0),
            "unrealized_pnl": balance_snap.get("unrealized_pnl", 0),
            "total_equity": balance_snap.get("total_equity", 0),
            "max_intraday_drawdown": round(
                balance_snap.get("drawdown_from_peak", 0), 4
            ),
            "regime": balance_snap.get("regime", "UNKNOWN"),
        }

        path = self.cfg.daily_report_path
        os.makedirs(os.path.dirname(path), exist_ok=True)
        write_header = not os.path.exists(path)
        fields = list(report.keys())

        with open(path, "a", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            if write_header:
                writer.writeheader()
            writer.writerow(report)

        logger.info("일일 리포트 저장: %s", path)
        return report


class PaperTradingScheduler:
    """Main paper-trading scheduler (mock only) / 모의투자 메인 스케줄러."""

    def __init__(
        self,
        cfg: Optional[BrokerLiveConfig] = None,
        app_cfg=None,
        once: bool = False,
    ):
        """
        Args / 인자:
            cfg: Broker settings / 브로커 설정
            app_cfg: Strategy settings / 전략 설정
            once: If True, run one scan then exit (for testing) / True면 1회 스캔 후 종료 (테스트용)
        """
        self.cfg = cfg or broker_config
        self.app_cfg = app_cfg or app_config
        self.once = once

        self.safety = SafetyGuard(self.cfg)
        self.client = KISClient(self.cfg)
        self.signal_engine = LiveSignalEngine(self.cfg, self.app_cfg)
        self.execution_engine = LiveExecutionEngine(
            self.cfg, self.app_cfg, self.client
        )
        self.monitor = PortfolioMonitor(
            self.cfg, self.app_cfg, self.execution_engine.account
        )
        self.reporter = DailyReportGenerator(self.cfg)

        self._pre_market_done = False
        self._post_market_done = False

    def run(self) -> None:
        """Main loop / 메인 루프."""
        self.safety.enforce_startup()

        if not self.client.auth.authenticate():
            logger.error("KIS 인증 실패 — .env 확인")
            return

        logger.info("Paper Trading Scheduler 시작 (모의투자 전용)")

        if self.once:
            self._run_once_cycle()
            return

        while True:
            now = datetime.now()

            if self._is_pre_market(now) and not self._pre_market_done:
                self.pre_market_tasks()
                self._pre_market_done = True

            if self.safety.is_market_hours(now):
                self.intraday_tasks()
            elif self._is_post_market(now) and not self._post_market_done:
                self.post_market_tasks()
                self._post_market_done = True
                if self.once:
                    break

            if self.once and self._pre_market_done:
                # once mode: pre + intraday once / once 모드: pre + intraday 1회
                if not self.safety.is_market_hours(now):
                    break

            if self.safety.is_halted:
                logger.error("Safety halt — 루프 종료")
                break

            time.sleep(
                self.cfg.signal_scan_interval_sec
                if self.safety.is_market_hours(now)
                else 60
            )

            if self.once and self._pre_market_done and self._post_market_done:
                break

    def _run_once_cycle(self) -> None:
        """One-shot test: run pre → intraday → post regardless of market hours / 1회 테스트: 장 시간·요일 무관하게 pre → intraday → post 순 실행."""
        logger.info("=== once 모드: 1회 사이클 실행 ===")
        self.pre_market_tasks()
        self._pre_market_done = True
        self.intraday_tasks()
        self.post_market_tasks()
        self._post_market_done = True

    def pre_market_tasks(self) -> None:
        """Pre-market: universe and regime / 장 시작 전: universe, regime."""
        logger.info("=== 장 전 준비 ===")
        n = self.signal_engine.load_universe()
        if n == 0:
            logger.error("Universe 로드 실패")
            return

        regime = self.signal_engine.update_regime()
        balance = self.execution_engine.account.refresh()
        self.execution_engine.account.set_day_start_equity(
            balance.get("total", 0)
        )

        tickers = list(self.signal_engine.featured_data.keys())
        self.monitor.refresh_sector_map(tickers)
        self.monitor.set_context(regime, 0)
        self.monitor.snapshot()

    def intraday_tasks(self) -> None:
        """Intraday: signal → order → monitor / 장중: signal → order → monitor."""
        if self.safety.is_halted:
            return

        balance = self.execution_engine.account.refresh()
        held = [p["ticker"] for p in balance.get("positions", [])]

        signals = self.signal_engine.scan_signals(
            held_tickers=held,
            price_fetcher=self.client.get_current_price,
        )

        can, reason = self.safety.can_place_order(balance)
        if can and signals:
            self.execution_engine.execute_signals(signals)

        self.execution_engine.poll_pending_orders()

        self.monitor.set_context(
            self.signal_engine.current_regime,
            self.signal_engine.signals_today,
        )
        self.monitor.snapshot()

    def post_market_tasks(self) -> None:
        """Post-market: report / 장 종료 후: 리포트."""
        logger.info("=== 장 후 정리 ===")
        snap = self.monitor.snapshot()
        report = self.reporter.generate(
            snap, self.execution_engine.executed_count
        )
        logger.info("일일 요약: %s", report)

    def _is_pre_market(self, now: datetime) -> bool:
        """Pre-market preparation window / 장 시작 전 준비 시간."""
        if now.weekday() >= 5:
            return False
        open_min = self.cfg.market_open_hour * 60 + self.cfg.market_open_minute
        cur = now.hour * 60 + now.minute
        prep_start = open_min - self.cfg.pre_market_prep_minute
        return prep_start <= cur < open_min

    def _is_post_market(self, now: datetime) -> bool:
        """After market close / 장 종료 후."""
        if now.weekday() >= 5:
            return True
        close_min = self.cfg.market_close_hour * 60 + self.cfg.market_close_minute
        cur = now.hour * 60 + now.minute
        return cur > close_min
