"""
portfolio_monitor.py - Real-time portfolio monitoring and alerts / 실시간 포트폴리오 모니터링 및 경고
"""

from __future__ import annotations

import logging
from collections import Counter
from typing import Any, Dict, List, Optional

from broker.account_manager import AccountManager
from config import config as app_config
from config.broker_config import BrokerLiveConfig, broker_config
from data_collector import DataCollector

logger = logging.getLogger(__name__)


class PortfolioMonitor:
    """Holdings, P&L, regime, and warnings output / 보유·손익·체제·경고 출력."""

    def __init__(
        self,
        cfg: Optional[BrokerLiveConfig] = None,
        app_cfg=None,
        account: Optional[AccountManager] = None,
    ):
        """
        Args / 인자:
            cfg: Broker settings / 브로커 설정
            app_cfg: App settings / 앱 설정
            account: Account manager / 계좌 관리자
        """
        self.cfg = cfg or broker_config
        self.app_cfg = app_cfg or app_config
        self.account = account or AccountManager(cfg=self.cfg)
        self.collector = DataCollector(self.app_cfg)
        self._sector_map: Dict[str, str] = {}
        self.current_regime: str = "UNKNOWN"
        self.signals_today: int = 0
        self._peak_equity: float = 0.0

    def set_context(self, regime: str, signals_today: int) -> None:
        """Inject regime and signal count from external engine / 외부 엔진에서 체제·시그널 수 주입."""
        self.current_regime = regime
        self.signals_today = signals_today

    def refresh_sector_map(self, tickers: List[str]) -> None:
        """Refresh sector map / 섹터 맵 갱신."""
        self._sector_map = self.collector.get_sector_map(tickers)

    def snapshot(self) -> Dict[str, Any]:
        """
        Current portfolio snapshot / 현재 포트폴리오 스냅샷.

        Returns / 반환값:
            Monitoring dict / 모니터링 dict
        """
        balance = self.account.refresh()
        positions = balance.get("positions", [])
        total = balance.get("total", 0.0)
        cash = balance.get("cash", 0.0)

        if total > self._peak_equity:
            self._peak_equity = total

        unrealized = self.account.get_unrealized_pnl(balance)
        cash_ratio = self.account.get_cash_ratio(balance)
        intraday_ret = self.account.get_intraday_return(balance)

        drawdown = 0.0
        if self._peak_equity > 0:
            drawdown = (total - self._peak_equity) / self._peak_equity

        snap = {
            "positions": positions,
            "position_count": len(positions),
            "cash": cash,
            "total_equity": total,
            "cash_ratio": cash_ratio,
            "unrealized_pnl": unrealized,
            "realized_pnl": 0.0,  # Daily realized P&L aggregated from fills log / 당일 실현은 fills 로그에서 집계
            "regime": self.current_regime,
            "signals_today": self.signals_today,
            "intraday_return": intraday_ret,
            "drawdown_from_peak": drawdown,
        }

        self._print_snapshot(snap)
        self._check_warnings(snap, positions)
        return snap

    def _print_snapshot(self, snap: Dict[str, Any]) -> None:
        """Console output / 콘솔 출력."""
        print("\n" + "=" * 60)
        print("  [PAPER TRADING] 포트폴리오 모니터 (교육/연구용)")
        print("=" * 60)
        print(f"  체제           : {snap['regime']}")
        print(f"  총자산         : {snap['total_equity']:,.0f} 원")
        print(f"  현금           : {snap['cash']:,.0f} 원 ({snap['cash_ratio']:.1%})")
        print(f"  미실현 손익    : {snap['unrealized_pnl']:+,.0f} 원")
        print(f"  당일 시그널    : {snap['signals_today']} 건")
        print(f"  보유 종목      : {snap['position_count']} 개")
        for p in snap["positions"]:
            print(
                f"    - {p['ticker']} {p.get('name','')} | "
                f"{p['qty']}주 @ {p['avg_price']:,.0f} | "
                f"현재 {p['current_price']:,.0f} | "
                f"{p['profit_rate']:+.2%}"
            )
        print("=" * 60 + "\n")

    def _check_warnings(
        self, snap: Dict[str, Any], positions: List[Dict[str, Any]]
    ) -> None:
        """Warn on drawdown, exposure, and sector concentration / 드로다운, 익스포저, 섹터 집중도 경고."""
        if snap["drawdown_from_peak"] <= -0.05:
            logger.warning(
                "[DRAWDOWN WARNING] peak 대비 %.2f%%",
                snap["drawdown_from_peak"] * 100,
            )

        exposure = 1.0 - snap["cash_ratio"]
        if exposure > 0.95:
            logger.warning("[EXPOSURE WARNING] 현금 비중 %.1f%% — 과도한 투입", exposure * 100)

        if positions and self._sector_map:
            sectors = [
                self._sector_map.get(p["ticker"], "UNKNOWN") for p in positions
            ]
            counts = Counter(sectors)
            for sector, cnt in counts.items():
                if cnt >= self.app_cfg.scoring.max_sector_positions:
                    logger.warning(
                        "[SECTOR CONCENTRATION] %s: %d종목 (한도 %d)",
                        sector,
                        cnt,
                        self.app_cfg.scoring.max_sector_positions,
                    )
