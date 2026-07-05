"""
websocket_client.py - 실시간 호가/체결 WebSocket (스켈레톤)

현재는 REST 폴링 기반이며, WebSocket은 향후 확장용 placeholder입니다.

[다음 단계]
  - KIS 실시간 체결통보(H0STCNI0) 구독
  - 호가(H0STASP0) 구독
  - asyncio 기반 event loop 연동
"""

from __future__ import annotations

import logging
from typing import Callable, Optional

from config.broker_config import BrokerLiveConfig, broker_config

logger = logging.getLogger(__name__)


class KISWebSocketClient:
    """WebSocket 클라이언트 스켈레톤 (미구현)."""

    def __init__(self, cfg: Optional[BrokerLiveConfig] = None):
        """
        Args:
            cfg: 브로커 설정
        """
        self.cfg = cfg or broker_config
        self._connected = False
        self._on_message: Optional[Callable[[dict], None]] = None

    def connect(self) -> bool:
        """
        WebSocket 연결 (향후 구현).

        Returns:
            연결 성공 여부
        """
        logger.warning(
            "WebSocket은 아직 구현되지 않았습니다. REST 폴링을 사용하세요."
        )
        return False

    def subscribe(self, ticker: str) -> None:
        """종목 실시간 구독 (향후 구현)."""
        logger.debug("subscribe placeholder: %s", ticker)

    def disconnect(self) -> None:
        """연결 종료."""
        self._connected = False

    @property
    def is_connected(self) -> bool:
        """연결 상태."""
        return self._connected
