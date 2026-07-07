"""
websocket_client.py - Real-time quotes/fills WebSocket (skeleton) / 실시간 호가/체결 WebSocket (스켈레톤)

Currently REST polling; WebSocket is a future placeholder.
현재는 REST 폴링 기반, WebSocket은 향후 확장용 placeholder입니다.

[Next steps / 다음 단계]
  - Subscribe KIS fill notice (H0STCNI0) / 실시간 체결통보 구독
  - Subscribe order book (H0STASP0) / 호가 구독
  - asyncio event loop integration / asyncio 이벤트 루프 연동
"""

from __future__ import annotations

import logging
from typing import Callable, Optional

from config.broker_config import BrokerLiveConfig, broker_config

logger = logging.getLogger(__name__)


class KISWebSocketClient:
    """WebSocket client skeleton (not implemented) / WebSocket 클라이언트 스켈레톤 (미구현)."""

    def __init__(self, cfg: Optional[BrokerLiveConfig] = None):
        """
        Args / 인자:
            cfg: Broker settings / 브로커 설정
        """
        self.cfg = cfg or broker_config
        self._connected = False
        self._on_message: Optional[Callable[[dict], None]] = None

    def connect(self) -> bool:
        """
        WebSocket connection (future implementation) / WebSocket 연결 (향후 구현).

        Returns / 반환값:
            Whether connection succeeded / 연결 성공 여부
        """
        logger.warning(
            "WebSocket은 아직 구현되지 않았습니다. REST 폴링을 사용하세요."
        )
        return False

    def subscribe(self, ticker: str) -> None:
        """Subscribe to real-time quotes for a ticker (future implementation) / 종목 실시간 구독 (향후 구현)."""
        logger.debug("subscribe placeholder: %s", ticker)

    def disconnect(self) -> None:
        """Close connection / 연결 종료."""
        self._connected = False

    @property
    def is_connected(self) -> bool:
        """Connection status / 연결 상태."""
        return self._connected
