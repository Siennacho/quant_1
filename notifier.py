"""
notifier.py - Telegram alerts / 텔레그램 알림 모듈

Features / 주요 기능:
  - Buy/sell signal alerts / 매수/매도 신호 알림
  - Daily portfolio summary / 일별 포트폴리오 요약
  - System error alerts / 시스템 오류 알림

[Setup / 텔레그램 봇 설정 방법]
  1. Search @BotFather on Telegram / 텔레그램에서 @BotFather 검색
  2. /newbot → get token / 봇 생성 후 토큰 발급
  3. Get Chat ID via getUpdates / getUpdates로 Chat ID 확인
     https://api.telegram.org/bot{TOKEN}/getUpdates
  4. Save to .env / .env 파일에 저장:
     TELEGRAM_BOT_TOKEN=your_token_here
     TELEGRAM_CHAT_ID=your_chat_id_here
"""

import requests
import json
import logging
from datetime import datetime
from typing import Optional, List
import time

from config import config

logger = logging.getLogger(__name__)


class TelegramNotifier:
    """
    Telegram notification sender class. / 텔레그램 알림 발송 클래스

    Usage example / 사용 예시:
        notifier = TelegramNotifier()
        notifier.send_buy_signal("005930", "삼성전자", 75000, "점수: 82.5")
    """

    def __init__(self, cfg=None):
        self.cfg = cfg or config
        self.token = self.cfg.notification.telegram_token
        self.chat_id = self.cfg.notification.telegram_chat_id
        self.enabled = self.cfg.notification.enable_telegram
        self.base_url = f"https://api.telegram.org/bot{self.token}"

    def _send(self, text: str, parse_mode: str = "HTML") -> bool:
        """
        Internal function to send Telegram messages. / 텔레그램 메시지 발송 내부 함수.

        Args / 인자:
            text: Message to send (HTML supported) / 발송할 메시지 (HTML 형식 지원)
            parse_mode: "HTML" or "Markdown" / "HTML" 또는 "Markdown"

        Returns / 반환값:
            Success flag / 성공 여부
        """
        if not self.enabled:
            logger.debug(f"[텔레그램 알림 OFF] {text[:50]}...")
            return False

        if not self.token or not self.chat_id:
            logger.warning("텔레그램 토큰 또는 채팅 ID가 설정되지 않았습니다.")
            return False

        url = f"{self.base_url}/sendMessage"
        payload = {
            "chat_id": self.chat_id,
            "text": text,
            "parse_mode": parse_mode,
        }

        try:
            response = requests.post(url, json=payload, timeout=10)
            if response.status_code == 200:
                return True
            else:
                logger.error(f"텔레그램 발송 실패: {response.status_code} {response.text}")
                return False
        except requests.exceptions.RequestException as e:
            logger.error(f"텔레그램 연결 오류: {e}")
            return False

    # ──────────────────────────────────────────────────────────
    # Notification functions by type / 알림 유형별 함수
    # ──────────────────────────────────────────────────────────

    def send_buy_signal(
        self,
        ticker: str,
        name: str,
        price: float,
        score: float,
        reason: str = "",
    ) -> bool:
        """
        Buy signal alert. / 매수 신호 알림.

        [Message format / 메시지 형식]
          🟢 Buy signal triggered / 매수 신호 발생
          Ticker: Samsung Electronics (005930) / 종목: 삼성전자 (005930)
          Current price: 75,000 KRW / 현재가: 75,000원
          Score: 82.5 / 점수: 82.5점
          Reason: score threshold exceeded, MA alignment / 이유: 점수 임계값 초과, MA 정배열
        """
        now = datetime.now().strftime("%Y-%m-%d %H:%M")
        text = (
            f"🟢 <b>매수 신호 발생</b>\n"
            f"━━━━━━━━━━━━━━━\n"
            f"📌 종목: <b>{name}</b> ({ticker})\n"
            f"💰 현재가: {price:,.0f}원\n"
            f"📊 종합점수: {score:.1f}점\n"
            f"✅ 사유: {reason}\n"
            f"🕒 시각: {now}"
        )
        return self._send(text)

    def send_sell_signal(
        self,
        ticker: str,
        name: str,
        entry_price: float,
        current_price: float,
        profit_rate: float,
        reason: str,
    ) -> bool:
        """
        Sell signal alert. / 매도 신호 알림.

        Uses 🔴 (take-profit) or ⚠️ (stop-loss) emoji based on P/L. / 수익 여부에 따라 🔴(익절) 또는 ⚠️(손절) 이모지 사용.
        """
        now = datetime.now().strftime("%Y-%m-%d %H:%M")
        emoji = "🔴" if profit_rate > 0 else "⚠️"
        direction = "익절" if profit_rate > 0 else "손절"

        text = (
            f"{emoji} <b>매도 신호 - {direction}</b>\n"
            f"━━━━━━━━━━━━━━━\n"
            f"📌 종목: <b>{name}</b> ({ticker})\n"
            f"📈 매수가: {entry_price:,.0f}원\n"
            f"📉 현재가: {current_price:,.0f}원\n"
            f"💹 수익률: {profit_rate:+.2%}\n"
            f"📝 이유: {reason}\n"
            f"🕒 시각: {now}"
        )
        return self._send(text)

    def send_daily_report(
        self,
        total_value: float,
        daily_return: float,
        positions: List[dict],
        portfolio_return: float,
    ) -> bool:
        """
        Daily portfolio summary report. / 일별 포트폴리오 요약 리포트.

        Can be scheduled to send automatically after market close each day. / 매일 장 마감 후 자동 발송하도록 스케줄링 가능.
        """
        now = datetime.now().strftime("%Y-%m-%d")
        emoji = "📈" if daily_return >= 0 else "📉"

        # Holdings list / 보유 종목 목록
        positions_text = ""
        if positions:
            for pos in positions[:5]:  # Show up to 5 / 최대 5개 표시
                pos_return = pos.get("return", 0)
                pos_emoji = "▲" if pos_return >= 0 else "▼"
                positions_text += (
                    f"  {pos_emoji} {pos.get('name', pos.get('ticker', '?'))} "
                    f"({pos_return:+.1%})\n"
                )
        else:
            positions_text = "  (현금 보유 중)\n"

        text = (
            f"📊 <b>일별 포트폴리오 리포트</b>\n"
            f"📅 날짜: {now}\n"
            f"━━━━━━━━━━━━━━━\n"
            f"{emoji} 당일 수익률: <b>{daily_return:+.2%}</b>\n"
            f"💰 총 자산: {total_value:,.0f}원\n"
            f"📊 전략 누적 수익: {portfolio_return:+.2%}\n"
            f"━━━━━━━━━━━━━━━\n"
            f"📋 보유 종목:\n{positions_text}"
        )
        return self._send(text)

    def send_error_alert(self, error_msg: str) -> bool:
        """System error alert. / 시스템 오류 알림."""
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        text = (
            f"🚨 <b>시스템 오류 발생</b>\n"
            f"🕒 시각: {now}\n"
            f"❗ 오류: {error_msg[:200]}"
        )
        return self._send(text)

    def send_market_crash_alert(self, crash_return: float) -> bool:
        """Market crash alert. / 시장 급락 알림."""
        now = datetime.now().strftime("%Y-%m-%d %H:%M")
        text = (
            f"🚨 <b>시장 급락 감지!</b>\n"
            f"📉 KOSPI 단기 하락: {crash_return:.2%}\n"
            f"⚡ 전 포지션 청산 진행\n"
            f"🕒 시각: {now}"
        )
        return self._send(text)

    def send_text(self, message: str) -> bool:
        """Send a plain text message. / 단순 텍스트 메시지 발송."""
        return self._send(message)

    def test_connection(self) -> bool:
        """Test Telegram connection. / 텔레그램 연결 테스트."""
        if not self.enabled:
            print("텔레그램 알림이 비활성화되어 있습니다. (config.py에서 enable_telegram=True 설정)")
            return False

        success = self._send("✅ 퀀트 트레이딩 시스템 연결 테스트 성공!")
        if success:
            print("텔레그램 연결 성공!")
        else:
            print("텔레그램 연결 실패. 토큰과 채팅 ID를 확인하세요.")
        return success


# ──────────────────────────────────────────────────────────────
# Run test / 실행 테스트
# ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    notifier = TelegramNotifier()

    print("텔레그램 연결 테스트 중...")
    notifier.test_connection()

    print("\n[테스트] 매수 신호 메시지 생성:")
    notifier.send_buy_signal(
        ticker="005930",
        name="삼성전자",
        price=75000,
        score=82.5,
        reason="MA 정배열, 거래량 증가, 점수 82.5",
    )
