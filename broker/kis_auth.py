"""
kis_auth.py - KIS OAuth token issuance and refresh / OAuth 토큰 발급·갱신

Paper-trading API only. Token valid ~24 hours.
모의투자 API 전용. 토큰은 약 24시간 유효합니다.
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timedelta
from typing import Optional

import requests

from config.broker_config import BrokerLiveConfig, broker_config

logger = logging.getLogger(__name__)


class KISAuth:
    """OAuth2 client_credentials token management / OAuth2 client_credentials 토큰 관리."""

    def __init__(self, cfg: Optional[BrokerLiveConfig] = None):
        """
        Args / 인자:
            cfg: Broker settings (default: broker_config) / 브로커 설정 (기본: broker_config)
        """
        self.cfg = cfg or broker_config
        self.access_token: Optional[str] = None
        self.token_expired_at: Optional[datetime] = None

    def _parse_expiry(self, expired_str: str) -> datetime:
        """Parse expiry timestamp string from API response into datetime / API 응답의 만료 시각 문자열을 datetime으로 변환."""
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S"):
            try:
                return datetime.strptime(expired_str, fmt)
            except ValueError:
                continue
        # On parse failure, assume expiry in 23 hours / 파싱 실패 시 23시간 후 만료로 가정
        return datetime.now() + timedelta(hours=23)

    def is_token_valid(self) -> bool:
        """Check token exists and is valid until 5 minutes before expiry / 토큰이 존재하고 만료 5분 전까지 유효한지 확인."""
        if not self.access_token or not self.token_expired_at:
            return False
        return datetime.now() < (self.token_expired_at - timedelta(minutes=5))

    def authenticate(self) -> bool:
        """
        Issue an access token / 액세스 토큰 발급.

        Returns / 반환값:
            Whether issuance succeeded / 성공 여부
        """
        url = f"{self.cfg.base_url}/oauth2/tokenP"
        headers = {"Content-Type": "application/json"}
        body = {
            "grant_type": "client_credentials",
            "appkey": self.cfg.app_key,
            "appsecret": self.cfg.app_secret,
        }

        try:
            response = requests.post(
                url, headers=headers, json=body, timeout=self.cfg.request_timeout_sec
            )
            result = response.json()

            if response.status_code == 200 and "access_token" in result:
                self.access_token = result["access_token"]
                expired_raw = result.get(
                    "access_token_token_expired", ""
                )
                if expired_raw:
                    self.token_expired_at = self._parse_expiry(expired_raw)
                else:
                    self.token_expired_at = datetime.now() + timedelta(hours=23)

                logger.info("KIS OAuth 인증 성공 (모의투자). 만료: %s", self.token_expired_at)
                return True

            logger.error("KIS OAuth 인증 실패: %s", result)
            return False

        except requests.RequestException as exc:
            logger.error("KIS OAuth 인증 오류: %s", exc)
            return False

    def ensure_token(self) -> str:
        """
        Return a valid token; refresh automatically if needed / 유효한 토큰을 반환. 필요 시 자동 갱신.

        Returns / 반환값:
            access_token string / access_token 문자열

        Raises / 예외:
            RuntimeError: On authentication failure / 인증 실패 시
        """
        if not self.is_token_valid():
            ok = self.authenticate()
            if not ok:
                raise RuntimeError("KIS OAuth 인증에 실패했습니다.")

        assert self.access_token is not None
        return self.access_token

    def get_auth_headers(self, tr_id: str) -> dict:
        """
        Build common API request headers / API 요청용 공통 헤더 생성.

        Args / 인자:
            tr_id: Transaction ID (paper VTTC*; live TTTC* — this package uses VTTC only) / 거래 ID (모의투자 VTTC*, 실전 TTTC* — 본 패키지는 VTTC만 사용)

        Returns / 반환값:
            HTTP headers dict / HTTP 헤더 dict
        """
        token = self.ensure_token()
        return {
            "Content-Type": "application/json",
            "authorization": f"Bearer {token}",
            "appkey": self.cfg.app_key,
            "appsecret": self.cfg.app_secret,
            "tr_id": tr_id,
            "custtype": "P",
        }

    def invalidate(self) -> None:
        """Invalidate token cache (for 401 retry) / 토큰 캐시 무효화 (401 재시도용)."""
        self.access_token = None
        self.token_expired_at = None
        time.sleep(0.1)
