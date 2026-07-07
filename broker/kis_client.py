"""
kis_client.py - KIS REST API wrapper (paper only) / REST API 래퍼 (모의투자 전용)

Includes retry, timeout, and error logging.
retry, timeout, logging을 포함합니다.
"""

from __future__ import annotations

import logging
import time
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import requests

from broker.kis_auth import KISAuth
from config.broker_config import BrokerLiveConfig, broker_config

logger = logging.getLogger(__name__)


def _error_logger(cfg: BrokerLiveConfig):
    """Lazy import to avoid circular dependencies / 순환 import 방지를 위한 지연 import."""
    from live.logger_utils import ErrorLogger
    return ErrorLogger(cfg)


class KISClient:
    """KIS Open API REST client / 한국투자증권 Open API REST 클라이언트."""

    def __init__(
        self,
        cfg: Optional[BrokerLiveConfig] = None,
        auth: Optional[KISAuth] = None,
    ):
        """
        Args / 인자:
            cfg: Broker settings / 브로커 설정
            auth: Auth object (created if omitted) / 인증 객체 (없으면 새로 생성)
        """
        self.cfg = cfg or broker_config
        self.auth = auth or KISAuth(self.cfg)
        self.error_logger = _error_logger(self.cfg)
        self._last_request_at: float = 0.0

    def _rate_limit_wait(self) -> None:
        """Space consecutive requests to ease rate limiting / 연속 요청 간격을 두어 rate limit을 완화합니다."""
        elapsed = time.time() - self._last_request_at
        if elapsed < self.cfg.min_request_interval_sec:
            time.sleep(self.cfg.min_request_interval_sec - elapsed)

    def _request(
        self,
        method: str,
        path: str,
        tr_id: str,
        params: Optional[Dict[str, Any]] = None,
        json_body: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Common HTTP request with retry / 공통 HTTP 요청 (retry 포함).

        Args / 인자:
            method: GET or POST / GET 또는 POST
            path: API path (excluding base_url) / API 경로 (base_url 제외)
            tr_id: Transaction ID / 거래 ID
            params: Query parameters / 쿼리 파라미터
            json_body: POST request body / POST 요청 본문

        Returns / 반환값:
            API JSON response / API JSON 응답

        Raises / 예외:
            RuntimeError: When all retries fail / 모든 재시도 실패 시
        """
        url = f"{self.cfg.base_url}{path}"
        last_error: Optional[str] = None

        for attempt in range(1, self.cfg.max_retries + 1):
            self._rate_limit_wait()
            try:
                headers = self.auth.get_auth_headers(tr_id)
                response = requests.request(
                    method,
                    url,
                    headers=headers,
                    params=params,
                    json=json_body,
                    timeout=self.cfg.request_timeout_sec,
                )
                self._last_request_at = time.time()

                if response.status_code == 401 and attempt < self.cfg.max_retries:
                    logger.warning("401 Unauthorized — 토큰 재발급 후 재시도")
                    self.auth.invalidate()
                    self.error_logger.log(
                        "authentication_failure",
                        {"attempt": attempt, "path": path},
                    )
                    time.sleep(self.cfg.retry_backoff_sec * attempt)
                    continue

                if response.status_code == 429:
                    self.error_logger.log(
                        "rate_limit",
                        {"attempt": attempt, "path": path},
                    )
                    time.sleep(self.cfg.retry_backoff_sec * attempt)
                    continue

                result = response.json()
                if result.get("rt_cd") != "0":
                    msg = result.get("msg1", "unknown")
                    logger.warning("API rt_cd != 0: %s | %s", path, msg)
                return result

            except requests.Timeout as exc:
                last_error = str(exc)
                self.error_logger.log(
                    "api_timeout",
                    {"attempt": attempt, "path": path, "error": last_error},
                )
                logger.warning("API timeout (%s/%s): %s", attempt, self.cfg.max_retries, path)
                time.sleep(self.cfg.retry_backoff_sec * attempt)

            except requests.RequestException as exc:
                last_error = str(exc)
                self.error_logger.log(
                    "api_error",
                    {"attempt": attempt, "path": path, "error": last_error},
                )
                time.sleep(self.cfg.retry_backoff_sec * attempt)

        raise RuntimeError(f"API 요청 실패 ({path}): {last_error}")

    def _account_params(self) -> Dict[str, str]:
        """Common account parameters / 계좌 공통 파라미터."""
        return {
            "CANO": self.cfg.account_no,
            "ACNT_PRDT_CD": self.cfg.account_product_code,
        }

    def get_current_price(self, ticker: str) -> float:
        """
        Fetch current price for a ticker / 종목 현재가 조회.

        Args / 인자:
            ticker: Ticker code (6 digits) / 종목 코드 (6자리)

        Returns / 반환값:
            Current price (KRW); 0.0 on failure / 현재가 (원). 실패 시 0.0
        """
        try:
            result = self._request(
                "GET",
                "/uapi/domestic-stock/v1/quotations/inquire-price",
                "FHKST01010100",
                params={"FID_COND_MRKT_DIV_CODE": "J", "FID_INPUT_ISCD": ticker},
            )
            if result.get("rt_cd") == "0":
                return float(result["output"]["stck_prpr"])
        except Exception as exc:
            logger.error("현재가 조회 실패 %s: %s", ticker, exc)
        return 0.0

    def get_orderbook(self, ticker: str) -> Dict[str, float]:
        """
        Fetch order book (best bid/ask) / 호가(매수/매도 1호가) 조회.

        Args / 인자:
            ticker: Ticker code / 종목 코드

        Returns / 반환값:
            {"best_bid", "best_ask", "spread_pct", "current_price"}
        """
        default = {
            "best_bid": 0.0,
            "best_ask": 0.0,
            "spread_pct": 0.0,
            "current_price": 0.0,
        }
        try:
            result = self._request(
                "GET",
                "/uapi/domestic-stock/v1/quotations/inquire-asking-price-exp-ccn",
                "FHKST01010200",
                params={
                    "FID_COND_MRKT_DIV_CODE": "J",
                    "FID_INPUT_ISCD": ticker,
                },
            )
            if result.get("rt_cd") != "0":
                return default

            output = result.get("output1", {})
            best_bid = float(output.get("bidp1", 0) or 0)
            best_ask = float(output.get("askp1", 0) or 0)
            current = self.get_current_price(ticker)
            mid = (best_bid + best_ask) / 2 if best_bid and best_ask else current
            spread_pct = (best_ask - best_bid) / mid if mid > 0 else 0.0

            return {
                "best_bid": best_bid,
                "best_ask": best_ask,
                "spread_pct": spread_pct,
                "current_price": current or mid,
            }
        except Exception as exc:
            logger.error("호가 조회 실패 %s: %s", ticker, exc)
            return default

    def get_account_balance(self) -> Dict[str, Any]:
        """
        Fetch account cash and total valuation / 계좌 예수금·총평가 조회.

        Returns / 반환값:
            {"cash", "total", "positions": [...]}
        """
        tr_id = "VTTC8434R"  # Paper-trading balance / 모의투자 잔고
        params = {
            **self._account_params(),
            "AFHR_FLPR_YN": "N",
            "OFL_YN": "",
            "INQR_DVSN": "02",
            "UNPR_DVSN": "01",
            "FUND_STTL_ICLD_YN": "N",
            "FNCG_AMT_AUTO_RDPT_YN": "N",
            "PRCS_DVSN": "01",
            "CTX_AREA_FK100": "",
            "CTX_AREA_NK100": "",
        }

        try:
            result = self._request(
                "GET",
                "/uapi/domestic-stock/v1/trading/inquire-balance",
                tr_id,
                params=params,
            )
            if result.get("rt_cd") != "0":
                return {"cash": 0.0, "total": 0.0, "positions": []}

            output2 = result.get("output2", [{}])[0]
            positions: List[Dict[str, Any]] = []
            for item in result.get("output1", []):
                qty = int(item.get("hldg_qty", 0) or 0)
                if qty <= 0:
                    continue
                avg_price = float(item.get("pchs_avg_pric", 0) or 0)
                current_price = float(item.get("prpr", 0) or 0)
                profit_rate = (
                    (current_price - avg_price) / avg_price if avg_price > 0 else 0.0
                )
                positions.append(
                    {
                        "ticker": item.get("pdno", ""),
                        "name": item.get("prdt_name", ""),
                        "qty": qty,
                        "avg_price": avg_price,
                        "current_price": current_price,
                        "profit_rate": profit_rate,
                        "eval_profit": float(item.get("evlu_pfls_amt", 0) or 0),
                    }
                )

            return {
                "cash": float(output2.get("dnca_tot_amt", 0) or 0),
                "total": float(output2.get("tot_evlu_amt", 0) or 0),
                "positions": positions,
            }
        except Exception as exc:
            logger.error("잔고 조회 실패: %s", exc)
            return {"cash": 0.0, "total": 0.0, "positions": []}

    def get_positions(self) -> List[Dict[str, Any]]:
        """Return held positions only / 보유 종목 목록만 반환."""
        return self.get_account_balance().get("positions", [])

    def send_order(
        self,
        ticker: str,
        quantity: int,
        price: int,
        side: str,
    ) -> Tuple[bool, str]:
        """
        Send a limit order (market orders prohibited) / 지정가 주문 전송 (시장가 금지).

        Args / 인자:
            ticker: Ticker code / 종목 코드
            quantity: Quantity / 수량
            price: Limit price (KRW, integer) / 지정가 (원, 정수)
            side: "BUY" or "SELL" / "BUY" 또는 "SELL"

        Returns / 반환값:
            (success, order number or error message) / (성공 여부, 주문번호 또는 오류 메시지)
        """
        if side.upper() == "BUY":
            tr_id = "VTTC0802U"
        elif side.upper() == "SELL":
            tr_id = "VTTC0801U"
        else:
            return False, f"invalid side: {side}"

        body = {
            **self._account_params(),
            "PDNO": ticker,
            "ORD_DVSN": "00",  # Limit orders only / 지정가만
            "ORD_QTY": str(quantity),
            "ORD_UNPR": str(price),
        }

        try:
            result = self._request(
                "POST",
                "/uapi/domestic-stock/v1/trading/order-cash",
                tr_id,
                json_body=body,
            )
            if result.get("rt_cd") == "0":
                order_no = result.get("output", {}).get("ODNO", "")
                logger.info(
                    "주문 접수: %s %s %d주 @ %d원 | ODNO=%s",
                    side, ticker, quantity, price, order_no,
                )
                return True, order_no

            error_msg = result.get("msg1", "unknown")
            self.error_logger.log(
                "rejected_order",
                {
                    "ticker": ticker,
                    "side": side,
                    "quantity": quantity,
                    "price": price,
                    "message": error_msg,
                },
            )
            return False, error_msg

        except Exception as exc:
            self.error_logger.log(
                "rejected_order",
                {"ticker": ticker, "side": side, "error": str(exc)},
            )
            return False, str(exc)

    def cancel_order(self, order_no: str, ticker: str, quantity: int) -> Tuple[bool, str]:
        """
        Cancel an order / 주문 취소.

        Args / 인자:
            order_no: Original order number / 원주문번호
            ticker: Ticker code / 종목 코드
            quantity: Quantity to cancel / 취소 수량

        Returns / 반환값:
            (success, message) / (성공 여부, 메시지)
        """
        tr_id = "VTTC0803U"  # Paper-trading cancel / 모의투자 취소
        body = {
            **self._account_params(),
            "KRX_FWDG_ORD_ORGNO": "",
            "ORGN_ODNO": order_no,
            "ORD_DVSN": "00",
            "RVSE_CNCL_DVSN_CD": "02",  # Cancel / 취소
            "ORD_QTY": str(quantity),
            "ORD_UNPR": "0",
            "PDNO": ticker,
        }

        try:
            result = self._request(
                "POST",
                "/uapi/domestic-stock/v1/trading/order-rvsecncl",
                tr_id,
                json_body=body,
            )
            if result.get("rt_cd") == "0":
                return True, "cancelled"
            return False, result.get("msg1", "cancel failed")
        except Exception as exc:
            return False, str(exc)

    def get_order_status(self, order_no: str) -> Dict[str, Any]:
        """
        Look up order status from today's order/fill history / 당일 주문·체결 내역에서 주문 상태 조회.

        Args / 인자:
            order_no: Order number / 주문번호

        Returns / 반환값:
            {"status", "filled_qty", "remaining_qty", "avg_fill_price", "raw"}
        """
        tr_id = "VTTC8001R"  # Paper-trading order/fill inquiry / 모의투자 주문체결 조회
        params = {
            **self._account_params(),
            "INQR_DVSN": "00",
            "CTX_AREA_FK100": "",
            "CTX_AREA_NK100": "",
        }

        default = {
            "status": "UNKNOWN",
            "filled_qty": 0,
            "remaining_qty": 0,
            "avg_fill_price": 0.0,
            "raw": {},
        }

        try:
            result = self._request(
                "GET",
                "/uapi/domestic-stock/v1/trading/inquire-daily-ccld",
                tr_id,
                params=params,
            )
            if result.get("rt_cd") != "0":
                return default

            for item in result.get("output1", []):
                if str(item.get("odno", "")) == str(order_no):
                    total_qty = int(item.get("ord_qty", 0) or 0)
                    filled_qty = int(item.get("tot_ccld_qty", 0) or 0)
                    remaining = max(total_qty - filled_qty, 0)
                    avg_price = float(item.get("avg_prvs", 0) or 0)
                    status_code = item.get("ord_stts_name", "UNKNOWN")

                    if filled_qty == 0:
                        status = "PENDING"
                    elif remaining > 0:
                        status = "PARTIAL"
                    else:
                        status = "FILLED"

                    return {
                        "status": status,
                        "status_name": status_code,
                        "filled_qty": filled_qty,
                        "remaining_qty": remaining,
                        "avg_fill_price": avg_price,
                        "raw": item,
                    }

            return {**default, "status": "NOT_FOUND"}

        except Exception as exc:
            logger.error("주문 상태 조회 실패 %s: %s", order_no, exc)
            return default
