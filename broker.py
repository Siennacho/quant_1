"""
broker.py - Legacy KIS Open API module / 레거시 한국투자증권 연동 모듈

⚠️ Use `broker/` package and `--mode paper` for new paper trading /
   새 paper trading은 `broker/` 패키지와 `--mode paper`를 사용하세요.

Features / 주요 기능:
  - KIS API auth and orders / 인증 및 주문 실행
  - Paper/live toggle (legacy) / 모의·실전 전환
  - Balance, buy, sell / 잔고 조회, 매수, 매도

[Design / 설계 원칙]
  - dry_run before live orders / 실제 주문 전 확인 절차
  - Alert on errors / 오류 발생 시 즉시 알림
  - Log all orders / 모든 주문 로그 기록
"""

import requests
import json
import logging
from datetime import datetime
from typing import Optional, Dict, Tuple
import time
import os

from config import config
from notifier import TelegramNotifier

logger = logging.getLogger(__name__)


class KISBroker:
    """
    Korea Investment & Securities Open API client /
    한국투자증권 Open API 연동 클래스

    Paper vs live is controlled by config.is_paper_trading /
    모의투자 → 실전투자 전환은 config.py의 is_paper_trading 설정으로 제어

    Example / 사용 예시:
        broker = KISBroker()
        broker.authenticate()
        balance = broker.get_balance()
        broker.buy_order("005930", 1, 75000)
    """

    def __init__(self, cfg=None):
        self.cfg = cfg or config
        self.bcfg = self.cfg.broker
        self.notifier = TelegramNotifier(cfg)

        self.access_token = None
        self.token_expired_at = None

        # Order history / 주문 이력 저장
        self.order_history = []

        mode = "모의투자" if self.bcfg.is_paper_trading else "실전투자"
        logger.info(f"KISBroker 초기화: {mode} 모드")

    # ──────────────────────────────────────────────────────────
    # 1. Authentication (access token) / 인증 (Access Token 발급)
    # ──────────────────────────────────────────────────────────

    def authenticate(self) -> bool:
        """
        Issue access token (~24h validity, auto-refresh before expiry) /
        Access Token을 발급받습니다.

        Returns / 반환값:
            Success flag / 성공 여부
        """
        if not self.bcfg.app_key or not self.bcfg.app_secret:
            logger.warning(
                "API 키가 설정되지 않았습니다. .env 파일에 "
                "KIS_APP_KEY, KIS_APP_SECRET을 설정하세요."
            )
            return False

        url = f"{self.bcfg.base_url}/oauth2/tokenP"
        headers = {"Content-Type": "application/json"}
        body = {
            "grant_type": "client_credentials",
            "appkey": self.bcfg.app_key,
            "appsecret": self.bcfg.app_secret,
        }

        try:
            response = requests.post(url, headers=headers, json=body, timeout=10)
            result = response.json()

            if response.status_code == 200 and "access_token" in result:
                self.access_token = result["access_token"]
                self.token_expired_at = result.get("access_token_token_expired")
                logger.info(f"인증 성공. 토큰 만료: {self.token_expired_at}")
                return True
            else:
                logger.error(f"인증 실패: {result}")
                return False

        except Exception as e:
            logger.error(f"인증 오류: {e}")
            return False

    def _get_headers(self, tr_id: str) -> Dict[str, str]:
        """Build common API request headers / API 요청 공통 헤더 생성"""
        if not self.access_token:
            raise ValueError("인증이 필요합니다. authenticate()를 먼저 호출하세요.")

        return {
            "Content-Type": "application/json",
            "authorization": f"Bearer {self.access_token}",
            "appkey": self.bcfg.app_key,
            "appsecret": self.bcfg.app_secret,
            "tr_id": tr_id,
            "custtype": "P",  # Personal account / 개인
        }

    # ──────────────────────────────────────────────────────────
    # 2. Balance inquiry / 잔고 조회
    # ──────────────────────────────────────────────────────────

    def get_balance(self) -> Dict:
        """
        Fetch account cash and holdings /
        계좌 잔고 및 보유 종목을 조회합니다.

        Returns / 반환값:
            {
                "cash"      : cash balance (KRW) / 예수금 (원),
                "total"     : total NAV / 총 평가금액,
                "positions" : list of holdings / 보유 종목 리스트
            }
        """
        # Paper vs live use different tr_id / 모의투자와 실전 tr_id가 다름
        if self.bcfg.is_paper_trading:
            tr_id = "VTTC8434R"
        else:
            tr_id = "TTTC8434R"

        url = f"{self.bcfg.base_url}/uapi/domestic-stock/v1/trading/inquire-balance"

        # Split account number (8 + 2 digits) / 계좌번호 분리 (앞 8자리 - 뒤 2자리)
        acct = self.bcfg.account_number
        acct_no = acct[:8] if len(acct) >= 8 else acct
        acct_prod = acct[8:] if len(acct) > 8 else "01"

        params = {
            "CANO": acct_no,
            "ACNT_PRDT_CD": acct_prod,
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
            response = requests.get(
                url,
                headers=self._get_headers(tr_id),
                params=params,
                timeout=10,
            )
            result = response.json()

            if result.get("rt_cd") == "0":
                output2 = result.get("output2", [{}])[0]
                positions = []
                for item in result.get("output1", []):
                    qty = int(item.get("hldg_qty", 0))
                    if qty > 0:
                        avg_price = float(item.get("pchs_avg_pric", 0))
                        current_price = float(item.get("prpr", 0))
                        profit_rate = (current_price - avg_price) / avg_price if avg_price > 0 else 0
                        positions.append({
                            "ticker": item.get("pdno", ""),
                            "name": item.get("prdt_name", ""),
                            "qty": qty,
                            "avg_price": avg_price,
                            "current_price": current_price,
                            "profit_rate": profit_rate,
                        })

                return {
                    "cash": float(output2.get("dnca_tot_amt", 0)),
                    "total": float(output2.get("tot_evlu_amt", 0)),
                    "positions": positions,
                }
            else:
                logger.error(f"잔고 조회 실패: {result.get('msg1')}")
                return {"cash": 0, "total": 0, "positions": []}

        except Exception as e:
            logger.error(f"잔고 조회 오류: {e}")
            return {"cash": 0, "total": 0, "positions": []}

    # ──────────────────────────────────────────────────────────
    # 3. Current price / 현재가 조회
    # ──────────────────────────────────────────────────────────

    def get_current_price(self, ticker: str) -> float:
        """
        Fetch latest price for a ticker /
        종목 현재가 조회

        Args / 인자:
            ticker: Symbol (e.g. "005930") / 종목 코드

        Returns / 반환값:
            Price in KRW, 0 on failure / 현재가 (원), 실패 시 0
        """
        url = f"{self.bcfg.base_url}/uapi/domestic-stock/v1/quotations/inquire-price"
        params = {"FID_COND_MRKT_DIV_CODE": "J", "FID_INPUT_ISCD": ticker}

        try:
            response = requests.get(
                url,
                headers=self._get_headers("FHKST01010100"),
                params=params,
                timeout=5,
            )
            result = response.json()

            if result.get("rt_cd") == "0":
                return float(result["output"]["stck_prpr"])
            else:
                logger.error(f"현재가 조회 실패: {ticker} - {result.get('msg1')}")
                return 0.0

        except Exception as e:
            logger.error(f"현재가 조회 오류: {ticker} - {e}")
            return 0.0

    # ──────────────────────────────────────────────────────────
    # 4. Buy order / 매수 주문
    # ──────────────────────────────────────────────────────────

    def buy_order(
        self,
        ticker: str,
        quantity: int,
        price: float = 0,
        order_type: str = "market",
        dry_run: bool = False,
    ) -> Tuple[bool, str]:
        """
        Place a buy order /
        매수 주문을 실행합니다.

        Args / 인자:
            ticker    : Symbol / 종목 코드
            quantity  : Shares / 매수 수량
            price     : Limit price (0 = market) / 지정가 (0이면 시장가)
            order_type: "market" or "limit" / "market" (시장가) 또는 "limit" (지정가)
            dry_run   : Log only, no order / True면 실제 주문 없이 로그만 기록

        Returns / 반환값:
            (success, order_no or error) / (성공 여부, 주문 번호 또는 오류 메시지)
        """
        if dry_run:
            logger.info(f"[DRY RUN] 매수: {ticker} {quantity}주 @ {price:,.0f}원")
            return True, "dry_run"

        # Paper trading tr_id / 모의투자 tr_id
        if self.bcfg.is_paper_trading:
            tr_id = "VTTC0802U"  # Paper buy / 모의 매수
        else:
            tr_id = "TTTC0802U"  # Live buy / 실전 매수

        # Order type codes: "00" limit, "01" market / "00": 지정가, "01": 시장가
        ord_dvsn = "01" if order_type == "market" else "00"
        ord_price = "0" if order_type == "market" else str(int(price))

        acct = self.bcfg.account_number
        body = {
            "CANO": acct[:8],
            "ACNT_PRDT_CD": acct[8:] if len(acct) > 8 else "01",
            "PDNO": ticker,
            "ORD_DVSN": ord_dvsn,
            "ORD_QTY": str(quantity),
            "ORD_UNPR": ord_price,
        }

        url = f"{self.bcfg.base_url}/uapi/domestic-stock/v1/trading/order-cash"

        try:
            response = requests.post(
                url,
                headers=self._get_headers(tr_id),
                json=body,
                timeout=10,
            )
            result = response.json()

            if result.get("rt_cd") == "0":
                order_no = result.get("output", {}).get("ODNO", "")
                logger.info(f"매수 주문 성공: {ticker} {quantity}주 | 주문번호: {order_no}")

                # Persist order history / 주문 이력 저장
                self.order_history.append({
                    "type": "BUY",
                    "ticker": ticker,
                    "quantity": quantity,
                    "price": price,
                    "order_no": order_no,
                    "time": datetime.now().isoformat(),
                })
                return True, order_no
            else:
                error_msg = result.get("msg1", "알 수 없는 오류")
                logger.error(f"매수 주문 실패: {ticker} - {error_msg}")
                return False, error_msg

        except Exception as e:
            logger.error(f"매수 주문 오류: {ticker} - {e}")
            return False, str(e)

    # ──────────────────────────────────────────────────────────
    # 5. Sell order / 매도 주문
    # ──────────────────────────────────────────────────────────

    def sell_order(
        self,
        ticker: str,
        quantity: int,
        price: float = 0,
        order_type: str = "market",
        dry_run: bool = False,
    ) -> Tuple[bool, str]:
        """
        Place a sell order /
        매도 주문을 실행합니다.

        Args / 인자:
            ticker    : Symbol / 종목 코드
            quantity  : Shares / 매도 수량
            price     : Limit price (0 = market) / 지정가 (0이면 시장가)
            order_type: "market" or "limit" / "market" (시장가) 또는 "limit" (지정가)
            dry_run   : Log only, no order / True면 실제 주문 없이 로그만 기록

        Returns / 반환값:
            (success, order_no or error) / (성공 여부, 주문 번호 또는 오류 메시지)
        """
        if dry_run:
            logger.info(f"[DRY RUN] 매도: {ticker} {quantity}주 @ {price:,.0f}원")
            return True, "dry_run"

        if self.bcfg.is_paper_trading:
            tr_id = "VTTC0801U"  # Paper sell / 모의 매도
        else:
            tr_id = "TTTC0801U"  # Live sell / 실전 매도

        ord_dvsn = "01" if order_type == "market" else "00"
        ord_price = "0" if order_type == "market" else str(int(price))

        acct = self.bcfg.account_number
        body = {
            "CANO": acct[:8],
            "ACNT_PRDT_CD": acct[8:] if len(acct) > 8 else "01",
            "PDNO": ticker,
            "ORD_DVSN": ord_dvsn,
            "ORD_QTY": str(quantity),
            "ORD_UNPR": ord_price,
        }

        url = f"{self.bcfg.base_url}/uapi/domestic-stock/v1/trading/order-cash"

        try:
            response = requests.post(
                url,
                headers=self._get_headers(tr_id),
                json=body,
                timeout=10,
            )
            result = response.json()

            if result.get("rt_cd") == "0":
                order_no = result.get("output", {}).get("ODNO", "")
                logger.info(f"매도 주문 성공: {ticker} {quantity}주 | 주문번호: {order_no}")

                self.order_history.append({
                    "type": "SELL",
                    "ticker": ticker,
                    "quantity": quantity,
                    "price": price,
                    "order_no": order_no,
                    "time": datetime.now().isoformat(),
                })
                return True, order_no
            else:
                error_msg = result.get("msg1", "알 수 없는 오류")
                logger.error(f"매도 주문 실패: {ticker} - {error_msg}")
                return False, error_msg

        except Exception as e:
            logger.error(f"매도 주문 오류: {ticker} - {e}")
            return False, str(e)

    # ──────────────────────────────────────────────────────────
    # 6. Daily scan (scheduler hook) / 실시간 운영 로직 (스케줄러와 연동)
    # ──────────────────────────────────────────────────────────

    def run_daily_scan(
        self,
        universe_data: Dict,
        featured_data: Dict,
        market_data,
        dry_run: bool = True,
    ):
        """
        Intraday scan: review exits and new entries /
        매일 장 중에 실행되는 스캔 로직

        [Recommended window / 권장 실행 시간]
          09:30–15:20 KST; automate via cron or schedule /
          09:30 ~ 15:20 (장 중 실행), cron 또는 schedule 라이브러리로 자동화

        [When dry_run=True / dry_run=True일 때]
          Telegram signals only; test before dry_run=False /
          실제 주문 없이 신호만 텔레그램으로 알림, 충분히 테스트 후 dry_run=False

        Args / 인자:
            universe_data: {ticker: DataFrame} / {종목코드: DataFrame}
            featured_data: Feature-enriched data / 특징이 추가된 데이터
            market_data  : KOSPI index / KOSPI 지수 데이터
            dry_run      : Signals only if True / True면 신호만 발송
        """
        from scoring import StockScorer
        from feature_engineering import FeatureEngineer

        scorer = StockScorer(self.cfg)
        fe = FeatureEngineer(self.cfg)

        logger.info(f"=== 일별 스캔 시작 ({datetime.now()}) ===")

        # Current balance / 현재 잔고 조회
        balance = self.get_balance()
        cash = balance.get("cash", 0)
        positions = {p["ticker"]: p for p in balance.get("positions", [])}

        logger.info(f"현금: {cash:,.0f}원, 보유종목: {len(positions)}개")

        # ── Review holdings for exit / 보유 종목 매도 검토 ──────────────────────────
        for ticker, pos in positions.items():
            if ticker not in featured_data:
                continue

            df = featured_data[ticker]
            current_price = self.get_current_price(ticker)
            if current_price <= 0:
                continue

            entry_price = pos["avg_price"]
            profit_rate = (current_price - entry_price) / entry_price

            # Simple exit rules / 간단한 매도 조건 체크
            scfg = self.cfg.strategy
            should_sell = False
            reason = ""

            if profit_rate >= scfg.take_profit:
                should_sell = True
                reason = f"목표 수익 달성 ({profit_rate:+.1%})"
            elif profit_rate <= scfg.stop_loss:
                should_sell = True
                reason = f"손절 ({profit_rate:+.1%})"

            if should_sell:
                if dry_run:
                    self.notifier.send_sell_signal(
                        ticker, pos.get("name", ticker),
                        entry_price, current_price, profit_rate, reason
                    )
                    logger.info(f"[DRY RUN] 매도 신호: {ticker} | {reason}")
                else:
                    success, order_no = self.sell_order(ticker, pos["qty"])
                    if success:
                        self.notifier.send_sell_signal(
                            ticker, pos.get("name", ticker),
                            entry_price, current_price, profit_rate, reason
                        )

                time.sleep(0.5)

        # ── Review new buys / 신규 매수 검토 ────────────────────────────────
        max_new_positions = self.cfg.portfolio.max_positions - len(positions)
        if max_new_positions > 0 and cash > 1_000_000:

            score_df = scorer.score_all(featured_data)
            if not score_df.empty:
                top_stocks = scorer.get_top_stocks(score_df)

                for ticker, row in top_stocks.iterrows():
                    if ticker in positions:
                        continue
                    if max_new_positions <= 0:
                        break

                    current_price = self.get_current_price(ticker)
                    if current_price <= 0:
                        continue

                    buy_signal, reason = scorer.check_buy_signal(
                        featured_data[ticker], row["total_score"], market_data
                    )

                    if buy_signal:
                        invest_amount = min(
                            cash * self.cfg.portfolio.max_position_size,
                            cash / max_new_positions,
                        )
                        shares = int(invest_amount / current_price)

                        if shares > 0:
                            if dry_run:
                                self.notifier.send_buy_signal(
                                    ticker, ticker, current_price,
                                    row["total_score"], reason
                                )
                                logger.info(f"[DRY RUN] 매수 신호: {ticker} | 점수: {row['total_score']:.1f}")
                            else:
                                success, order_no = self.buy_order(ticker, shares)
                                if success:
                                    self.notifier.send_buy_signal(
                                        ticker, ticker, current_price,
                                        row["total_score"], reason
                                    )

                            max_new_positions -= 1
                            time.sleep(0.5)

        logger.info("=== 일별 스캔 완료 ===")
