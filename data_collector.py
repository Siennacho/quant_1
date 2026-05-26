"""
data_collector.py - 1단계: 한국 주식 데이터 수집 모듈

주요 기능:
  - pykrx를 활용해 KOSPI/KOSDAQ OHLCV 데이터 수집
  - KOSPI 지수 데이터 수집
  - 캐시 기능으로 반복 다운로드 방지
  - 이상치 데이터 정제

[라이브러리 선택 이유]
  pykrx    : 한국거래소 공식 데이터, 무료, 설치 쉬움 → 주력 사용
  FinanceDataReader : 다양한 종목 목록 조회에 보조 사용
  yfinance : 글로벌 데이터 참고용 (한국 데이터는 부정확할 수 있음)
"""

import os
import time
import pickle
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm

# pykrx: pip install pykrx
try:
    from pykrx import stock as krx_stock
    PYKRX_AVAILABLE = True
except ImportError:
    PYKRX_AVAILABLE = False
    logging.warning("pykrx가 설치되지 않았습니다. pip install pykrx 실행 필요")

# FinanceDataReader: pip install finance-datareader
try:
    import FinanceDataReader as fdr
    FDR_AVAILABLE = True
except ImportError:
    FDR_AVAILABLE = False
    logging.warning("FinanceDataReader가 설치되지 않았습니다.")

from config import config

# 로거 설정
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("logs/data_collector.log", encoding="utf-8"),
    ],
)
logger = logging.getLogger(__name__)


class DataCollector:
    """
    한국 주식 데이터 수집 클래스

    사용 예시:
        collector = DataCollector()
        df_prices = collector.get_stock_data("005930", "2023-01-01", "2023-12-31")
        universe = collector.get_universe_data("2023-01-01", "2023-12-31")
    """

    def __init__(self, cfg=None):
        self.cfg = cfg or config
        # 캐시 폴더 생성
        os.makedirs(self.cfg.data.cache_dir, exist_ok=True)
        os.makedirs("logs", exist_ok=True)

    # ──────────────────────────────────────────────────────────
    # 1. 유니버스(종목 목록) 가져오기
    # ──────────────────────────────────────────────────────────

    def get_ticker_list(self, market: str = "KOSPI") -> List[str]:
        """
        거래소에서 종목 코드 목록을 가져옵니다.

        Args:
            market: "KOSPI", "KOSDAQ", "KOSPI200" 중 하나

        Returns:
            종목 코드 리스트 (예: ["005930", "000660", ...])
        """
        cache_key = f"tickers_{market}_{datetime.now().strftime('%Y%m%d')}"
        cache_path = os.path.join(self.cfg.data.cache_dir, f"{cache_key}.pkl")

        # 캐시에 오늘 데이터가 있으면 재사용
        if os.path.exists(cache_path):
            logger.info(f"캐시에서 종목 목록 불러오기: {market}")
            with open(cache_path, "rb") as f:
                return pickle.load(f)

        logger.info(f"종목 목록 다운로드 시작: {market}")
        tickers = []

        if not PYKRX_AVAILABLE:
            logger.error("pykrx가 없어 종목 목록을 가져올 수 없습니다.")
            return []

        try:
            if market == "KOSPI200":
                # KOSPI 200 구성 종목
                tickers = krx_stock.get_index_portfolio_deposit_file("1028")
            elif market == "KOSPI":
                tickers = krx_stock.get_market_ticker_list(market="KOSPI")
            elif market == "KOSDAQ":
                tickers = krx_stock.get_market_ticker_list(market="KOSDAQ")
            elif market == "ALL":
                kospi = krx_stock.get_market_ticker_list(market="KOSPI")
                kosdaq = krx_stock.get_market_ticker_list(market="KOSDAQ")
                tickers = kospi + kosdaq

            logger.info(f"종목 수: {len(tickers)}개")

            # 캐시 저장
            with open(cache_path, "wb") as f:
                pickle.dump(tickers, f)

        except Exception as e:
            logger.error(f"종목 목록 수집 실패: {e}")

        return tickers

    # ──────────────────────────────────────────────────────────
    # 2. 개별 종목 OHLCV 데이터 수집
    # ──────────────────────────────────────────────────────────

    def get_stock_data(
        self,
        ticker: str,
        start_date: str,
        end_date: str,
        use_cache: bool = True,
    ) -> Optional[pd.DataFrame]:
        """
        개별 종목의 일봉 OHLCV 데이터를 가져옵니다.

        Args:
            ticker    : 종목 코드 (예: "005930" = 삼성전자)
            start_date: 시작일 (예: "2023-01-01")
            end_date  : 종료일 (예: "2023-12-31")
            use_cache : True면 캐시 파일 사용

        Returns:
            DataFrame (날짜 인덱스, 컬럼: Open, High, Low, Close, Volume)
            실패 시 None 반환
        """
        # 날짜 형식 통일 (YYYYMMDD)
        start_str = start_date.replace("-", "")
        end_str = end_date.replace("-", "")
        cache_path = os.path.join(
            self.cfg.data.cache_dir, f"{ticker}_{start_str}_{end_str}.pkl"
        )

        if use_cache and os.path.exists(cache_path):
            with open(cache_path, "rb") as f:
                return pickle.load(f)

        if not PYKRX_AVAILABLE:
            return None

        try:
            # pykrx로 OHLCV 데이터 가져오기
            df = krx_stock.get_market_ohlcv_by_date(
                fromdate=start_str,
                todate=end_str,
                ticker=ticker,
            )

            if df is None or len(df) < 20:
                return None

            # 컬럼명 영문으로 통일
            df.columns = ["Open", "High", "Low", "Close", "Volume", "TurnoverValue"]
            df.index = pd.to_datetime(df.index)
            df.index.name = "Date"

            # 이상치 제거: 가격이 0이거나 거래량이 0인 날 제거
            df = df[(df["Close"] > 0) & (df["Volume"] > 0)]

            # 캐시 저장
            if use_cache:
                with open(cache_path, "wb") as f:
                    pickle.dump(df, f)

            return df

        except Exception as e:
            logger.debug(f"{ticker} 데이터 수집 실패: {e}")
            return None

    # ──────────────────────────────────────────────────────────
    # 3. KOSPI 지수 데이터 수집
    # ──────────────────────────────────────────────────────────

    def get_index_data(
        self,
        index_ticker: str = "1001",  # 1001 = KOSPI, 2001 = KOSDAQ
        start_date: str = None,
        end_date: str = None,
    ) -> pd.DataFrame:
        """
        KOSPI/KOSDAQ 지수 데이터를 가져옵니다.

        Args:
            index_ticker: "1001" (KOSPI), "2001" (KOSDAQ)
            start_date  : 시작일
            end_date    : 종료일

        Returns:
            DataFrame (날짜 인덱스, Close 컬럼 포함)
        """
        start_date = start_date or self.cfg.data.start_date
        end_date = end_date or self.cfg.data.end_date
        start_str = start_date.replace("-", "")
        end_str = end_date.replace("-", "")

        cache_path = os.path.join(
            self.cfg.data.cache_dir, f"index_{index_ticker}_{start_str}_{end_str}.pkl"
        )

        if os.path.exists(cache_path):
            with open(cache_path, "rb") as f:
                return pickle.load(f)

        logger.info(f"지수 데이터 다운로드: {index_ticker}")

        try:
            df = krx_stock.get_index_ohlcv_by_date(
                fromdate=start_str,
                todate=end_str,
                ticker=index_ticker,
            )
            df.index = pd.to_datetime(df.index)
            df.index.name = "Date"

            # 컬럼명 통일
            df.columns = ["Open", "High", "Low", "Close", "Volume"]

            with open(cache_path, "wb") as f:
                pickle.dump(df, f)

            return df

        except Exception as e:
            logger.error(f"지수 데이터 수집 실패: {e}")
            return pd.DataFrame()

    # ──────────────────────────────────────────────────────────
    # 4. 시가총액 및 기본 정보 수집
    # ──────────────────────────────────────────────────────────

    def get_market_cap(self, ticker: str, date: str) -> float:
        """
        특정 날짜의 시가총액을 가져옵니다. (단위: 억 원)

        Args:
            ticker: 종목 코드
            date  : 조회 날짜 (예: "20231231")

        Returns:
            시가총액 (억 원), 실패 시 0
        """
        try:
            df = krx_stock.get_market_cap_by_date(date, date, ticker)
            if df is not None and len(df) > 0:
                # 단위: 원 → 억 원으로 변환
                return float(df["시가총액"].iloc[0]) / 1e8
        except Exception:
            pass
        return 0.0

    def get_stock_name(self, ticker: str) -> str:
        """종목 코드로 종목명 조회"""
        try:
            return krx_stock.get_market_ticker_name(ticker)
        except Exception:
            return ticker

    # ──────────────────────────────────────────────────────────
    # 5. 전체 유니버스 데이터 일괄 수집 (핵심 함수)
    # ──────────────────────────────────────────────────────────

    def get_universe_data(
        self,
        start_date: str = None,
        end_date: str = None,
        market: str = None,
    ) -> Dict[str, pd.DataFrame]:
        """
        유니버스 전체 종목의 OHLCV 데이터를 수집합니다.

        시간이 오래 걸릴 수 있습니다 (코스피 전체라면 수십 분).
        진행 상황은 tqdm 진행바로 확인할 수 있습니다.

        Returns:
            딕셔너리: {종목코드: DataFrame}
        """
        start_date = start_date or self.cfg.data.start_date
        end_date = end_date or self.cfg.data.end_date
        market = market or self.cfg.data.universe

        # 전체 캐시 확인 (이미 수집된 데이터가 있으면 재사용)
        start_str = start_date.replace("-", "")
        end_str = end_date.replace("-", "")
        all_cache_path = os.path.join(
            self.cfg.data.cache_dir, f"universe_{market}_{start_str}_{end_str}.pkl"
        )

        if os.path.exists(all_cache_path):
            logger.info(f"유니버스 전체 캐시 불러오기: {all_cache_path}")
            with open(all_cache_path, "rb") as f:
                return pickle.load(f)

        # 종목 목록 가져오기
        tickers = self.get_ticker_list(market)
        logger.info(f"데이터 수집 시작: {len(tickers)}개 종목, {start_date} ~ {end_date}")

        universe_data = {}
        failed_tickers = []

        # tqdm으로 진행률 표시
        for ticker in tqdm(tickers, desc="주식 데이터 수집"):
            df = self.get_stock_data(ticker, start_date, end_date)

            if df is not None and len(df) >= 60:
                # 데이터가 충분한 종목만 포함 (최소 60일치)
                universe_data[ticker] = df
            else:
                failed_tickers.append(ticker)

            # API 과부하 방지를 위한 짧은 대기
            time.sleep(0.1)

        logger.info(f"수집 완료: {len(universe_data)}개 성공, {len(failed_tickers)}개 실패")

        # 전체 캐시 저장
        with open(all_cache_path, "wb") as f:
            pickle.dump(universe_data, f)

        return universe_data

    # ──────────────────────────────────────────────────────────
    # 6. 데이터 품질 검증
    # ──────────────────────────────────────────────────────────

    def validate_data(self, df: pd.DataFrame, ticker: str = "") -> Tuple[bool, str]:
        """
        데이터 품질을 검사합니다.

        Returns:
            (통과여부, 실패 이유)
        """
        if df is None or len(df) == 0:
            return False, "데이터 없음"

        # 결측치 비율 확인
        null_ratio = df.isnull().sum().max() / len(df)
        if null_ratio > 0.05:
            return False, f"결측치 비율 {null_ratio:.1%} 초과"

        # 가격 급등락 이상치 확인 (하루에 30% 이상 변동 → 권리락, 액면분할 가능성)
        daily_returns = df["Close"].pct_change().abs()
        extreme_moves = (daily_returns > 0.30).sum()
        if extreme_moves > 5:
            return False, f"비정상적 가격 변동 {extreme_moves}회 감지"

        return True, "정상"

    # ──────────────────────────────────────────────────────────
    # 7. 편의 함수: 특정 날짜에 유동성 필터 적용
    # ──────────────────────────────────────────────────────────

    def filter_by_liquidity(
        self,
        universe_data: Dict[str, pd.DataFrame],
        min_avg_volume_value: float = None,
    ) -> Dict[str, pd.DataFrame]:
        """
        일평균 거래대금 기준으로 유동성이 낮은 종목을 제거합니다.

        Args:
            universe_data      : 전체 종목 데이터 딕셔너리
            min_avg_volume_value: 최소 일평균 거래대금 (억 원)

        Returns:
            필터링된 종목 딕셔너리
        """
        min_val = min_avg_volume_value or self.cfg.data.min_avg_volume_value
        # 억 원 → 원 단위로 변환
        min_val_won = min_val * 1e8

        filtered = {}
        for ticker, df in universe_data.items():
            # 거래대금 = 종가 × 거래량
            avg_volume_value = (df["Close"] * df["Volume"]).mean()
            if avg_volume_value >= min_val_won:
                filtered[ticker] = df

        logger.info(
            f"유동성 필터: {len(universe_data)}개 → {len(filtered)}개 "
            f"(최소 {min_val}억 원 이상)"
        )
        return filtered


# ──────────────────────────────────────────────────────────────
# 실행 테스트 (이 파일을 직접 실행했을 때)
# ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    collector = DataCollector()

    print("\n[테스트 1] 삼성전자 데이터 수집")
    df_samsung = collector.get_stock_data(
        ticker="005930",
        start_date="2023-01-01",
        end_date="2023-12-31",
    )
    if df_samsung is not None:
        print(df_samsung.tail())
        print(f"  수집 행 수: {len(df_samsung)}")

    print("\n[테스트 2] KOSPI 지수 데이터 수집")
    df_kospi = collector.get_index_data(
        index_ticker="1001",
        start_date="2023-01-01",
        end_date="2023-12-31",
    )
    if not df_kospi.empty:
        print(df_kospi.tail())

    print("\n[테스트 3] 종목명 조회")
    name = collector.get_stock_name("005930")
    print(f"  005930 = {name}")
