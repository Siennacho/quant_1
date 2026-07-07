"""
data_collector.py - Step 1: Korean equity data collection / 1단계: 데이터 수집

Features / 주요 기능:
  - Fetch KOSPI/KOSDAQ OHLCV via pykrx / pykrx를 활용해 KOSPI/KOSDAQ OHLCV 데이터 수집
  - KOSPI index data / KOSPI 지수 데이터 수집
  - Disk cache to avoid redundant downloads / 캐시로 반복 다운로드 방지
  - Outlier cleaning / 이상치 데이터 정제

[Library choice / 라이브러리 선택 이유]
  pykrx    : KRX official data, free, easy install → primary / 한국거래소 공식 데이터, 무료, 설치 쉬움 → 주력 사용
  FinanceDataReader : auxiliary universe listing / 다양한 종목 목록 조회에 보조 사용
  yfinance : global reference (Korean data may be inaccurate) / 글로벌 데이터 참고용 (한국 데이터는 부정확할 수 있음)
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

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# pykrx: pip install pykrx / pykrx 설치
try:
    from pykrx import stock as krx_stock
    PYKRX_AVAILABLE = True
except ImportError:
    PYKRX_AVAILABLE = False
    logging.warning("pykrx가 설치되지 않았습니다. pip install pykrx 실행 필요")

# FinanceDataReader: pip install finance-datareader / FinanceDataReader 설치
try:
    import FinanceDataReader as fdr
    FDR_AVAILABLE = True
except ImportError:
    FDR_AVAILABLE = False
    logging.warning("FinanceDataReader가 설치되지 않았습니다.")

from config import config

# Logger setup / 로거 설정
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
    Korean equity data collection class. / 한국 주식 데이터 수집 클래스

    Usage / 사용 예시:
        collector = DataCollector()
        df_prices = collector.get_stock_data("005930", "2023-01-01", "2023-12-31")
        universe = collector.get_universe_data("2023-01-01", "2023-12-31")
    """

    def __init__(self, cfg=None):
        self.cfg = cfg or config
        # Create cache directory / 캐시 폴더 생성
        os.makedirs(self.cfg.data.cache_dir, exist_ok=True)
        os.makedirs("logs", exist_ok=True)

    # ──────────────────────────────────────────────────────────
    # 1. Fetch universe (ticker list) / 유니버스(종목 목록) 가져오기
    # ──────────────────────────────────────────────────────────

    def get_ticker_list(self, market: str = "KOSPI") -> List[str]:
        """
        Fetch ticker codes from the exchange. / 거래소에서 종목 코드 목록을 가져옵니다.

        Args / 인자:
            market: One of "KOSPI", "KOSDAQ", "KOSPI200" / "KOSPI", "KOSDAQ", "KOSPI200" 중 하나

        Returns / 반환값:
            List of ticker codes (e.g. ["005930", "000660", ...]) / 종목 코드 리스트
        """
        cache_key = f"tickers_{market}_{datetime.now().strftime('%Y%m%d')}"
        cache_path = os.path.join(self.cfg.data.cache_dir, f"{cache_key}.pkl")

        # Reuse today's cached data if available / 캐시에 오늘 데이터가 있으면 재사용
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
                tickers = self._get_kospi200_tickers()
            elif market == "KOSPI":
                tickers = self._get_kospi_tickers()
            elif market == "KOSDAQ":
                tickers = self._get_kosdaq_tickers()
            elif market == "ALL":
                tickers = self._get_kospi_tickers() + self._get_kosdaq_tickers()

            logger.info(f"종목 수: {len(tickers)}개")

            if tickers:
                with open(cache_path, "wb") as f:
                    pickle.dump(tickers, f)

        except Exception as e:
            logger.error(f"종목 목록 수집 실패: {e}")

        return tickers

    def _get_kospi200_tickers(self) -> List[str]:
        """
        KOSPI200 constituents (pykrx first, FDR top-200 by market cap fallback). / KOSPI200 구성 종목 (pykrx 우선, 실패 시 FDR 시가총액 상위 200).
        """
        if PYKRX_AVAILABLE:
            try:
                tickers = krx_stock.get_index_portfolio_deposit_file("1028")
                if tickers:
                    logger.info("KOSPI200: pykrx 구성종목 사용")
                    return list(tickers)
            except Exception as e:
                logger.warning(f"pykrx KOSPI200 실패 ({e}) — FDR fallback")

        if FDR_AVAILABLE:
            tickers = self._fdr_top_kospi_by_marcap(200)
            if tickers:
                logger.warning(
                    "KOSPI200: FDR 시가총액 상위 200 fallback "
                    "(공식 KOSPI200과 다를 수 있음. KRX_ID/KRX_PW 설정 권장)"
                )
                return tickers

        return []

    def _get_kospi_tickers(self) -> List[str]:
        """All KOSPI tickers / KOSPI 전 종목."""
        if PYKRX_AVAILABLE:
            try:
                tickers = krx_stock.get_market_ticker_list(market="KOSPI")
                if tickers:
                    return list(tickers)
            except Exception as e:
                logger.warning(f"pykrx KOSPI 목록 실패: {e}")

        if FDR_AVAILABLE:
            df = fdr.StockListing("KRX")
            return df.loc[df["Market"] == "KOSPI", "Code"].astype(str).tolist()
        return []

    def _get_kosdaq_tickers(self) -> List[str]:
        """All KOSDAQ tickers / KOSDAQ 전 종목."""
        if PYKRX_AVAILABLE:
            try:
                tickers = krx_stock.get_market_ticker_list(market="KOSDAQ")
                if tickers:
                    return list(tickers)
            except Exception as e:
                logger.warning(f"pykrx KOSDAQ 목록 실패: {e}")

        if FDR_AVAILABLE:
            df = fdr.StockListing("KRX")
            return df.loc[df["Market"] == "KOSDAQ", "Code"].astype(str).tolist()
        return []

    @staticmethod
    def _fdr_top_kospi_by_marcap(n: int = 200) -> List[str]:
        """Top n KOSPI stocks by market cap from FDR KRX listing / FDR KRX listing에서 KOSPI 시가총액 상위 n종목."""
        df = fdr.StockListing("KRX")
        kospi = df[df["Market"] == "KOSPI"].copy()
        if "Marcap" not in kospi.columns:
            return kospi["Code"].astype(str).head(n).tolist()
        top = kospi.nlargest(n, "Marcap")
        return top["Code"].astype(str).str.zfill(6).tolist()

    # ──────────────────────────────────────────────────────────
    # 2. Fetch individual stock OHLCV / 개별 종목 OHLCV 데이터 수집
    # ──────────────────────────────────────────────────────────

    def get_stock_data(
        self,
        ticker: str,
        start_date: str,
        end_date: str,
        use_cache: bool = True,
    ) -> Optional[pd.DataFrame]:
        """
        Fetch daily OHLCV data for a single stock. / 개별 종목의 일봉 OHLCV 데이터를 가져옵니다.

        Args / 인자:
            ticker    : Ticker code (e.g. "005930" = Samsung Electronics) / 종목 코드
            start_date: Start date (e.g. "2023-01-01") / 시작일
            end_date  : End date (e.g. "2023-12-31") / 종료일
            use_cache : Use cache file when True / True면 캐시 파일 사용

        Returns / 반환값:
            DataFrame (date index, columns: Open, High, Low, Close, Volume); None on failure / DataFrame (날짜 인덱스, 컬럼: Open, High, Low, Close, Volume), 실패 시 None
        """
        # Normalize date format to YYYYMMDD / 날짜 형식 통일 (YYYYMMDD)
        start_str = start_date.replace("-", "")
        end_str = end_date.replace("-", "")
        cache_path = os.path.join(
            self.cfg.data.cache_dir, f"{ticker}_{start_str}_{end_str}.pkl"
        )

        if use_cache and os.path.exists(cache_path):
            with open(cache_path, "rb") as f:
                return pickle.load(f)

        if not PYKRX_AVAILABLE and not FDR_AVAILABLE:
            return None

        try:
            df = None
            if PYKRX_AVAILABLE:
                try:
                    df = krx_stock.get_market_ohlcv_by_date(
                        fromdate=start_str,
                        todate=end_str,
                        ticker=ticker,
                    )
                except Exception as e:
                    logger.debug(f"{ticker} pykrx OHLCV 실패: {e}")

            if (df is None or len(df) < 20) and FDR_AVAILABLE:
                df = self._fdr_stock_ohlcv(ticker, start_date, end_date)

            if df is None or len(df) < 20:
                return None

            # Normalize pykrx column names to English (FDR already English) / pykrx 컬럼명 영문 통일
            if "시가" in df.columns:
                df.columns = ["Open", "High", "Low", "Close", "Volume", "TurnoverValue"]
            elif "TurnoverValue" not in df.columns:
                df["TurnoverValue"] = df["Close"] * df["Volume"]

            df.index = pd.to_datetime(df.index)
            df.index.name = "Date"

            # Remove outliers: zero price or zero volume / 이상치 제거: 가격·거래량 0인 날 제거
            df = df[(df["Close"] > 0) & (df["Volume"] > 0)]

            # Save to cache / 캐시 저장
            if use_cache:
                with open(cache_path, "wb") as f:
                    pickle.dump(df, f)

            return df

        except Exception as e:
            logger.debug(f"{ticker} 데이터 수집 실패: {e}")
            return None

    @staticmethod
    def _fdr_stock_ohlcv(
        ticker: str, start_date: str, end_date: str
    ) -> Optional[pd.DataFrame]:
        """Fetch OHLCV via FinanceDataReader / FinanceDataReader로 OHLCV 수집."""
        raw = fdr.DataReader(ticker, start_date, end_date)
        if raw is None or raw.empty:
            return None
        df = raw[["Open", "High", "Low", "Close", "Volume"]].copy()
        df["TurnoverValue"] = df["Close"] * df["Volume"]
        return df

    # ──────────────────────────────────────────────────────────
    # 3. Fetch KOSPI index data / KOSPI 지수 데이터 수집
    # ──────────────────────────────────────────────────────────

    def get_index_data(
        self,
        index_ticker: str = "1001",  # 1001 = KOSPI, 2001 = KOSDAQ / 1001=KOSPI, 2001=KOSDAQ
        start_date: str = None,
        end_date: str = None,
    ) -> pd.DataFrame:
        """
        Fetch KOSPI/KOSDAQ index data. / KOSPI/KOSDAQ 지수 데이터를 가져옵니다.

        Args / 인자:
            index_ticker: "1001" (KOSPI), "2001" (KOSDAQ) / 지수 코드
            start_date  : Start date / 시작일
            end_date    : End date / 종료일

        Returns / 반환값:
            DataFrame (date index, includes Close column) / DataFrame (날짜 인덱스, Close 포함)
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
            df = None
            if PYKRX_AVAILABLE:
                try:
                    df = krx_stock.get_index_ohlcv_by_date(
                        fromdate=start_str,
                        todate=end_str,
                        ticker=index_ticker,
                    )
                except Exception as e:
                    logger.warning(f"pykrx 지수 실패 ({index_ticker}): {e}")

            if (df is None or df.empty) and FDR_AVAILABLE and index_ticker == "1001":
                df = fdr.DataReader("KS11", start_date, end_date)
                if df is not None and not df.empty:
                    df = df[["Open", "High", "Low", "Close", "Volume"]].copy()

            if df is None or df.empty:
                return pd.DataFrame()

            df.index = pd.to_datetime(df.index)
            df.index.name = "Date"

            if "시가" in df.columns:
                df.columns = ["Open", "High", "Low", "Close", "Volume"]

            with open(cache_path, "wb") as f:
                pickle.dump(df, f)

            return df

        except Exception as e:
            logger.error(f"지수 데이터 수집 실패: {e}")
            return pd.DataFrame()

    # ──────────────────────────────────────────────────────────
    # 4. Market cap and basic info / 시가총액 및 기본 정보 수집
    # ──────────────────────────────────────────────────────────

    def get_market_cap(self, ticker: str, date: str) -> float:
        """
        Fetch market cap on a specific date (unit: 100M KRW). / 특정 날짜의 시가총액을 가져옵니다. (단위: 억 원)

        Args / 인자:
            ticker: Ticker code / 종목 코드
            date  : Query date (e.g. "20231231") / 조회 날짜

        Returns / 반환값:
            Market cap in 100M KRW; 0 on failure / 시가총액 (억 원), 실패 시 0
        """
        try:
            df = krx_stock.get_market_cap_by_date(date, date, ticker)
            if df is not None and len(df) > 0:
                # Convert KRW → 100M KRW / 단위: 원 → 억 원으로 변환
                return float(df["시가총액"].iloc[0]) / 1e8
        except Exception:
            pass
        return 0.0

    def get_stock_name(self, ticker: str) -> str:
        """Look up stock name by ticker code / 종목 코드로 종목명 조회."""
        try:
            return krx_stock.get_market_ticker_name(ticker)
        except Exception:
            return ticker

    # ──────────────────────────────────────────────────────────
    # 5. Bulk universe data collection (core) / 전체 유니버스 데이터 일괄 수집
    # ──────────────────────────────────────────────────────────

    def get_universe_data(
        self,
        start_date: str = None,
        end_date: str = None,
        market: str = None,
    ) -> Dict[str, pd.DataFrame]:
        """
        Collect OHLCV data for the entire universe. / 유니버스 전체 종목의 OHLCV 데이터를 수집합니다.

        May take a long time (tens of minutes for full KOSPI). / 시간이 오래 걸릴 수 있습니다 (전체 KOSPI는 수십 분 소요).
        Progress is shown via tqdm. / 진행 상황은 tqdm 진행바로 확인.

        Returns / 반환값:
            Dict mapping ticker code to DataFrame / {종목코드: DataFrame}
        """
        start_date = start_date or self.cfg.data.start_date
        end_date = end_date or self.cfg.data.end_date
        market = market or self.cfg.data.universe

        # Check full-universe cache / 전체 캐시 확인
        start_str = start_date.replace("-", "")
        end_str = end_date.replace("-", "")
        all_cache_path = os.path.join(
            self.cfg.data.cache_dir, f"universe_{market}_{start_str}_{end_str}.pkl"
        )

        if os.path.exists(all_cache_path):
            logger.info(f"유니버스 전체 캐시 불러오기: {all_cache_path}")
            with open(all_cache_path, "rb") as f:
                return pickle.load(f)

        # Fetch ticker list / 종목 목록 가져오기
        tickers = self.get_ticker_list(market)
        logger.info(f"데이터 수집 시작: {len(tickers)}개 종목, {start_date} ~ {end_date}")

        universe_data = {}
        failed_tickers = []

        # Show progress with tqdm / tqdm으로 진행률 표시
        for ticker in tqdm(tickers, desc="주식 데이터 수집"):
            df = self.get_stock_data(ticker, start_date, end_date)

            if df is not None and len(df) >= 60:
                # Include only stocks with sufficient history (min 60 days) / 최소 60일치 데이터
                universe_data[ticker] = df
            else:
                failed_tickers.append(ticker)

            # Prevent API overload (shorter delay for FDR) / API 과부하 방지
            time.sleep(0.02 if FDR_AVAILABLE else 0.1)

        logger.info(f"수집 완료: {len(universe_data)}개 성공, {len(failed_tickers)}개 실패")

        if universe_data:
            with open(all_cache_path, "wb") as f:
                pickle.dump(universe_data, f)

        return universe_data

    # ──────────────────────────────────────────────────────────
    # 6. Data quality validation / 데이터 품질 검증
    # ──────────────────────────────────────────────────────────

    def validate_data(self, df: pd.DataFrame, ticker: str = "") -> Tuple[bool, str]:
        """
        Validate data quality. / 데이터 품질을 검사합니다.

        Returns / 반환값:
            (passed, failure reason) / (통과여부, 실패 이유)
        """
        if df is None or len(df) == 0:
            return False, "데이터 없음"

        # Check missing-value ratio / 결측치 비율 확인
        null_ratio = df.isnull().sum().max() / len(df)
        if null_ratio > 0.05:
            return False, f"결측치 비율 {null_ratio:.1%} 초과"

        # Check extreme price moves (>30% daily → possible split/ex-rights) / 가격 급등락 이상치 확인
        daily_returns = df["Close"].pct_change().abs()
        extreme_moves = (daily_returns > 0.30).sum()
        if extreme_moves > 5:
            return False, f"비정상적 가격 변동 {extreme_moves}회 감지"

        return True, "정상"

    # ──────────────────────────────────────────────────────────
    # 7. Liquidity filter convenience / 유동성 필터 편의 함수
    # ──────────────────────────────────────────────────────────

    def filter_by_liquidity(
        self,
        universe_data: Dict[str, pd.DataFrame],
        min_avg_volume_value: float = None,
    ) -> Dict[str, pd.DataFrame]:
        """
        Remove low-liquidity stocks by average daily turnover. / 일평균 거래대금 기준으로 유동성이 낮은 종목을 제거합니다.

        Args / 인자:
            universe_data       : Full universe dict / 전체 종목 데이터 딕셔너리
            min_avg_volume_value: Min avg daily turnover (100M KRW) / 최소 일평균 거래대금 (억 원)

        Returns / 반환값:
            Filtered universe dict / 필터링된 종목 딕셔너리
        """
        min_val = min_avg_volume_value or self.cfg.data.min_avg_volume_value
        # Convert 100M KRW → KRW / 억 원 → 원 단위로 변환
        min_val_won = min_val * 1e8

        filtered = {}
        for ticker, df in universe_data.items():
            # Turnover = close × volume / 거래대금 = 종가 × 거래량
            avg_volume_value = (df["Close"] * df["Volume"]).mean()
            if avg_volume_value >= min_val_won:
                filtered[ticker] = df

        logger.info(
            f"유동성 필터: {len(universe_data)}개 → {len(filtered)}개 "
            f"(최소 {min_val}억 원 이상)"
        )
        return filtered


    def get_sector_map(
        self,
        tickers: List[str],
        date: str = None,
    ) -> Dict[str, str]:
        """
        Build sector map from pykrx industry classification. / pykrx 업종 분류 기반 섹터 맵 생성.

        Args / 인자:
            tickers: List of ticker codes / 종목 코드 리스트
            date   : Reference date (YYYYMMDD) / 기준일

        Returns / 반환값:
            {ticker: sector name} / {종목코드: 섹터명}
        """
        date = (date or datetime.now().strftime("%Y%m%d")).replace("-", "")
        cache_path = os.path.join(
            self.cfg.data.cache_dir, f"sectors_{date}.pkl"
        )

        if os.path.exists(cache_path):
            with open(cache_path, "rb") as f:
                cached = pickle.load(f)
            return {t: cached.get(t, "UNKNOWN") for t in tickers}

        sector_map: Dict[str, str] = {}

        # FDR KRX-DESC first (no pykrx KRX login required) / FDR KRX-DESC 우선
        if FDR_AVAILABLE:
            try:
                desc = fdr.StockListing("KRX-DESC")
                if desc is not None and not desc.empty:
                    for _, row in desc.iterrows():
                        code = str(row.get("Code", "")).zfill(6)
                        sector = row.get("Sector") or row.get("Industry") or "UNKNOWN"
                        if code:
                            sector_map[code] = str(sector)
            except Exception as e:
                logger.debug(f"FDR 섹터 조회 실패: {e}")

        # pykrx fallback (when KRX_ID/KRX_PW configured) / pykrx 보조
        if PYKRX_AVAILABLE and len(sector_map) < len(tickers) // 2:
            for market in ("KOSPI", "KOSDAQ"):
                try:
                    df = krx_stock.get_market_sector_classifications(date, market=market)
                    if df is not None and not df.empty:
                        for idx, row in df.iterrows():
                            code = str(idx).zfill(6)
                            sector = row.iloc[0] if len(row) > 0 else "UNKNOWN"
                            sector_map[code] = str(sector)
                except Exception as e:
                    logger.debug(f"pykrx 섹터 조회 실패 ({market}): {e}")

        for ticker in tickers:
            if ticker not in sector_map:
                sector_map[ticker] = "UNKNOWN"

        with open(cache_path, "wb") as f:
            pickle.dump(sector_map, f)

        return {t: sector_map.get(t, "UNKNOWN") for t in tickers}

    def _get_single_sector(self, ticker: str, date: str) -> str:
        """Single-ticker sector lookup (fallback) / 단일 종목 섹터 조회 (fallback)."""
        try:
            if hasattr(krx_stock, "get_market_ticker_sector"):
                return str(krx_stock.get_market_ticker_sector(ticker, date))
        except Exception:
            pass
        return "UNKNOWN"

    def get_name_map(self, tickers: List[str]) -> Dict[str, str]:
        """Ticker code → stock name map / 종목 코드 → 종목명 맵."""
        return {t: self.get_stock_name(t) for t in tickers}

    @staticmethod
    def align_universe_dates(
        universe_data: Dict[str, pd.DataFrame],
    ) -> Tuple[Dict[str, pd.DataFrame], List[pd.Timestamp]]:
        """
        Align all stocks to common trading-day intersection. / 모든 종목의 공통 거래일 교집합으로 데이터 정렬.

        Ensures v1/v2 use the same date index. / v1/v2가 동일한 날짜 인덱스를 사용하도록 보장.
        """
        if not universe_data:
            return {}, []

        common: Optional[set] = None
        for df in universe_data.values():
            idx = set(df.index)
            common = idx if common is None else common & idx

        common_dates = sorted(common) if common else []
        aligned = {
            t: df.loc[common_dates].copy()
            for t, df in universe_data.items()
            if common_dates
        }
        logger.info(f"공통 거래일 정렬: {len(aligned)}종목, {len(common_dates)}일")
        return aligned, common_dates


# ──────────────────────────────────────────────────────────────
# Run test when executed directly / 실행 테스트 (직접 실행 시)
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
