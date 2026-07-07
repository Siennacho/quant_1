"""
feature_engineering.py - Step 2: Technical indicators / 2단계: 기술적 지표 생성

Features / 주요 기능:
  - Moving averages (MA5/20/60/120) / 이동평균선 (MA5/20/60/120)
  - Volatility, momentum, RSI, MACD, Bollinger Bands / 변동성, 모멘텀, RSI, MACD, 볼린저 밴드
  - Volume change, MDD, ATR / 거래량 변화율, MDD, ATR

[Why these indicators? / 왜 이 지표들을 사용하나?]
  - MA alignment: short > mid > long → uptrend signal / MA 정배열: 단기 > 중기 > 장기 → 상승 추세의 핵심 신호
  - Low volatility → stability; momentum → trend following / 변동성: 낮을수록 안정적 / 모멘텀: 추세 추종
  - RSI: overbought/oversold; volume confirms price moves / RSI: 과매수/과매도 / 거래량: 가격 상승 신뢰도
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional
import logging

from config import config

logger = logging.getLogger(__name__)


class FeatureEngineer:
    """
    Class that adds technical indicators to individual stock DataFrames. / 개별 종목 DataFrame에 기술적 지표를 추가하는 클래스.

    Usage / 사용 예시:
        fe = FeatureEngineer()
        df_with_features = fe.add_all_features(df)
    """

    def __init__(self, cfg=None):
        self.cfg = cfg or config

    # ──────────────────────────────────────────────────────────
    # 1. Moving Averages / 이동평균선
    # ──────────────────────────────────────────────────────────

    def add_moving_averages(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add moving averages. / 이동평균선을 추가합니다.

        [What is a moving average? / 이동평균선이란?]
          The average of closing prices over the past N days. / 과거 N일 종가의 평균값입니다.
          - MA5  : 1-week trend / 1주일 추세
          - MA20 : 1-month trend (most important) / 1개월 추세 (가장 중요)
          - MA60 : 3-month trend / 3개월 추세
          - MA120: 6-month trend (long-term trend assessment) / 6개월 추세 (장기 추세 판단)

        [What is golden alignment? / 정배열이란?]
          When MA5 > MA20 > MA60 > MA120 in order / MA5 > MA20 > MA60 > MA120 순서를 유지할 때
          → indicates an uptrend across all timeframes / → 모든 시간대에서 상승 추세임을 의미
        """
        df = df.copy()
        for period in self.cfg.feature.ma_periods:
            df[f"MA{period}"] = df["Close"].rolling(window=period).mean()

        # Golden alignment flag (bool) / 정배열 여부 (bool)
        if all(f"MA{p}" in df.columns for p in [5, 20, 60]):
            df["is_golden_aligned"] = (
                (df["MA5"] > df["MA20"]) & (df["MA20"] > df["MA60"])
            )

        # Whether current price is above MA20 / 현재가가 MA20 위에 있는지 여부
        if "MA20" in df.columns:
            df["above_ma20"] = df["Close"] > df["MA20"]

        # MA20 slope (positive slope = uptrend) / MA20 기울기 (기울기가 양수 = 상승 추세)
        if "MA20" in df.columns:
            df["ma20_slope"] = df["MA20"].pct_change(5)  # 5-day slope / 5일 기울기

        return df

    # ──────────────────────────────────────────────────────────
    # 2. Volatility / 변동성
    # ──────────────────────────────────────────────────────────

    def add_volatility(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add volatility indicators. / 변동성 지표를 추가합니다.

        [What is volatility? / 변동성이란?]
          Standard deviation of daily returns. / 일 수익률의 표준편차입니다.
          - High volatility = large price swings = higher risk / 변동성이 높다 = 가격이 크게 오르내린다 = 위험하다
          - Low volatility = stable prices / 변동성이 낮다 = 가격이 안정적이다

        [Annualized volatility / 연 환산 변동성]
          Daily volatility × √252 (trading days per year) / 일 변동성 × √252 (1년 영업일 수)
          Example: 1.5% daily → ~23.8% annualized / 예: 일 변동성 1.5% → 연 변동성 약 23.8%
        """
        df = df.copy()
        window = self.cfg.feature.volatility_window

        # Daily returns / 일 수익률
        df["daily_return"] = df["Close"].pct_change()

        # N-day volatility (daily basis) / N일 변동성 (일 기준)
        df[f"volatility_{window}d"] = df["daily_return"].rolling(window=window).std()

        # Annualized volatility / 연 환산 변동성
        df["volatility_annual"] = df[f"volatility_{window}d"] * np.sqrt(252)

        # ATR (Average True Range): volatility measured by high-low range / ATR (Average True Range): 고가-저가 범위로 측정하는 변동성
        # True Range = max(high-low, |high-prev_close|, |low-prev_close|) / True Range = max(고가-저가, |고가-전일종가|, |저가-전일종가|)
        high_low = df["High"] - df["Low"]
        high_prev_close = (df["High"] - df["Close"].shift(1)).abs()
        low_prev_close = (df["Low"] - df["Close"].shift(1)).abs()
        df["true_range"] = pd.concat([high_low, high_prev_close, low_prev_close], axis=1).max(axis=1)
        df["atr_14"] = df["true_range"].rolling(window=14).mean()

        # Normalize ATR as a ratio of current price / ATR을 현재가 대비 비율로 정규화
        df["atr_ratio"] = df["atr_14"] / df["Close"]

        return df

    # ──────────────────────────────────────────────────────────
    # 3. Momentum / 모멘텀
    # ──────────────────────────────────────────────────────────

    def add_momentum(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add momentum indicators. / 모멘텀 지표를 추가합니다.

        [What is momentum? / 모멘텀이란?]
          Return over the most recent N days. / 최근 N일 동안의 수익률입니다.
          - High momentum = stock has risen recently / 모멘텀이 높다 = 최근에 많이 올랐다
          - Exploits the tendency that past winners continue to rise / "과거에 오른 주식이 앞으로도 오른다"는 경향을 활용

        [Caution / 주의]
          Short-term momentum (1 week) alone tends to be noisy / 너무 단기 모멘텀(1주일)만 보면 단타성이 강해짐
          3-month (60-day) momentum is the most widely studied period / 3개월(60일) 모멘텀이 가장 많이 연구된 기간
        """
        df = df.copy()
        window = self.cfg.feature.momentum_window

        # N-day momentum return / N일 모멘텀 수익률
        df[f"momentum_{window}d"] = df["Close"].pct_change(window)

        # Momentum across multiple periods / 다양한 기간 모멘텀
        for n in [5, 20, 60, 120]:
            df[f"return_{n}d"] = df["Close"].pct_change(n)

        # 3-month momentum vs 1 month ago (months 2–3, excluding recent month) → removes short-term reversal effect / 1개월 전 대비 3개월 모멘텀 (최근 1개월 제외한 2~3개월 모멘텀) → 단기 반전 효과 제거
        if len(df) >= 60:
            df["momentum_2_3m"] = df["Close"].shift(20).pct_change(40)

        return df

    # ──────────────────────────────────────────────────────────
    # 4. RSI (Relative Strength Index) / RSI (상대강도지수)
    # ──────────────────────────────────────────────────────────

    def add_rsi(self, df: pd.DataFrame, period: int = None) -> pd.DataFrame:
        """
        Calculate and add RSI. / RSI를 계산하여 추가합니다.

        [What is RSI? / RSI란?]
          Ratio of recent gains vs losses expressed on a 0–100 scale / 최근 N일의 상승/하락 비율을 0~100으로 표현한 지표
          - RSI > 70: overbought → possible pullback (caution on buying) / RSI > 70: 과매수 → 조정 가능성 (매수 주의)
          - RSI < 30: oversold → possible bounce (potential buying opportunity) / RSI < 30: 과매도 → 반등 가능성 (매수 기회 일 수도)
          - RSI 40–60: neutral zone / RSI 40~60: 중립 구간
        """
        df = df.copy()
        period = period or self.cfg.feature.rsi_period

        delta = df["Close"].diff()
        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)

        # Average via exponential moving average (Wilder's method) / 지수이동평균으로 평균 계산 (Wilder의 방법)
        avg_gain = gain.ewm(alpha=1/period, min_periods=period).mean()
        avg_loss = loss.ewm(alpha=1/period, min_periods=period).mean()

        rs = avg_gain / (avg_loss + 1e-10)  # Prevent division by zero / 0으로 나누기 방지
        df["rsi"] = 100 - (100 / (1 + rs))

        # RSI status classification / RSI 상태 분류
        df["rsi_status"] = "neutral"
        df.loc[df["rsi"] > 70, "rsi_status"] = "overbought"   # Overbought / 과매수
        df.loc[df["rsi"] < 30, "rsi_status"] = "oversold"     # Oversold / 과매도

        return df

    # ──────────────────────────────────────────────────────────
    # 5. MACD (Moving Average Convergence Divergence) / MACD (이동평균 수렴·발산)
    # ──────────────────────────────────────────────────────────

    def add_macd(
        self,
        df: pd.DataFrame,
        fast: int = 12,
        slow: int = 26,
        signal: int = 9,
    ) -> pd.DataFrame:
        """
        Calculate and add MACD. / MACD를 계산하여 추가합니다.

        [What is MACD? / MACD란?]
          Short-term (12-day) EMA minus long-term (26-day) EMA / 단기(12일) EMA - 장기(26일) EMA의 차이
          - MACD > 0: uptrend / MACD > 0: 상승 추세
          - MACD crosses above signal line (9-day EMA) → buy signal / MACD가 시그널 선(9일 EMA)을 상향 돌파 → 매수 신호
          - MACD crosses below signal line → sell signal / MACD가 시그널 선을 하향 돌파 → 매도 신호

        [Histogram / 히스토그램]
          MACD - signal = strength of momentum / MACD - 시그널 = 모멘텀의 강도
          Positive & increasing = accelerating uptrend / 양수 & 증가 중 = 상승 가속
        """
        df = df.copy()

        ema_fast = df["Close"].ewm(span=fast, adjust=False).mean()
        ema_slow = df["Close"].ewm(span=slow, adjust=False).mean()

        df["macd"] = ema_fast - ema_slow
        df["macd_signal"] = df["macd"].ewm(span=signal, adjust=False).mean()
        df["macd_histogram"] = df["macd"] - df["macd_signal"]

        # MACD golden cross flag / MACD 골든 크로스 여부
        df["macd_golden_cross"] = (
            (df["macd"] > df["macd_signal"]) &
            (df["macd"].shift(1) <= df["macd_signal"].shift(1))
        )

        return df

    # ──────────────────────────────────────────────────────────
    # 6. Bollinger Bands / 볼린저 밴드
    # ──────────────────────────────────────────────────────────

    def add_bollinger_bands(
        self,
        df: pd.DataFrame,
        period: int = 20,
        std_dev: float = 2.0,
    ) -> pd.DataFrame:
        """
        Add Bollinger Bands. / 볼린저 밴드를 추가합니다.

        [What are Bollinger Bands? / 볼린저 밴드란?]
          Upper/lower bands at moving average ± (std dev × 2) / 이동평균 ± (표준편차 × 2)로 만든 상/하단 밴드
          - Break above upper band: strong uptrend (or overbought) / 상단 밴드 돌파: 강한 상승 신호 (또는 과매수)
          - Touch lower band: support level (or oversold) / 하단 밴드 터치: 지지선 (또는 과매도)
          - Narrowing band width → volatility squeeze → big move ahead / 밴드폭 좁아짐 → 변동성 수축 → 큰 움직임 예고
        """
        df = df.copy()

        df["bb_middle"] = df["Close"].rolling(window=period).mean()
        rolling_std = df["Close"].rolling(window=period).std()
        df["bb_upper"] = df["bb_middle"] + std_dev * rolling_std
        df["bb_lower"] = df["bb_middle"] - std_dev * rolling_std

        # Band width (volatility indicator) / 밴드폭 (변동성 지표)
        df["bb_width"] = (df["bb_upper"] - df["bb_lower"]) / df["bb_middle"]

        # %B: where price sits within the band (0–1) / %B: 현재 가격이 밴드 내 어디에 위치하는지 (0~1)
        df["bb_pct_b"] = (df["Close"] - df["bb_lower"]) / (
            df["bb_upper"] - df["bb_lower"] + 1e-10
        )

        return df

    # ──────────────────────────────────────────────────────────
    # 7. Volume Indicators / 거래량 지표
    # ──────────────────────────────────────────────────────────

    def add_volume_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add volume-related indicators. / 거래량 관련 지표를 추가합니다.

        [Why volume matters / 거래량 지표의 중요성]
          Price rises accompanied by volume increase are more reliable / 가격 상승이 거래량 증가와 함께 일어날 때 신뢰도 높음
          - Rise without volume → may reverse soon / 거래량 없이 오르면 → 곧 빠질 수 있음
          - Volume surge + price rise → strong buying pressure / 거래량 급증 + 가격 상승 → 강한 매수세 진입

        [OBV (On Balance Volume) / OBV (균형 거래량)]
          Cumulative volume on up days (+) and down days (-) / 가격이 오른 날 거래량 +, 내린 날 거래량 -를 누적
          Rising OBV trend = strong buying pressure / OBV가 상승 추세 = 매수세 강함
        """
        df = df.copy()
        vol_ma_period = self.cfg.feature.volume_ma_period

        # Volume moving average / 거래량 이동평균
        df[f"volume_ma{vol_ma_period}"] = df["Volume"].rolling(window=vol_ma_period).mean()

        # Volume ratio (current volume / N-day average volume) / 거래량 비율 (현재 거래량 / N일 평균 거래량)
        df["volume_ratio"] = df["Volume"] / (df[f"volume_ma{vol_ma_period}"] + 1)

        # Volume increase flag / 거래량 증가 여부
        df["volume_increasing"] = df["Volume"] > df[f"volume_ma{vol_ma_period}"] * 1.2

        # OBV (On Balance Volume) / OBV (잔고 거래량)
        direction = np.where(df["Close"].diff() > 0, 1, -1)
        df["obv"] = (df["Volume"] * direction).cumsum()

        # Turnover value (price × volume) / 거래대금 (가격 × 거래량)
        df["turnover_value"] = df["Close"] * df["Volume"]
        df["turnover_ma20"] = df["turnover_value"].rolling(20).mean()

        return df

    # ──────────────────────────────────────────────────────────
    # 8. Maximum Drawdown (MDD) / 최대낙폭
    # ──────────────────────────────────────────────────────────

    def add_mdd(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate and add maximum drawdown (MDD). / 최대낙폭(MDD)을 계산하여 추가합니다.

        [What is MDD? / MDD란?]
          How far price has fallen from its peak / 고점 대비 얼마나 떨어졌는지를 나타내는 지표
          Example: peak 100 → trough 70 means MDD = -30% / 예: 고점 100원 → 저점 70원 이면 MDD = -30%
          Smaller MDD = more stable stock / MDD가 작을수록 = 안정적인 종목

        [Rolling MDD / Rolling MDD]
          Drawdown from the recent N-day peak to current price / 최근 N일 동안의 고점 대비 현재 낙폭
        """
        df = df.copy()
        window = self.cfg.feature.mdd_window

        # Rolling MDD calculation / Rolling MDD 계산
        rolling_max = df["Close"].rolling(window=window, min_periods=1).max()
        df[f"mdd_{window}d"] = (df["Close"] - rolling_max) / rolling_max

        # Full-period drawdown (used in backtest evaluation) / 현재까지 전체 MDD (백테스트 평가 시 사용)
        cumulative_max = df["Close"].cummax()
        df["drawdown"] = (df["Close"] - cumulative_max) / cumulative_max

        return df

    # ──────────────────────────────────────────────────────────
    # 9. Add All Features at Once (main entry) / 전체 지표 한 번에 추가
    # ──────────────────────────────────────────────────────────

    def add_adx(self, df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
        """
        Add ADX (Average Directional Index). / ADX(평균 방향성 지수)를 추가합니다.

        Trend strength on a 0–100 scale. / 추세 강도를 0~100으로 나타냅니다.
        Above 25 indicates a trend; below 20 indicates sideways movement. / 25 이상이면 추세가 있고, 20 이하이면 횡보입니다.
        """
        df = df.copy()
        from regime_detector import RegimeDetector
        df["adx"] = RegimeDetector.calc_adx(df, period=period)
        return df

    def add_all_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add all technical indicators at once. / 모든 기술적 지표를 한 번에 추가합니다.

        Args / 인자:
            df: OHLCV DataFrame / OHLCV 데이터프레임

        Returns / 반환값:
            DataFrame with all indicators added / 모든 지표가 추가된 데이터프레임
        """
        if df is None or len(df) < 60:
            return df

        df = self.add_moving_averages(df)
        df = self.add_volatility(df)
        df = self.add_momentum(df)
        df = self.add_rsi(df)
        df = self.add_macd(df)
        df = self.add_bollinger_bands(df)
        df = self.add_volume_features(df)
        df = self.add_mdd(df)
        df = self.add_adx(df)

        return df

    def process_universe(
        self,
        universe_data: Dict[str, pd.DataFrame],
    ) -> Dict[str, pd.DataFrame]:
        """
        Add features to the entire universe dataset. / 전체 유니버스 데이터에 특징을 추가합니다.

        Args / 인자:
            universe_data: dict of {ticker: DataFrame} / {종목코드: DataFrame} 딕셔너리

        Returns / 반환값:
            dict of {ticker: DataFrame} with features added / 특징이 추가된 {종목코드: DataFrame} 딕셔너리
        """
        processed = {}
        for ticker, df in universe_data.items():
            try:
                df_feat = self.add_all_features(df)
                if df_feat is not None:
                    processed[ticker] = df_feat
            except Exception as e:
                logger.debug(f"{ticker} 특징 생성 실패: {e}")

        logger.info(f"특징 생성 완료: {len(processed)}개 종목")
        return processed


# ──────────────────────────────────────────────────────────────
# Execution test / 실행 테스트
# ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys

    # Generate simple test data / 간단한 테스트용 데이터 생성
    np.random.seed(42)
    dates = pd.date_range("2023-01-01", periods=200, freq="B")
    price = 50000 * (1 + np.random.randn(200).cumsum() * 0.01)

    test_df = pd.DataFrame({
        "Open": price * (1 + np.random.randn(200) * 0.003),
        "High": price * (1 + np.abs(np.random.randn(200)) * 0.005),
        "Low": price * (1 - np.abs(np.random.randn(200)) * 0.005),
        "Close": price,
        "Volume": np.random.randint(1000000, 5000000, 200),
    }, index=dates)

    fe = FeatureEngineer()
    df_result = fe.add_all_features(test_df)

    print("생성된 특징 목록:")
    print(df_result.columns.tolist())
    print("\n최근 5행:")
    print(df_result[["Close", "MA20", "MA60", "rsi", "macd", "volatility_annual"]].tail())
