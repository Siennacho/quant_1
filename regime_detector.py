"""
regime_detector.py - 시장 체제(Regime) 분류 모듈

══════════════════════════════════════════════════════════════════════════
  ⚠️ 체제 전환 지연(Lag) 경고 — 반드시 읽으세요
══════════════════════════════════════════════════════════════════════════

[사용 지표]
  1. KOSPI MA20 / MA60 / MA120  — 추세 방향·정배열/역배열
  2. KOSPI 20일 수익률 (pct_change) — 단기 모멘텀
  3. KOSPI 20일 변동성 (rolling std × √252) — 연 환산 변동성
  4. ADX(14) — 추세 강도 (방향 무관)
  5. 변동성 역사적 분위수 (vol_percentile) — 고변동 체제 판단

[이론적 최대 신호 지연일]
  - MA20 기반 조건  → 최대 약 20거래일 지연 가능
  - MA60 기반 조건  → 최대 약 60거래일 지연 가능
  - 20일 변동성 기반 → 최대 약 20거래일 지연 가능
  - ADX(14) 기반    → 최대 약 14거래일 지연 가능

[위험 경고]
  - 시장 체제 전환은 실시간으로 즉시 감지되지 않습니다.
  - 하락장 초입·급락 직전에도 BULL/SIDEWAYS로 분류되어
    신규 매수가 발생할 수 있습니다.
  - regime filter는 손실 방지 장치가 아니라
    **위험 완화(mitigation) 장치**로 해석해야 합니다.

══════════════════════════════════════════════════════════════════════════

[핵심 아이디어]
  동일한 전략 파라미터를 상승장/하락장/횡보장에 똑같이 적용하면
  각 환경에 최적화되지 않아 성과가 떨어집니다.

  예:
    - 상승장에서 손절선(-3%)을 너무 좁게 잡으면 → 수익 종목을 조기 청산
    - 하락장에서 공격적으로 매수하면 → 연속 손실 발생

  시장 체제를 먼저 판단하고, 그에 맞게 파라미터를 자동 조정합니다.

[4가지 시장 체제]
  1. BULL  (상승장)   : 공격적으로 매수, 넓은 손절폭, 목표 수익 높임
  2. BEAR  (하락장)   : 신규 매수 금지, 기존 포지션 빠른 청산
  3. SIDEWAYS (횡보)  : 소극적 매수, 빠른 익절, 작은 포지션
  4. HIGH_VOL (고변동) : 포지션 축소, 넓은 stop, 현금 비중 확대
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass
from enum import Enum
from typing import Tuple, Dict
import logging

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────
# 시장 체제 열거형
# ──────────────────────────────────────────────────────────────

class Regime(Enum):
    BULL = "BULL"           # 상승장
    BEAR = "BEAR"           # 하락장
    SIDEWAYS = "SIDEWAYS"   # 횡보장
    HIGH_VOL = "HIGH_VOL"   # 고변동성


# ──────────────────────────────────────────────────────────────
# 체제별 파라미터 (자동 조정)
# ──────────────────────────────────────────────────────────────

@dataclass
class RegimeParams:
    """
    시장 체제별 전략 파라미터

    [설계 원칙]
      - BULL : 추세에 올라타고 오래 보유 → 손절 넓힘, 목표가 높임
      - BEAR : 자본 보호 최우선 → 신규 매수 금지, 빠른 청산
      - SIDEWAYS : 반복 범위 거래 → 빠른 익절, 작은 포지션
      - HIGH_VOL : ATR 기반 동적 조정 → 포지션 축소, stop 확대
    """
    regime: Regime

    # ── 매수 관련 ────────────────────────────────────────
    allow_new_entries: bool = True      # 신규 매수 허용 여부
    max_positions: int = 5              # 최대 보유 종목 수
    position_size_multiplier: float = 1.0  # 기본 포지션 대비 배율
    min_score_threshold: float = 60.0  # 최소 진입 점수

    # ── 매도 관련 ────────────────────────────────────────
    take_profit: float = 0.10          # 익절 수익률
    stop_loss: float = -0.03           # 손절 수익률
    trail_atr_multiple: float = 2.5    # ATR trailing stop 배수
    use_ma_exit: bool = True           # MA 기반 exit 사용 여부
    ma_exit_period: int = 20           # MA exit 기준 기간
    ma_exit_confirm_days: int = 2      # MA 이탈 확인 일수 (노이즈 필터)

    # ── 현금 관련 ────────────────────────────────────────
    target_cash_ratio: float = 0.10    # 목표 현금 비중


# 체제별 기본 파라미터 정의
REGIME_PARAMS: Dict[Regime, RegimeParams] = {

    Regime.BULL: RegimeParams(
        regime=Regime.BULL,
        allow_new_entries=True,
        max_positions=5,
        position_size_multiplier=1.0,    # 100% 풀 포지션
        min_score_threshold=55.0,        # 점수 기준 완화 (상승장에서 더 적극적)
        take_profit=0.15,                # +15% 목표 (상승장이므로 더 높게)
        stop_loss=-0.05,                 # -5% 손절 (흔들림 허용)
        trail_atr_multiple=3.0,          # ATR × 3 = 넓은 trailing stop
        use_ma_exit=True,
        ma_exit_period=60,               # MA20 대신 MA60 기준 (덜 민감)
        ma_exit_confirm_days=3,          # 3일 연속 이탈 시만 매도 (노이즈 제거)
        target_cash_ratio=0.05,          # 현금 최소화
    ),

    Regime.BEAR: RegimeParams(
        regime=Regime.BEAR,
        allow_new_entries=False,         # 신규 매수 금지
        max_positions=2,                 # 기존 포지션 최대 2개만 유지
        position_size_multiplier=0.0,    # 신규 포지션 없음
        min_score_threshold=80.0,        # 극히 선별적
        take_profit=0.05,                # +5%만 되어도 빠른 익절
        stop_loss=-0.03,                 # -3% 빠른 손절
        trail_atr_multiple=1.5,          # 좁은 trailing stop
        use_ma_exit=True,
        ma_exit_period=20,               # MA20 기준
        ma_exit_confirm_days=1,          # 즉시 매도
        target_cash_ratio=0.70,          # 현금 70% 유지
    ),

    Regime.SIDEWAYS: RegimeParams(
        regime=Regime.SIDEWAYS,
        allow_new_entries=True,
        max_positions=3,                 # 보유 종목 줄이기
        position_size_multiplier=0.6,    # 60% 포지션 (소극적)
        min_score_threshold=65.0,        # 더 엄격한 진입 기준
        take_profit=0.07,                # +7% 빠른 익절 (횡보장에서 수익 챙기기)
        stop_loss=-0.03,
        trail_atr_multiple=2.0,
        use_ma_exit=True,
        ma_exit_period=20,
        ma_exit_confirm_days=2,
        target_cash_ratio=0.30,          # 현금 30% 유지
    ),

    Regime.HIGH_VOL: RegimeParams(
        regime=Regime.HIGH_VOL,
        allow_new_entries=True,
        max_positions=3,
        position_size_multiplier=0.5,    # 50% (변동성이 크므로 포지션 줄임)
        min_score_threshold=70.0,
        take_profit=0.12,
        stop_loss=-0.06,                 # -6% (ATR이 크므로 좀 더 넓게)
        trail_atr_multiple=3.5,          # 아주 넓은 trailing (변동성 수용)
        use_ma_exit=False,               # MA exit 비활성 (노이즈 많음)
        ma_exit_period=60,
        ma_exit_confirm_days=3,
        target_cash_ratio=0.40,
    ),
}


# ──────────────────────────────────────────────────────────────
# 시장 체제 감지 클래스
# ──────────────────────────────────────────────────────────────

class RegimeDetector:
    """
    KOSPI 지수 데이터를 기반으로 현재 시장 체제를 분류합니다.

    [판단 기준]
      1. 추세 방향  : MA20 vs MA60 위치 관계
      2. 추세 강도  : ADX (Average Directional Index)
      3. 변동성 수준: VIX-proxy (KOSPI 20일 변동성의 이력 분위수)
      4. 시장 breadth: 상승 종목 비율 (선택적)

    [체제 우선순위]
      HIGH_VOL 감지 → BEAR 감지 → BULL 감지 → 나머지는 SIDEWAYS
    """

    def __init__(
        self,
        vol_threshold_high: float = 0.20,  # 연 환산 변동성 20% 이상 = 고변동
        vol_threshold_low: float = 0.10,   # 연 환산 변동성 10% 이하 = 저변동
        adx_threshold: float = 25.0,       # ADX 25 이상 = 추세 있음
    ):
        self.vol_threshold_high = vol_threshold_high
        self.vol_threshold_low = vol_threshold_low
        self.adx_threshold = adx_threshold

    # ── ADX 계산 ─────────────────────────────────────────

    @staticmethod
    def calc_adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
        """
        ADX (Average Directional Index) 계산

        [ADX란?]
          추세의 "강도"를 0~100으로 나타내는 지표 (방향은 없음)
          - ADX > 25: 추세 있음
          - ADX < 20: 추세 없음 (횡보)
          - ADX > 40: 매우 강한 추세
        """
        idx = df.index
        high = df["High"].values
        low = df["Low"].values
        close = df["Close"].values
        n = len(df)

        # True Range
        prev_close = np.concatenate([[close[0]], close[:-1]])
        tr = np.maximum(high - low,
             np.maximum(np.abs(high - prev_close), np.abs(low - prev_close)))

        # +DM, -DM
        up_move = np.concatenate([[0.0], np.diff(high)])
        down_move = np.concatenate([[0.0], -np.diff(low)])

        plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
        minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

        # Wilder's smoothing (EWM with alpha=1/period)
        alpha = 1.0 / period

        def wilder_smooth(arr):
            result = np.zeros(n)
            result[0] = arr[0]
            for i in range(1, n):
                result[i] = result[i-1] * (1 - alpha) + arr[i] * alpha
            return result

        atr_s = wilder_smooth(tr)
        plus_di = 100 * wilder_smooth(plus_dm) / (atr_s + 1e-10)
        minus_di = 100 * wilder_smooth(minus_dm) / (atr_s + 1e-10)

        dx = 100 * np.abs(plus_di - minus_di) / (plus_di + minus_di + 1e-10)
        adx_vals = wilder_smooth(dx)

        return pd.Series(adx_vals, index=idx)

    # ── 변동성 분위수 (역사적 변동성 대비 현재 수준) ─────

    @staticmethod
    def calc_vol_percentile(market_df: pd.DataFrame, window: int = 20, lookback: int = 252) -> pd.Series:
        """
        현재 변동성이 과거 1년 대비 몇 분위수에 있는지 계산합니다.

        분위수 높음 = 현재 변동성이 역사적으로 높은 편 = 고변동성 체제

        Returns:
            0~100 사이의 분위수 시계열
        """
        daily_vol = market_df["Close"].pct_change().rolling(window).std() * np.sqrt(252)
        percentile = daily_vol.rolling(lookback).rank(pct=True) * 100
        return percentile

    # ── 핵심: 날짜별 체제 분류 ────────────────────────────

    def detect(self, market_df: pd.DataFrame) -> pd.Series:
        """
        KOSPI 지수 데이터로 날짜별 시장 체제를 분류합니다.

        Args:
            market_df: KOSPI OHLCV DataFrame

        Returns:
            날짜 인덱스의 Regime 시리즈
        """
        df = market_df.copy()
        n = len(df)

        # ── 기술적 지표 계산 ──────────────────────────────
        df["MA20"] = df["Close"].rolling(20).mean()
        df["MA60"] = df["Close"].rolling(60).mean()
        df["MA120"] = df["Close"].rolling(120).mean()

        # 20일 변동성 (연 환산)
        df["vol_20d"] = df["Close"].pct_change().rolling(20).std() * np.sqrt(252)

        # ADX
        df["adx"] = self.calc_adx(df, period=14)

        # 변동성 분위수 (과거 1년 대비)
        df["vol_pct"] = self.calc_vol_percentile(df)

        # ── 체제 분류 로직 ────────────────────────────────
        regimes = []

        for i in range(n):
            row = df.iloc[i]

            # 데이터 부족 시 기본값
            if i < 120 or pd.isna(row["MA120"]):
                regimes.append(Regime.SIDEWAYS)
                continue

            close = row["Close"]
            ma20 = row["MA20"]
            ma60 = row["MA60"]
            ma120 = row["MA120"]
            vol = row["vol_20d"]
            adx = row["adx"] if not pd.isna(row["adx"]) else 20.0
            vol_pct = row["vol_pct"] if not pd.isna(row["vol_pct"]) else 50.0

            # ── 우선순위 1: 고변동성 체제 ─────────────────
            # 변동성이 역사적 80분위수 이상 → HIGH_VOL
            if vol_pct > 80 or vol > self.vol_threshold_high:
                regimes.append(Regime.HIGH_VOL)
                continue

            # ── 우선순위 2: 하락장 ─────────────────────────
            # 지수 < MA60 AND MA20 < MA60 (역배열) AND ADX 있음
            if close < ma60 and ma20 < ma60:
                regimes.append(Regime.BEAR)
                continue

            # ── 우선순위 3: 상승장 ─────────────────────────
            # 지수 > MA20 > MA60 > MA120 (정배열) AND ADX 있음
            if close > ma20 and ma20 > ma60 and ma60 > ma120 and adx > self.adx_threshold:
                regimes.append(Regime.BULL)
                continue

            # ── 나머지: 횡보장 ────────────────────────────
            regimes.append(Regime.SIDEWAYS)

        result = pd.Series(regimes, index=df.index, name="regime")
        return result

    def get_regime_at(self, market_df: pd.DataFrame, date: pd.Timestamp) -> Regime:
        """특정 날짜의 체제를 반환합니다."""
        regime_series = self.detect(market_df)
        data_to_date = regime_series[regime_series.index <= date]
        if data_to_date.empty:
            return Regime.SIDEWAYS
        return data_to_date.iloc[-1]

    def get_params(self, regime: Regime) -> RegimeParams:
        """체제에 맞는 전략 파라미터를 반환합니다."""
        return REGIME_PARAMS[regime]

    # ── 체제 통계 출력 ────────────────────────────────────

    def regime_summary(self, regime_series: pd.Series) -> pd.DataFrame:
        """
        백테스트 기간의 체제 분포를 요약합니다.

        Returns:
            체제별 일수, 비율 DataFrame
        """
        counts = regime_series.value_counts()
        total = len(regime_series)

        summary = pd.DataFrame({
            "일수": counts,
            "비율": (counts / total * 100).round(1),
        })
        summary.index = [r.value for r in summary.index]
        summary = summary.sort_values("일수", ascending=False)
        return summary


# ──────────────────────────────────────────────────────────────
# 실행 테스트
# ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import numpy as np

    # 가상 KOSPI 데이터 생성 (3가지 국면 시뮬레이션)
    np.random.seed(42)
    n = 800
    dates = pd.date_range("2022-01-03", periods=n, freq="B")

    # 상승 → 하락 → 횡보 → 상승 패턴
    segments = [
        np.cumprod(1 + 0.0008 + np.random.randn(200) * 0.008),  # 상승
        np.cumprod(1 - 0.0005 + np.random.randn(200) * 0.012),  # 하락
        np.cumprod(1 + 0.0001 + np.random.randn(200) * 0.007),  # 횡보
        np.cumprod(1 + 0.0007 + np.random.randn(200) * 0.009),  # 상승
    ]
    price_raw = np.concatenate(segments)
    price = 2600 * price_raw / price_raw[0]

    market_df = pd.DataFrame({
        "Open": price * 0.998,
        "High": price * 1.005,
        "Low":  price * 0.995,
        "Close": price,
        "Volume": np.zeros(n),
    }, index=dates)

    detector = RegimeDetector()
    regime_series = detector.detect(market_df)

    print("시장 체제 분류 결과:")
    print(detector.regime_summary(regime_series))

    print("\n최근 10일 체제:")
    print(regime_series.tail(10).apply(lambda x: x.value))
