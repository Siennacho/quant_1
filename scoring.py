"""
scoring.py - Step 3: Stock scoring and signals / 3단계: 종목 스코어링 및 신호 생성

Features / 주요 기능:
  - Four sub-scores (0–100): trend, stability, momentum, volume / 4가지 점수 부여: 추세, 안정성, 모멘텀, 거래량
  - Composite score ranking / 종합 점수 계산 및 랭킹
  - Buy/sell signal generation / 매수/매도 신호 생성
  - Market filter (KOSPI regime) / 시장 전체 상태 판단 (KOSPI 필터)
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional, Tuple, List
import logging

from config import config

logger = logging.getLogger(__name__)


class StockScorer:
    """
    Stock scoring class / 종목 스코어링 클래스.

    Usage / 사용 예시:
        scorer = StockScorer()
        scores = scorer.score_all(universe_data)
        top_stocks = scorer.get_top_stocks(scores)
    """

    def __init__(self, cfg=None):
        self.cfg = cfg or config

    # ──────────────────────────────────────────────────────────
    # 1. Individual score calculation functions / 개별 점수 계산 함수들
    # ──────────────────────────────────────────────────────────

    def calc_trend_score(self, df: pd.DataFrame) -> float:
        """
        Calculate trend score (0–100). / 추세 점수 계산 (0~100점)

        [Scoring criteria / 점수 기준]
          - MA bullish alignment (MA5>MA20>MA60>MA120): +40 / MA 정배열(MA5>MA20>MA60>MA120): +40점
          - Current price > MA20: +20 / 현재가 > MA20: +20점
          - Positive MA20 slope: +20 / MA20 기울기 양수: +20점
          - MACD > 0: +10 / MACD > 0: +10점
          - Above Bollinger mid-band: +10 / 볼린저 밴드 중간 위: +10점

        High score = strong uptrend. / 높은 점수 = 강한 상승 추세
        """
        if df is None or len(df) < 5:
            return 0.0

        score = 0.0
        last = df.iloc[-1]

        # Check MA bullish alignment (most important trend signal) / MA 정배열 확인 (가장 중요한 추세 신호)
        try:
            ma5_ok = last["MA5"] > last["MA20"] if not pd.isna(last.get("MA5", np.nan)) else False
            ma20_ok = last["MA20"] > last["MA60"] if not pd.isna(last.get("MA20", np.nan)) else False
            ma60_ok = last["MA60"] > last["MA120"] if not pd.isna(last.get("MA60", np.nan)) else False

            if ma5_ok and ma20_ok and ma60_ok:
                score += 40  # Full bullish alignment / 완전한 정배열
            elif ma20_ok and ma60_ok:
                score += 25  # Mid/long-term alignment / 중장기 정배열
            elif ma20_ok:
                score += 10  # Short-term alignment / 단기 정배열

            # Current price > MA20 / 현재가 > MA20
            if not pd.isna(last.get("MA20", np.nan)) and last["Close"] > last["MA20"]:
                score += 20

            # MA20 slope / MA20 기울기
            if not pd.isna(last.get("ma20_slope", np.nan)) and last["ma20_slope"] > 0:
                score += 20

            # MACD positive check / MACD 양수 확인
            if not pd.isna(last.get("macd", np.nan)) and last["macd"] > 0:
                score += 10

            # Above Bollinger mid-band / 볼린저 밴드 중간 이상
            if not pd.isna(last.get("bb_pct_b", np.nan)) and last["bb_pct_b"] > 0.5:
                score += 10

        except (KeyError, TypeError):
            pass

        return min(score, 100.0)

    def calc_stability_score(self, df: pd.DataFrame) -> float:
        """
        Calculate stability score (0–100). / 안정성 점수 계산 (0~100점)

        [Scoring criteria / 점수 기준]
          Low volatility, low MDD → high score. / 낮은 변동성, 낮은 MDD → 높은 점수.
          Excess volatility implies higher crash risk. / 변동성이 너무 높으면 급락 위험이 높음.

        [Caution / 주의]
          Low volatility is not always better. / 변동성이 낮다고 무조건 좋은 건 아님.
          Very low volatility may mean poor liquidity. / 너무 낮으면 유동성이 부족할 수 있음.
        """
        if df is None or len(df) < 20:
            return 0.0

        score = 100.0  # Start at 100 and deduct / 100점에서 깎는 방식
        last = df.iloc[-1]

        try:
            # Deduct based on annualized volatility / 연 환산 변동성 기준 감점
            vol = last.get("volatility_annual", np.nan)
            if not pd.isna(vol):
                if vol > 0.60:     # >=60% → very risky / 60% 이상 → 매우 위험
                    score -= 50
                elif vol > 0.40:   # 40–60% → risky / 40~60% → 위험
                    score -= 30
                elif vol > 0.25:   # 25–40% → caution / 25~40% → 주의
                    score -= 15
                elif vol > 0.15:   # 15–25% → normal / 15~25% → 보통
                    score -= 5
                # <=15% → stable (no deduction) / 15% 이하 → 안정적 (감점 없음)

            # Deduct based on MDD / MDD 기준 감점
            mdd_col = f"mdd_{self.cfg.feature.mdd_window}d"
            mdd = last.get(mdd_col, np.nan)
            if not pd.isna(mdd):
                mdd_abs = abs(mdd)
                if mdd_abs > 0.30:     # >=30% drawdown / 30% 이상 낙폭
                    score -= 30
                elif mdd_abs > 0.20:   # 20–30% drawdown / 20~30% 낙폭
                    score -= 20
                elif mdd_abs > 0.10:   # 10–20% drawdown / 10~20% 낙폭
                    score -= 10

        except (KeyError, TypeError):
            pass

        return max(score, 0.0)

    def calc_momentum_score(self, df: pd.DataFrame) -> float:
        """
        Calculate momentum score (0–100). / 모멘텀 점수 계산 (0~100점)

        [Scoring criteria / 점수 기준]
          - Based on 60d return, 20d return, and RSI / 60일 수익률, 20일 수익률, RSI 기반 점수 계산

        [Caution / 주의]
          - Very high momentum (>=+50%) may mean overbought / 모멘텀이 너무 높으면(+50% 이상) 이미 과매수 상태일 수 있음
          - RSI overbought (>75) zone gets penalty / RSI 과매수(>75) 구간은 감점
        """
        if df is None or len(df) < 60:
            return 0.0

        score = 50.0  # Base 50 points / 기본 50점
        last = df.iloc[-1]

        try:
            # 60-day momentum return score / 60일 모멘텀 수익률 점수
            ret_60d = last.get("return_60d", np.nan)
            if not pd.isna(ret_60d):
                if ret_60d > 0.30:       # >=+30% / +30% 이상
                    score += 30
                elif ret_60d > 0.15:     # +15~30% / +15~30%
                    score += 20
                elif ret_60d > 0.05:     # +5~15% / +5~15%
                    score += 10
                elif ret_60d > 0:        # 0~5% / 0~5%
                    score += 5
                elif ret_60d < -0.20:    # <=-20% / -20% 이하
                    score -= 30
                elif ret_60d < -0.10:    # -10~-20% / -10~-20%
                    score -= 20
                elif ret_60d < 0:        # 0~-10% / 0~-10%
                    score -= 10

            # RSI adjustment / RSI 점수 조정
            rsi = last.get("rsi", np.nan)
            if not pd.isna(rsi):
                if rsi > 75:         # Overbought → penalty / 과매수 → 감점
                    score -= 20
                elif rsi > 65:       # Slightly overbought / 약간 과매수
                    score -= 5
                elif 45 <= rsi <= 65:  # Healthy zone → bonus / 적정 구간 → 가점
                    score += 10
                elif rsi < 30:       # Oversold → mild bounce hope / 과매도 → 반등 기대 (약간 가점)
                    score += 5

            # MACD histogram direction / MACD 히스토그램 방향
            macd_hist = last.get("macd_histogram", np.nan)
            if not pd.isna(macd_hist) and macd_hist > 0:
                score += 10

        except (KeyError, TypeError):
            pass

        return max(0.0, min(score, 100.0))

    def calc_volume_score(self, df: pd.DataFrame) -> float:
        """
        Calculate volume score (0–100). / 거래량 점수 계산 (0~100점)

        [Scoring criteria / 점수 기준]
          - Volume ratio, OBV trend, and turnover-based score / 거래량 비율, OBV 추세, 거래대금 기반 점수

        [Meaning / 의미]
          - Price up + volume up = strong bullish signal / 가격 상승 + 거래량 증가 = 강한 상승 신호
          - Price up + volume down = weak signal (caution) / 가격 상승 + 거래량 감소 = 약한 신호 (주의)
        """
        if df is None or len(df) < 20:
            return 0.0

        score = 50.0
        last = df.iloc[-1]

        try:
            # Volume ratio score / 거래량 비율 점수
            vol_ratio = last.get("volume_ratio", np.nan)
            if not pd.isna(vol_ratio):
                if vol_ratio > 2.0:      # >=2x average / 평균의 2배 이상
                    score += 25
                elif vol_ratio > 1.5:    # >=1.5x / 1.5배 이상
                    score += 15
                elif vol_ratio > 1.2:    # >=1.2x / 1.2배 이상
                    score += 5
                elif vol_ratio < 0.5:    # <=half average (illiquid) / 평균의 절반 이하 (유동성 부족)
                    score -= 20

            # OBV trend (20-day OBV slope) / OBV 추세 (최근 20일 OBV 기울기)
            if "obv" in df.columns and len(df) >= 20:
                obv_recent = df["obv"].iloc[-20:]
                obv_slope = (obv_recent.iloc[-1] - obv_recent.iloc[0]) / (abs(obv_recent.iloc[0]) + 1)
                if obv_slope > 0.05:     # OBV rising / OBV 상승 추세
                    score += 15
                elif obv_slope < -0.05:  # OBV falling / OBV 하락 추세
                    score -= 15

            # Price up + volume up check (last 5 days) / 가격 상승 + 거래량 증가 확인 (최근 5일)
            if len(df) >= 5:
                price_up = df["Close"].iloc[-1] > df["Close"].iloc[-5]
                vol_up = df["Volume"].iloc[-5:].mean() > df["Volume"].iloc[-25:-5].mean()
                if price_up and vol_up:
                    score += 10

        except (KeyError, TypeError):
            pass

        return max(0.0, min(score, 100.0))

    # ──────────────────────────────────────────────────────────
    # 2. Composite score calculation / 종합 점수 계산
    # ──────────────────────────────────────────────────────────

    def score_single_stock(self, df: pd.DataFrame) -> Dict[str, float]:
        """
        Compute all scores for a single ticker / 단일 종목의 모든 점수를 계산합니다.

        Returns / 반환값:
            {
                "trend_score"    : Trend score (0–100) / 추세 점수 (0~100),
                "stability_score": Stability score (0–100) / 안정성 점수 (0~100),
                "momentum_score" : Momentum score (0–100) / 모멘텀 점수 (0~100),
                "volume_score"   : Volume score (0–100) / 거래량 점수 (0~100),
                "total_score"    : Composite score (0–100) / 종합 점수 (0~100),
            }
        """
        scfg = self.cfg.scoring

        trend = self.calc_trend_score(df)
        stability = self.calc_stability_score(df)
        momentum = self.calc_momentum_score(df)
        volume = self.calc_volume_score(df)

        # Weighted average for composite score / 가중 평균으로 종합 점수 계산
        total = (
            trend * scfg.weight_trend
            + stability * scfg.weight_stability
            + momentum * scfg.weight_momentum
            + volume * scfg.weight_volume
        )

        return {
            "trend_score": round(trend, 2),
            "stability_score": round(stability, 2),
            "momentum_score": round(momentum, 2),
            "volume_score": round(volume, 2),
            "total_score": round(total, 2),
        }

    def score_all(
        self,
        universe_data: Dict[str, pd.DataFrame],
        date: Optional[pd.Timestamp] = None,
    ) -> pd.DataFrame:
        """
        Score entire universe and build rankings / 전체 유니버스 종목의 점수를 계산하고 랭킹을 생성합니다.

        Args / 인자:
            universe_data: {ticker: DataFrame} / {종목코드: DataFrame}
            date         : Score as of this date (None = latest) / 특정 날짜 기준으로 점수 계산 (None이면 최신 데이터)

        Returns / 반환값:
            Score DataFrame (ticker, scores, composite, rank) / 점수 DataFrame (종목코드, 각 점수, 종합 점수, 랭킹)
        """
        records = []

        for ticker, df in universe_data.items():
            if df is None or len(df) < 60:
                continue

            # Use only data on or before date (no lookahead) / 특정 날짜 이전 데이터만 사용 (미래 데이터 사용 방지)
            if date is not None:
                df = df[df.index <= date]
                if len(df) < 60:
                    continue

            scores = self.score_single_stock(df)
            scores["ticker"] = ticker

            # Additional metadata / 추가 정보
            last = df.iloc[-1]
            scores["close"] = last["Close"]
            scores["rsi"] = last.get("rsi", np.nan)
            scores["volatility"] = last.get("volatility_annual", np.nan)
            scores["return_60d"] = last.get("return_60d", np.nan)

            records.append(scores)

        if not records:
            return pd.DataFrame()

        result_df = pd.DataFrame(records)
        result_df = result_df.sort_values("total_score", ascending=False)
        result_df["rank"] = range(1, len(result_df) + 1)
        result_df = result_df.set_index("ticker")

        return result_df

    # ──────────────────────────────────────────────────────────
    # 3. Buy signal generation / 매수 신호 생성
    # ──────────────────────────────────────────────────────────

    def check_buy_signal(
        self,
        df: pd.DataFrame,
        score: float,
        market_df: pd.DataFrame = None,
    ) -> Tuple[bool, str]:
        """
        Check whether a buy signal is active / 매수 신호 여부를 확인합니다.

        Args / 인자:
            df       : Single-ticker data / 개별 종목 데이터
            score    : Composite score / 종합 점수
            market_df: KOSPI index data (market filter) / KOSPI 지수 데이터 (시장 필터용)

        Returns / 반환값:
            (buy_flag, reason) / (매수 여부, 이유 설명)
        """
        scfg = self.cfg.strategy

        if df is None or len(df) < 20:
            return False, "데이터 부족"

        last = df.iloc[-1]

        # Condition 1: Market filter (KOSPI regime) / 조건 1: 시장 필터 (KOSPI 상태 확인)
        if scfg.use_market_filter and market_df is not None and len(market_df) >= 20:
            mkt_last = market_df.iloc[-1]
            mkt_ma20 = market_df["Close"].rolling(20).mean().iloc[-1]

            if mkt_last["Close"] < mkt_ma20:
                return False, "시장 하락 추세 (KOSPI < MA20)"

            # Check consecutive KOSPI down days / KOSPI 연속 하락 확인
            recent_returns = market_df["Close"].pct_change().iloc[-scfg.market_down_days_limit:]
            if (recent_returns < 0).all():
                return False, f"시장 {scfg.market_down_days_limit}일 연속 하락"

        # Condition 2: Minimum composite score / 조건 2: 종합 점수 기준
        if score < scfg.min_momentum_score:
            return False, f"점수 부족 ({score:.1f} < {scfg.min_momentum_score})"

        # Condition 3: MA bullish alignment / 조건 3: MA 정배열 확인
        if scfg.require_golden_cross:
            ma20 = last.get("MA20", np.nan)
            ma60 = last.get("MA60", np.nan)
            if not pd.isna(ma20) and not pd.isna(ma60):
                if ma20 <= ma60:
                    return False, "MA 역배열 (MA20 < MA60)"

        # Condition 4: Price above MA20 / 조건 4: 현재가 > MA20
        if scfg.require_above_ma20:
            ma20 = last.get("MA20", np.nan)
            if not pd.isna(ma20) and last["Close"] <= ma20:
                return False, "현재가 MA20 아래"

        # Condition 5: RSI overbought check / 조건 5: RSI 과매수 확인
        rsi = last.get("rsi", np.nan)
        if not pd.isna(rsi) and rsi > self.cfg.scoring.rsi_overbought:
            return False, f"RSI 과매수 ({rsi:.1f} > {self.cfg.scoring.rsi_overbought})"

        # Condition 6: Volume check / 조건 6: 거래량 확인
        vol_ratio = last.get("volume_ratio", np.nan)
        if not pd.isna(vol_ratio) and vol_ratio < scfg.volume_increase_ratio:
            return False, f"거래량 부족 (비율: {vol_ratio:.2f})"

        # Condition 7: Volatility filter / 조건 7: 변동성 필터
        vol_annual = last.get("volatility_annual", np.nan)
        if not pd.isna(vol_annual) and vol_annual > self.cfg.scoring.max_volatility:
            return False, f"변동성 과다 ({vol_annual:.1%} > {self.cfg.scoring.max_volatility:.1%})"

        return True, "모든 조건 충족"

    # ──────────────────────────────────────────────────────────
    # 4. Sell signal generation / 매도 신호 생성
    # ──────────────────────────────────────────────────────────

    def check_sell_signal(
        self,
        df: pd.DataFrame,
        entry_price: float,
        entry_date: pd.Timestamp,
        current_date: pd.Timestamp,
    ) -> Tuple[bool, str]:
        """
        Check whether a sell signal is active / 매도 신호 여부를 확인합니다.

        Args / 인자:
            df          : Single-ticker data / 개별 종목 데이터
            entry_price : Entry price / 매수 가격
            entry_date  : Entry date / 매수 날짜
            current_date: Current date / 현재 날짜

        Returns / 반환값:
            (sell_flag, reason) / (매도 여부, 이유)
        """
        scfg = self.cfg.strategy

        if df is None or len(df) == 0:
            return True, "데이터 없음"

        current_price = df.iloc[-1]["Close"]
        profit_rate = (current_price - entry_price) / entry_price

        # Take-profit condition / 익절 조건
        if profit_rate >= scfg.take_profit:
            return True, f"목표 수익 달성 ({profit_rate:.1%})"

        # Stop-loss condition / 손절 조건
        if profit_rate <= scfg.stop_loss:
            return True, f"손절 발동 ({profit_rate:.1%})"

        # Trend breakdown / 추세 붕괴
        if scfg.sell_on_trend_break:
            last = df.iloc[-1]
            ma20 = last.get("MA20", np.nan)
            if not pd.isna(ma20) and current_price < ma20:
                return True, "추세 붕괴 (종가 < MA20)"

        # Max holding period exceeded / 최대 보유 기간 초과
        hold_days = (current_date - entry_date).days
        # Convert to business days (~0.71 factor) / 영업일 기준으로 환산 (약 0.71 배)
        hold_business_days = int(hold_days * 0.71)
        if hold_business_days > scfg.max_hold_days:
            return True, f"보유 기간 초과 ({hold_business_days}일)"

        return False, "보유 유지"

    # ──────────────────────────────────────────────────────────
    # 5. Top stock selection / 상위 종목 선별
    # ──────────────────────────────────────────────────────────

    def get_top_stocks(self, score_df: pd.DataFrame) -> pd.DataFrame:
        """
        Return top N tickers by composite score / 종합 점수 상위 N개 종목을 반환합니다.

        Extra filters / 추가 필터:
          - Exclude excessive volatility / 변동성 과다 종목 제외
          - Exclude RSI overbought / RSI 과매수 종목 제외
        """
        if score_df is None or len(score_df) == 0:
            return pd.DataFrame()

        scfg = self.cfg.scoring
        filtered = score_df.copy()

        # Volatility filter / 변동성 필터
        if "volatility" in filtered.columns:
            filtered = filtered[
                filtered["volatility"].isna() | (filtered["volatility"] <= scfg.max_volatility)
            ]

        # RSI overbought filter / RSI 과매수 필터
        if "rsi" in filtered.columns:
            filtered = filtered[
                filtered["rsi"].isna() | (filtered["rsi"] <= scfg.rsi_overbought)
            ]

        # Top N / 상위 N개
        top = filtered.nlargest(scfg.top_n_stocks, "total_score")
        return top


class SectorLimiter:
    """
    Sector concentration limit — max N names per sector / 섹터 집중 제한 — 동일 섹터 최대 N종목.

    Missing sector info uses 'UNKNOWN' with the same rules. / 섹터 정보가 없으면 'UNKNOWN'으로 처리하며 동일 규칙 적용.
    """

    def __init__(
        self,
        sector_map: Dict[str, str],
        max_per_sector: int = 2,
        name_map: Optional[Dict[str, str]] = None,
    ):
        self.sector_map = sector_map
        self.max_per_sector = max_per_sector
        self.name_map = name_map or {}
        self.skip_logs: List[dict] = []

    def get_sector(self, ticker: str) -> str:
        """Return sector name for ticker (UNKNOWN if missing) / 종목 섹터명 반환 (없으면 UNKNOWN)."""
        return self.sector_map.get(ticker, "UNKNOWN")

    def can_add(
        self,
        ticker: str,
        held_tickers: List[str],
        pending_buy_tickers: Optional[List[str]] = None,
    ) -> Tuple[bool, str, int]:
        """
        Whether adding stays within sector cap / 섹터 한도 내 추가 가능 여부.

        Returns / 반환값:
            (allowed, sector, current_sector_count) / (가능 여부, 섹터명, 현재 섹터 보유 수)
        """
        sector = self.get_sector(ticker)
        combined = list(held_tickers) + (pending_buy_tickers or [])
        count = sum(1 for t in combined if self.get_sector(t) == sector)
        if count >= self.max_per_sector:
            return False, sector, count
        return True, sector, count

    def log_skip(
        self,
        date: pd.Timestamp,
        ticker: str,
        name: str,
        sector: str,
        current_count: int,
    ):
        """Record skip log when sector cap exceeded / 섹터 한도 초과 skip 로그 기록."""
        entry = {
            "date": date,
            "ticker": ticker,
            "name": name,
            "sector": sector,
            "sector_holdings": current_count,
        }
        self.skip_logs.append(entry)
        logger.info(
            f"  [섹터 skip] {date.date()} | {name}({ticker}) | "
            f"섹터:{sector} | 보유:{current_count}/{self.max_per_sector}"
        )


# ──────────────────────────────────────────────────────────────
# Run test / 실행 테스트
# ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    from feature_engineering import FeatureEngineer
    import numpy as np

    # Generate synthetic test data / 테스트용 가상 데이터 생성
    np.random.seed(42)
    fe = FeatureEngineer()
    scorer = StockScorer()

    universe = {}
    for i, ticker in enumerate(["A001", "A002", "A003"]):
        n = 200
        dates = pd.date_range("2023-01-01", periods=n, freq="B")
        trend = 1 + i * 0.0005  # Different trend per ticker / 종목마다 다른 추세
        price = 10000 * np.cumprod(trend + np.random.randn(n) * 0.01)
        df = pd.DataFrame({
            "Open": price * 0.99,
            "High": price * 1.01,
            "Low":  price * 0.98,
            "Close": price,
            "Volume": np.random.randint(100000, 500000, n),
        }, index=dates)
        universe[ticker] = fe.add_all_features(df)

    scores = scorer.score_all(universe)
    print("종목 점수 결과:")
    print(scores[["trend_score", "stability_score", "momentum_score", "volume_score", "total_score"]])
