"""
config.py - Strategy and system settings / 전략 및 시스템 설정 파일

Central configuration for all parameters.
모든 파라미터를 한 곳에서 관리합니다.
Edit this file only when changing strategy behavior.
전략을 바꾸고 싶을 때 이 파일만 수정하면 됩니다.
"""

import os
from dataclasses import dataclass, field
from typing import List
from dotenv import load_dotenv

# Load sensitive values from .env (API keys, etc.) / .env 파일에서 민감한 정보 불러오기 (API 키 등)
load_dotenv()


# ============================================================
# 1. Data collection / 데이터 수집 설정
# ============================================================
@dataclass
class DataConfig:
    # Backtest period / 백테스트 기간 설정
    start_date: str = "2021-01-01"   # Start date / 시작일
    end_date: str = "2024-12-31"     # End date / 종료일

    # Universe: which stocks to analyze / 유니버스: 어떤 주식들을 분석 대상으로 삼을지
    # "KOSPI200" → KOSPI 200 constituents only / 코스피 200 종목만
    # "KOSPI"    → Full KOSPI / 코스피 전체
    # "ALL"      → KOSPI + KOSDAQ (slow) / 코스피 + 코스닥 전체 (느림)
    universe: str = "KOSPI200"

    # Minimum market cap (100M KRW units) — exclude tiny names / 최소 시가총액 (억 원 단위) - 너무 작은 종목 제외
    min_market_cap: int = 3000       # 300B KRW or more / 3,000억 원 이상

    # Minimum average daily turnover (100M KRW) — liquidity filter / 최소 일평균 거래대금 (억 원) - 유동성 확보
    min_avg_volume_value: int = 50   # 5B KRW or more / 50억 원 이상

    # Data cache directory / 데이터 캐시 디렉토리
    cache_dir: str = "data/cache"

    # Default period for real-data v1 vs v2 comparison / 실데이터 v1 vs v2 비교 기본 기간
    real_compare_start: str = "2020-01-01"
    real_compare_end: str = "2024-12-31"


# ============================================================
# 2. Feature engineering / 특징(Feature) 생성 설정
# ============================================================
@dataclass
class FeatureConfig:
    # Moving-average lookback periods / 이동평균 기간 설정
    ma_periods: List[int] = field(default_factory=lambda: [5, 20, 60, 120])

    # Volatility window (business days) / 변동성 계산 기간 (영업일 기준)
    volatility_window: int = 20      # 20-day volatility / 20일 변동성

    # Momentum return lookback / 모멘텀 수익률 계산 기간
    momentum_window: int = 60        # 3-month momentum / 3개월 모멘텀

    # RSI lookback / RSI 계산 기간
    rsi_period: int = 14

    # Max drawdown (MDD) window / 최대낙폭(MDD) 계산 윈도우
    mdd_window: int = 60

    # Volume moving-average period / 거래량 이동평균 기간
    volume_ma_period: int = 20


# ============================================================
# 3. Stock scoring / 종목 스코어링 설정
# ============================================================
@dataclass
class ScoringConfig:
    # Score component weights (sum = 1.0) / 각 점수 항목의 가중치 (합계 = 1.0)
    weight_trend: float = 0.30      # Trend score weight / 추세 점수 가중치
    weight_stability: float = 0.25  # Stability score weight / 안정성 점수 가중치
    weight_momentum: float = 0.25   # Momentum score weight / 모멘텀 점수 가중치
    weight_volume: float = 0.20     # Volume score weight / 거래량 점수 가중치

    # Top N names as buy candidates / 상위 N개 종목만 매수 후보로 선택
    top_n_stocks: int = 20

    # Filter: exclude if annualized vol exceeds this / 필터: 변동성이 이 값보다 크면 제외 (연 환산 기준)
    max_volatility: float = 0.50    # Exclude if vol >= 50% annualized / 연 50% 이상 변동성 종목 제외

    # Filter: skip buys when RSI is overbought / 필터: RSI 과매수 구간에서는 매수 안 함
    rsi_overbought: float = 75.0

    # Filter: RSI oversold threshold for buy consideration / 필터: RSI 과매도 구간 (이 값 이하면 매수 고려)
    rsi_oversold: float = 30.0

    # Sector diversification: max names per sector / 섹터 분산: 동일 섹터 최대 보유 종목 수
    max_sector_positions: int = 2


# ============================================================
# 4. Buy/sell strategy / 매수/매도 전략 설정
# ============================================================
@dataclass
class StrategyConfig:
    # ── Buy conditions / 매수 조건 ──────────────────────────────────
    # Price must be above MA20 / 현재가가 MA20보다 위에 있어야 함
    require_above_ma20: bool = True

    # MA20 must be above MA60 (golden cross alignment) / MA20이 MA60보다 위에 있어야 함 (정배열)
    require_golden_cross: bool = True

    # Minimum momentum score (0–100) to allow a buy / 최소 모멘텀 점수 (0~100 사이, 이 값 이상이어야 매수)
    min_momentum_score: float = 60.0

    # Volume confirmation: current vol >= N × 20-day average / 거래량 확인: 현재 거래량이 20일 평균의 N배 이상
    volume_increase_ratio: float = 1.2

    # ── Sell conditions / 매도 조건 ──────────────────────────────────
    # Take-profit target / 목표 수익률 (익절)
    take_profit: float = 0.10       # Sell at +10% / +10% 도달 시 매도

    # Stop-loss threshold / 손절 수익률
    stop_loss: float = -0.03        # Cut at -3% / -3% 도달 시 손절

    # Sell on trend break: price falls below MA20 / 추세 붕괴 시 매도: 현재가가 MA20 아래로 내려가면 매도
    sell_on_trend_break: bool = True

    # Maximum holding period (business days) / 최대 보유 기간 (영업일)
    max_hold_days: int = 60         # Force exit review after 60 days / 60일 이상 보유 중이면 강제 매도 고려

    # ── Market-wide filter / 시장 전체 필터 ─────────────────────────────
    # Block new buys when KOSPI is below MA20 / KOSPI 지수가 MA20 아래면 신규 매수 금지
    use_market_filter: bool = True

    # Block new buys after N consecutive down days on KOSPI / KOSPI 가 N일 연속 하락 시 신규 매수 금지
    market_down_days_limit: int = 5


# ============================================================
# 5. Portfolio / risk management / 포트폴리오 / 리스크 관리 설정
# ============================================================
@dataclass
class PortfolioConfig:
    # Initial capital (KRW) / 초기 자본 (원)
    initial_capital: float = 10_000_000  # 10M KRW / 1,000만 원

    # Maximum number of open positions / 최대 보유 종목 수
    max_positions: int = 5

    # Max weight per name (fraction of total capital) / 종목당 최대 투자 비중 (전체 자본 대비)
    max_position_size: float = 0.20     # Up to 20% per stock / 한 종목에 최대 20%

    # Slippage estimate per side (buy/sell) / 슬리피지 (체결 시 발생하는 손실 추정) - 매수/매도 각각
    slippage: float = 0.001             # 0.1% per side / 매수·매도 각 0.1%

    # Extra slippage for low-liquidity names (avg turnover < 5B KRW) / 저유동 종목 추가 슬리피지 (일평균 거래대금 50억 미만)
    low_liquidity_slippage: float = 0.002  # 0.2% extra / 추가 0.2%

    # Low-liquidity threshold: average daily turnover (KRW) / 저유동 판단 기준: 일평균 거래대금 (원)
    low_liquidity_threshold_won: float = 5_000_000_000  # 5B KRW / 50억

    # Broker commission / 수수료 (증권사 수수료)
    commission: float = 0.00015         # 0.015% (online tier) / 0.015% (온라인 기준)

    # Securities transaction tax (on sells) / 증권거래세 (매도 시 부과)
    tax: float = 0.002                  # 0.2% (KOSPI, 2024) / 0.2% (코스피 기준 2024년)

    # Execution: signal at signal_day close → fill at next_day Open / 체결 방식: signal_day 종가 신호 → next_day Open 체결
    execution_on_next_day: bool = True
    execution_price_field: str = "Open"   # Open | Close / 시가 또는 종가

    # Market crash rule: liquidate all if KOSPI drops N% quickly / KOSPI가 N% 이상 단기 하락 시 전 포지션 청산
    market_crash_threshold: float = -0.05  # -5% threshold / -5% 기준


# ============================================================
# 6. Notifications / API (from environment) / 알림 / API 설정 (환경변수에서 읽어옴)
# ============================================================
@dataclass
class NotificationConfig:
    # Telegram settings (store in .env) / 텔레그램 설정 (.env 파일에 저장 권장)
    telegram_token: str = field(
        default_factory=lambda: os.getenv("TELEGRAM_BOT_TOKEN", "")
    )
    telegram_chat_id: str = field(
        default_factory=lambda: os.getenv("TELEGRAM_CHAT_ID", "")
    )

    # Enable outbound notifications / 알림 발송 여부
    enable_telegram: bool = False   # Set True to send alerts / True로 바꾸면 실제 알림 발송


@dataclass
class BrokerConfig:
    # Korea Investment & Securities Open API / 한국투자증권 Open API 설정
    app_key: str = field(
        default_factory=lambda: os.getenv("KIS_APP_KEY", "")
    )
    app_secret: str = field(
        default_factory=lambda: os.getenv("KIS_APP_SECRET", "")
    )
    account_number: str = field(
        default_factory=lambda: os.getenv("KIS_ACCOUNT_NUMBER", "")
            or os.getenv("KIS_ACCOUNT", "")
    )

    # Paper trading flag — KIS_IS_PAPER_TRADING=True required for mock system / 모의투자 여부 — 환경변수 KIS_IS_PAPER_TRADING=True 필수 (모의투자 시스템)
    is_paper_trading: bool = field(
        default_factory=lambda: os.getenv("KIS_IS_PAPER_TRADING", "True").strip().lower()
        in ("true", "1", "yes", "on")
    )

    # API base URLs / API 기본 URL
    base_url_paper: str = "https://openapivts.koreainvestment.com:29443"
    base_url_real: str = "https://openapi.koreainvestment.com:9443"

    @property
    def base_url(self) -> str:
        """Return paper or live API base URL / 모의·실전 API 기본 URL 반환"""
        return self.base_url_paper if self.is_paper_trading else self.base_url_real


# ============================================================
# 7. Master config (aggregates all sections) / 전체 설정을 하나로 묶는 마스터 설정 클래스
# ============================================================
@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    feature: FeatureConfig = field(default_factory=FeatureConfig)
    scoring: ScoringConfig = field(default_factory=ScoringConfig)
    strategy: StrategyConfig = field(default_factory=StrategyConfig)
    portfolio: PortfolioConfig = field(default_factory=PortfolioConfig)
    notification: NotificationConfig = field(default_factory=NotificationConfig)
    broker: BrokerConfig = field(default_factory=BrokerConfig)

    def summary(self):
        """Print a summary of current settings / 현재 설정 요약 출력"""
        print("=" * 60)
        print("  퀀트 트레이딩 시스템 설정 요약")
        print("=" * 60)
        print(f"  백테스트 기간  : {self.data.start_date} ~ {self.data.end_date}")
        print(f"  유니버스       : {self.data.universe}")
        print(f"  초기 자본      : {self.portfolio.initial_capital:,.0f} 원")
        print(f"  최대 보유 종목 : {self.portfolio.max_positions} 개")
        print(f"  목표 수익률    : {self.strategy.take_profit*100:.0f}%")
        print(f"  손절선         : {self.strategy.stop_loss*100:.0f}%")
        print(f"  수수료+세금    : {(self.portfolio.commission + self.portfolio.tax)*100:.3f}%")
        print(f"  텔레그램 알림  : {'ON' if self.notification.enable_telegram else 'OFF'}")
        print(f"  모의 투자 모드 : {'ON' if self.broker.is_paper_trading else 'OFF (실전!)'}")
        print("=" * 60)


# Default config instance (imported by other modules) / 기본 설정 인스턴스 (다른 파일에서 import해서 사용)
config = Config()
