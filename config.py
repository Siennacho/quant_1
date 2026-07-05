"""
config.py - 전략 및 시스템 설정 파일

모든 파라미터를 한 곳에서 관리합니다.
전략을 바꾸고 싶을 때 이 파일만 수정하면 됩니다.
"""

import os
from dataclasses import dataclass, field
from typing import List
from dotenv import load_dotenv

# .env 파일에서 민감한 정보 불러오기 (API 키 등)
load_dotenv()


# ============================================================
# 1. 데이터 수집 설정
# ============================================================
@dataclass
class DataConfig:
    # 백테스트 기간 설정
    start_date: str = "2021-01-01"   # 시작일
    end_date: str = "2024-12-31"     # 종료일

    # 유니버스: 어떤 주식들을 분석 대상으로 삼을지
    # "KOSPI200" → 코스피 200 종목만
    # "KOSPI"    → 코스피 전체
    # "ALL"      → 코스피 + 코스닥 전체 (느림)
    universe: str = "KOSPI200"

    # 최소 시가총액 (억 원 단위) - 너무 작은 종목 제외
    min_market_cap: int = 3000       # 3,000억 원 이상

    # 최소 일평균 거래대금 (억 원) - 유동성 확보
    min_avg_volume_value: int = 50   # 50억 원 이상

    # 데이터 캐시 디렉토리
    cache_dir: str = "data/cache"

    # 실데이터 v1 vs v2 비교 기본 기간
    real_compare_start: str = "2020-01-01"
    real_compare_end: str = "2024-12-31"


# ============================================================
# 2. 특징(Feature) 생성 설정
# ============================================================
@dataclass
class FeatureConfig:
    # 이동평균 기간 설정
    ma_periods: List[int] = field(default_factory=lambda: [5, 20, 60, 120])

    # 변동성 계산 기간 (영업일 기준)
    volatility_window: int = 20      # 20일 변동성

    # 모멘텀 수익률 계산 기간
    momentum_window: int = 60        # 3개월 모멘텀

    # RSI 계산 기간
    rsi_period: int = 14

    # 최대낙폭(MDD) 계산 윈도우
    mdd_window: int = 60

    # 거래량 이동평균 기간
    volume_ma_period: int = 20


# ============================================================
# 3. 종목 스코어링 설정
# ============================================================
@dataclass
class ScoringConfig:
    # 각 점수 항목의 가중치 (합계 = 1.0)
    weight_trend: float = 0.30      # 추세 점수 가중치
    weight_stability: float = 0.25  # 안정성 점수 가중치
    weight_momentum: float = 0.25   # 모멘텀 점수 가중치
    weight_volume: float = 0.20     # 거래량 점수 가중치

    # 상위 N개 종목만 매수 후보로 선택
    top_n_stocks: int = 20

    # 필터: 변동성이 이 값보다 크면 제외 (연 환산 기준)
    max_volatility: float = 0.50    # 연 50% 이상 변동성 종목 제외

    # 필터: RSI 과매수 구간에서는 매수 안 함
    rsi_overbought: float = 75.0

    # 필터: RSI 과매도 구간 (이 값 이하면 매수 고려)
    rsi_oversold: float = 30.0

    # 섹터 분산: 동일 섹터 최대 보유 종목 수
    max_sector_positions: int = 2


# ============================================================
# 4. 매수/매도 전략 설정
# ============================================================
@dataclass
class StrategyConfig:
    # ── 매수 조건 ──────────────────────────────────
    # 현재가가 MA20보다 위에 있어야 함
    require_above_ma20: bool = True

    # MA20이 MA60보다 위에 있어야 함 (정배열)
    require_golden_cross: bool = True

    # 최소 모멘텀 점수 (0~100 사이, 이 값 이상이어야 매수)
    min_momentum_score: float = 60.0

    # 거래량 확인: 현재 거래량이 20일 평균의 N배 이상
    volume_increase_ratio: float = 1.2

    # ── 매도 조건 ──────────────────────────────────
    # 목표 수익률 (익절)
    take_profit: float = 0.10       # +10% 도달 시 매도

    # 손절 수익률
    stop_loss: float = -0.03        # -3% 도달 시 손절

    # 추세 붕괴 시 매도: 현재가가 MA20 아래로 내려가면 매도
    sell_on_trend_break: bool = True

    # 최대 보유 기간 (영업일)
    max_hold_days: int = 60         # 60일 이상 보유 중이면 강제 매도 고려

    # ── 시장 전체 필터 ─────────────────────────────
    # KOSPI 지수가 MA20 아래면 신규 매수 금지
    use_market_filter: bool = True

    # KOSPI 가 N일 연속 하락 시 신규 매수 금지
    market_down_days_limit: int = 5


# ============================================================
# 5. 포트폴리오 / 리스크 관리 설정
# ============================================================
@dataclass
class PortfolioConfig:
    # 초기 자본 (원)
    initial_capital: float = 10_000_000  # 1,000만 원

    # 최대 보유 종목 수
    max_positions: int = 5

    # 종목당 최대 투자 비중 (전체 자본 대비)
    max_position_size: float = 0.20     # 한 종목에 최대 20%

    # 슬리피지 (체결 시 발생하는 손실 추정) - 매수/매도 각각
    slippage: float = 0.001             # 0.1%

    # 저유동 종목 추가 슬리피지 (일평균 거래대금 50억 미만)
    low_liquidity_slippage: float = 0.002  # 0.2%

    # 저유동 판단 기준: 일평균 거래대금 (원)
    low_liquidity_threshold_won: float = 5_000_000_000  # 50억

    # 수수료 (증권사 수수료)
    commission: float = 0.00015         # 0.015% (온라인 기준)

    # 증권거래세 (매도 시 부과)
    tax: float = 0.002                  # 0.2% (코스피 기준 2024년)

    # 체결 방식: signal_day 종가 신호 → next_day Open 체결
    execution_on_next_day: bool = True
    execution_price_field: str = "Open"   # Open | Close

    # 시장 급락 시 전체 현금화 기준
    # KOSPI가 N% 이상 단기 하락하면 전 포지션 청산
    market_crash_threshold: float = -0.05  # -5%


# ============================================================
# 6. 알림 / API 설정 (환경변수에서 읽어옴)
# ============================================================
@dataclass
class NotificationConfig:
    # 텔레그램 설정 (.env 파일에 저장 권장)
    telegram_token: str = field(
        default_factory=lambda: os.getenv("TELEGRAM_BOT_TOKEN", "")
    )
    telegram_chat_id: str = field(
        default_factory=lambda: os.getenv("TELEGRAM_CHAT_ID", "")
    )

    # 알림 발송 여부
    enable_telegram: bool = False   # True로 바꾸면 실제 알림 발송


@dataclass
class BrokerConfig:
    # 한국투자증권 Open API 설정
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

    # 모의투자 여부 — 환경변수 KIS_IS_PAPER_TRADING=True 필수 (paper 시스템)
    is_paper_trading: bool = field(
        default_factory=lambda: os.getenv("KIS_IS_PAPER_TRADING", "True").strip().lower()
        in ("true", "1", "yes", "on")
    )

    # API 기본 URL
    base_url_paper: str = "https://openapivts.koreainvestment.com:29443"
    base_url_real: str = "https://openapi.koreainvestment.com:9443"

    @property
    def base_url(self) -> str:
        return self.base_url_paper if self.is_paper_trading else self.base_url_real


# ============================================================
# 7. 전체 설정을 하나로 묶는 마스터 설정 클래스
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
        """현재 설정 요약 출력"""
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


# 기본 설정 인스턴스 (다른 파일에서 import해서 사용)
config = Config()
