"""
main.py - Main entry point / 메인 실행 파일

Single entry point for the entire system.
이 파일 하나로 전체 시스템을 제어합니다.

[Usage / 실행 방법]
  1. Backtest / 백테스트:
     python main.py --mode backtest

  2. Live signal scan (dry-run, no orders) / 실시간 신호 스캔 (모의):
     python main.py --mode live --dry-run

  3. Paper trading (KIS mock) / 모의투자:
     python main.py --mode paper --once

[Environment / 환경 설정]
  Create `.env` with:
  .env 파일을 생성하고 아래 내용 입력:
  TELEGRAM_BOT_TOKEN=your_token
  TELEGRAM_CHAT_ID=your_chat_id
  KIS_APP_KEY=your_app_key
  KIS_APP_SECRET=your_app_secret
  KIS_ACCOUNT=your_account_8_digits
"""

import argparse
import logging
import sys
import os
from datetime import datetime

# ── Logging setup / 로깅 설정 ──────────────────────────────────────────────
os.makedirs("logs", exist_ok=True)
os.makedirs("results", exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(
            f"logs/quant_{datetime.now().strftime('%Y%m%d')}.log",
            encoding="utf-8",
        ),
    ],
)
logger = logging.getLogger("main")


def run_backtest(cfg=None):
    """
    Run the full backtest pipeline / 백테스트 전체 파이프라인 실행

    Steps / 순서:
      1. Data collection / 데이터 수집
      2. Feature engineering / 특징 생성
      3. Backtest engine / 백테스트 엔진 실행
      4. Performance report / 성과 분석 출력
      5. Visualization charts / 시각화 차트 생성

    Args / 인자:
        cfg: Config instance; uses default if None / Config 인스턴스; None이면 기본값 사용
    """
    from config import Config
    from data_collector import DataCollector
    from feature_engineering import FeatureEngineer
    from backtest import BacktestEngine
    from visualization import BacktestVisualizer

    cfg = cfg or Config()
    cfg.summary()

    print("\n" + "=" * 60)
    print("  백테스트 시작")
    print("=" * 60)

    # ── Step 1: Data collection / 1단계: 데이터 수집 ──────────────────────────────
    print("\n[1/4] 데이터 수집 중...")
    collector = DataCollector(cfg)

    # Collect universe data / 유니버스 데이터 수집
    universe_data = collector.get_universe_data(
        start_date=cfg.data.start_date,
        end_date=cfg.data.end_date,
        market=cfg.data.universe,
    )

    if not universe_data:
        print("  ❌ 데이터 수집 실패. pykrx가 설치되었는지 확인하세요.")
        print("     pip install pykrx")
        return None

    # Apply liquidity filter / 유동성 필터 적용
    universe_data = collector.filter_by_liquidity(universe_data)
    print(f"  ✅ {len(universe_data)}개 종목 데이터 수집 완료")

    # KOSPI index data / KOSPI 지수 데이터
    market_data = collector.get_index_data(
        index_ticker="1001",
        start_date=cfg.data.start_date,
        end_date=cfg.data.end_date,
    )
    print(f"  ✅ KOSPI 지수 데이터 수집 완료")

    # ── Step 2: Features (handled inside BacktestEngine) / 2단계: 특징 생성 (BacktestEngine 내부에서 처리) ──
    print("\n[2/4] 백테스트 엔진 초기화 및 특징 생성 중...")

    # ── Step 3: Run backtest / 3단계: 백테스트 실행 ──────────────────────────────
    engine = BacktestEngine(universe_data, market_data, cfg)
    result = engine.run()
    print("\n[3/4] 백테스트 완료!")

    # ── Step 4: Print performance / 4단계: 성과 출력 ─────────────────────────────────
    print("\n[4/4] 성과 분석:")
    print(result.summary())
    result.print_trade_history(20)

    # Save results / 결과 저장
    if not result.portfolio_df.empty:
        result.portfolio_df.to_csv("results/portfolio_history.csv")
    if not result.trades_df.empty:
        result.trades_df.to_csv("results/trade_history.csv", index=False)
    print("\n  거래 내역 저장: results/trade_history.csv")
    print("  포트폴리오 이력 저장: results/portfolio_history.csv")

    # ── Step 5: Visualization / 5단계: 시각화 ─────────────────────────────────────
    print("\n[5/4] 시각화 차트 생성 중...")
    viz = BacktestVisualizer(result)
    viz.plot_all(engine.featured_data)

    return result


def run_paper(once: bool = False, cfg=None):
    """
    Run KIS paper-trading scheduler / 한국투자증권 모의투자(Paper Trading) 스케줄러 실행.

    [Education/research only — not live trading / 교육/연구 목적 — 실거래 아님]
    Requires KIS_IS_PAPER_TRADING=True / KIS_IS_PAPER_TRADING=True 환경변수가 필수입니다.

    Args / 인자:
        once: If True, run one scan then exit (for testing) / True면 1회 스캔 후 종료 (테스트용)
        cfg: Config instance; uses default if None / Config 인스턴스; None이면 기본값 사용
    """
    from config import Config
    from live.scheduler import PaperTradingScheduler

    cfg = cfg or Config()
    print("\n" + "!" * 60)
    print("  PAPER TRADING 모드 (모의투자 전용)")
    print("  본 시스템은 투자 추천·수익 보장 목적이 아닙니다.")
    print("  execution/logging/monitoring 검증용입니다.")
    print("!" * 60 + "\n")
    cfg.summary()

    scheduler = PaperTradingScheduler(once=once, app_cfg=cfg)
    scheduler.run()


def run_live(dry_run: bool = True, cfg=None):
    """
    Run live signal scan and optional auto-trading / 실시간 신호 스캔 및 자동 매매 실행

    Args / 인자:
        dry_run: If True, signals only (print/Telegram), no orders / True면 신호만 출력/텔레그램 알림, 실제 주문 없음
        cfg: Config instance; uses default if None / Config 인스턴스; None이면 기본값 사용
    """
    from config import Config
    from data_collector import DataCollector
    from feature_engineering import FeatureEngineer
    from broker import KISBroker
    from notifier import TelegramNotifier

    cfg = cfg or Config()
    cfg.summary()

    mode_text = "모의 신호 스캔 (dry_run)" if dry_run else "⚠️ 실전 자동 매매"
    print(f"\n실시간 모드: {mode_text}")

    if not dry_run:
        confirm = input("\n실전 투자를 시작합니다. 정말 계속하시겠습니까? (yes 입력): ")
        if confirm.lower() != "yes":
            print("취소되었습니다.")
            return

    collector = DataCollector(cfg)
    fe = FeatureEngineer(cfg)
    broker = KISBroker(cfg)
    notifier = TelegramNotifier(cfg)

    # Authenticate with broker API / 브로커 API 인증
    if not dry_run:
        if not broker.authenticate():
            print("API 인증 실패. .env 파일의 API 키를 확인하세요.")
            return

    # Collect last 1 year of data / 최근 1년 데이터 수집
    from datetime import timedelta
    end_date = datetime.now().strftime("%Y-%m-%d")
    start_date = (datetime.now() - timedelta(days=365)).strftime("%Y-%m-%d")

    print(f"\n데이터 수집 중: {start_date} ~ {end_date}")
    universe_data = collector.get_universe_data(
        start_date=start_date,
        end_date=end_date,
        market=cfg.data.universe,
    )

    if not universe_data:
        print("데이터 수집 실패")
        return

    universe_data = collector.filter_by_liquidity(universe_data)
    print(f"{len(universe_data)}개 종목 데이터 준비 완료")

    # Build features / 특징 생성
    featured_data = fe.process_universe(universe_data)

    # KOSPI index / KOSPI 데이터
    market_data = collector.get_index_data(
        index_ticker="1001", start_date=start_date, end_date=end_date
    )

    # Run daily scan / 스캔 실행
    broker.run_daily_scan(
        universe_data=universe_data,
        featured_data=featured_data,
        market_data=market_data,
        dry_run=dry_run,
    )

    # Send daily report / 일별 리포트 발송
    balance = broker.get_balance() if not dry_run else {"cash": 0, "total": 0, "positions": []}
    notifier.send_daily_report(
        total_value=balance.get("total", 0),
        daily_return=0,
        positions=balance.get("positions", []),
        portfolio_return=0,
    )


def run_demo():
    """
    Demo the full pipeline with synthetic data (no pykrx required) /
    실제 데이터 없이 가상 데이터로 전체 파이프라인을 시연합니다 (pykrx 불필요).
    """
    import numpy as np
    import pandas as pd
    from config import Config
    from feature_engineering import FeatureEngineer
    from backtest import BacktestEngine
    from visualization import BacktestVisualizer
    from scoring import StockScorer

    print("=" * 60)
    print("  데모 모드 실행 (가상 데이터)")
    print("  실제 데이터 사용 시: python main.py --mode backtest")
    print("=" * 60)

    cfg = Config()
    cfg.summary()

    # ── Generate synthetic data / 가상 데이터 생성 ──────────────────────────────────
    np.random.seed(42)
    n_days = 800   # ~3 years of business days / 약 3년치 영업일
    n_stocks = 30  # 30 tickers / 30개 종목
    dates = pd.date_range("2022-01-03", periods=n_days, freq="B")

    fe = FeatureEngineer(cfg)
    universe_data = {}

    stock_params = [
        # (trend, volatility, label) / (추세, 변동성, 이름)
        (0.0006, 0.010, "강상승주"),   # ~+15% annual, low vol / 연 +15% 수익, 낮은 변동성
        (0.0004, 0.012, "중상승주"),
        (0.0002, 0.015, "약상승주"),
        (0.0000, 0.013, "횡보주"),
        (-0.0003, 0.018, "하락주"),
    ]

    for i in range(n_stocks):
        param = stock_params[i % len(stock_params)]
        trend, vol, _ = param
        ticker = f"A{i+1:05d}"

        # Price series: random walk + drift / 가격 시계열 생성 (랜덤워크 + 추세)
        returns = trend + np.random.randn(n_days) * vol
        price = 30000 * np.exp(np.cumsum(returns))

        # Occasional spike/crash events (theme-stock simulation) / 가끔 급등/급락 이벤트 추가 (테마주 시뮬레이션)
        events = np.random.randint(0, n_days, size=3)
        for ev in events:
            price[ev:] *= (1 + np.random.randn() * 0.05)

        df = pd.DataFrame({
            "Open": price * (1 + np.random.randn(n_days) * 0.003),
            "High": price * (1 + np.abs(np.random.randn(n_days)) * 0.008),
            "Low":  price * (1 - np.abs(np.random.randn(n_days)) * 0.008),
            "Close": price,
            "Volume": np.random.randint(200000, 2000000, n_days) * (1 + i % 3),
            "TurnoverValue": price * np.random.randint(200000, 2000000, n_days),
        }, index=dates)
        universe_data[ticker] = df

    # Simulated KOSPI index / KOSPI 지수 시뮬레이션
    kospi_returns = 0.0003 + np.random.randn(n_days) * 0.008
    kospi_price = 2500 * np.exp(np.cumsum(kospi_returns))
    market_data = pd.DataFrame({
        "Open": kospi_price * 0.998,
        "High": kospi_price * 1.005,
        "Low":  kospi_price * 0.995,
        "Close": kospi_price,
        "Volume": np.zeros(n_days),
    }, index=dates)

    print(f"\n가상 데이터 생성 완료: {n_stocks}개 종목, {n_days}일")

    # ── Run backtest / 백테스트 실행 ────────────────────────────────────
    print("\n백테스트 실행 중...")
    engine = BacktestEngine(universe_data, market_data, cfg)
    result = engine.run()

    # ── Print results / 결과 출력 ─────────────────────────────────────────
    print(result.summary())
    result.print_trade_history(15)

    # ── Score distribution (last day) / 스코어 분포 출력 (마지막 날 기준) ─────────────────
    scorer = StockScorer(cfg)
    score_df = scorer.score_all(engine.featured_data)
    if not score_df.empty:
        print("\n종합 점수 상위 10개 종목:")
        top10 = score_df.nlargest(10, "total_score")
        print(top10[["trend_score", "stability_score", "momentum_score",
                      "volume_score", "total_score"]].to_string())

    # ── Save results / 결과 저장 ─────────────────────────────────────────
    if not result.portfolio_df.empty:
        result.portfolio_df.to_csv("results/demo_portfolio_history.csv")
    if not result.trades_df.empty:
        result.trades_df.to_csv("results/demo_trade_history.csv", index=False)

    # ── Visualization / 시각화 ────────────────────────────────────────────
    print("\n시각화 차트 생성 중...")
    viz = BacktestVisualizer(result)
    viz.plot_all(engine.featured_data)

    return result


# ──────────────────────────────────────────────────────────────
# Command-line interface / 커맨드라인 인터페이스
# ──────────────────────────────────────────────────────────────
def parse_args():
    """Parse command-line arguments / 커맨드라인 인자 파싱"""
    parser = argparse.ArgumentParser(
        description="한국 주식 퀀트 트레이딩 시스템",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
실행 예시:
  python main.py --mode demo      # 가상 데이터로 데모 실행
  python main.py --mode backtest  # 실제 데이터로 백테스트
  python main.py --mode live --dry-run  # 실시간 신호 스캔 (레거시)
  python main.py --mode paper           # KIS 모의투자 paper trading
  python main.py --mode paper --once    # 1회 스캔 테스트
        """,
    )

    parser.add_argument(
        "--mode",
        choices=["demo", "backtest", "live", "paper"],
        default="demo",
        help="실행 모드 (기본값: demo)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=True,
        help="실제 주문 없이 신호만 출력 (live 모드에서 사용)",
    )
    parser.add_argument(
        "--start",
        type=str,
        default=None,
        help="백테스트 시작일 (예: 2022-01-01)",
    )
    parser.add_argument(
        "--end",
        type=str,
        default=None,
        help="백테스트 종료일 (예: 2024-12-31)",
    )
    parser.add_argument(
        "--universe",
        choices=["KOSPI200", "KOSPI", "KOSDAQ", "ALL"],
        default=None,
        help="종목 유니버스",
    )

    parser.add_argument(
        "--once",
        action="store_true",
        help="paper 모드에서 1회 스캔 후 종료",
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    # CLI overrides for config / 설정 오버라이드
    from config import Config
    cfg = Config()
    if args.start:
        cfg.data.start_date = args.start
    if args.end:
        cfg.data.end_date = args.end
    if args.universe:
        cfg.data.universe = args.universe

    print(f"\n{'='*60}")
    print(f"  퀀트 트레이딩 시스템 v1.0")
    print(f"  실행 모드: {args.mode.upper()}")
    print(f"  실행 시각: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*60}\n")

    try:
        if args.mode == "demo":
            result = run_demo()

        elif args.mode == "backtest":
            result = run_backtest(cfg)

        elif args.mode == "live":
            run_live(dry_run=args.dry_run, cfg=cfg)

        elif args.mode == "paper":
            run_paper(once=args.once, cfg=cfg)

    except KeyboardInterrupt:
        print("\n\n사용자에 의해 중단되었습니다.")
        sys.exit(0)
    except Exception as e:
        logger.exception(f"오류 발생: {e}")
        print(f"\n❌ 오류: {e}")
        print("logs/ 폴더에서 상세 로그를 확인하세요.")
        sys.exit(1)
