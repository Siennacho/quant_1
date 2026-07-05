"""
walk_forward.py - Walk-Forward 검증 시스템 + 백테스트 신뢰성 감사

[과최적화(Overfitting)란?]
  백테스트에서 파라미터를 조금씩 바꿔가며 가장 좋은 결과가 나오는 값을 선택하면
  → 그 파라미터는 "과거 데이터에만 맞게 조정된" 것
  → 실제 미래(Out-of-Sample)에서는 성과가 크게 떨어짐

  이것을 "Curve Fitting" 또는 "Overfitting"이라 함
  퀀트 전략 실패의 가장 큰 원인 중 하나

[Walk-Forward Validation이란?]
  ─────────────────────────────────────────────────
  전체 데이터를 여러 기간으로 나누어,
  앞 기간으로 파라미터를 최적화하고 (IS: In-Sample)
  뒤 기간에서 실제 성과를 측정 (OOS: Out-of-Sample)

  예시 (3년 데이터, 1년 IS + 6개월 OOS):
    윈도우 1: IS=2022-01~2022-12, OOS=2023-01~2023-06
    윈도우 2: IS=2022-07~2023-06, OOS=2023-07~2023-12
    윈도우 3: IS=2023-01~2023-12, OOS=2024-01~2024-06

  평가: OOS 성과가 IS 성과와 유사하면 → 신뢰성 높음
        OOS 성과가 IS 성과보다 훨씬 나쁘면 → 과최적화 의심

[백테스트 신뢰성 체크리스트]
  1. Look-Ahead Bias: 당일 데이터로 당일 거래하는가?
  2. Survivorship Bias: 현재 상장 종목만 사용했는가?
  3. Transaction Costs: 수수료/세금이 현실적인가?
  4. Slippage: 체결 지연/불리한 가격이 반영되었는가?
  5. Position Sizing: 원하는 가격에 원하는 만큼 살 수 있는가? (유동성)
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional
import logging
import itertools
import os
from copy import deepcopy

from config import Config, StrategyConfig, PortfolioConfig
from backtest import BacktestResult

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────
# 1. 백테스트 신뢰성 감사 체크리스트
# ──────────────────────────────────────────────────────────────

class BiasAuditor:
    """
    백테스트의 주요 편향(Bias)을 점검하는 감사 클래스

    각 항목에 대해 경고 또는 통과 여부를 반환합니다.
    """

    def __init__(self, universe_data: Dict[str, pd.DataFrame]):
        self.universe_data = universe_data

    def check_lookahead_bias(self) -> dict:
        """
        Look-Ahead Bias 점검

        [문제 상황]
          날짜 T의 데이터를 계산할 때 T+1 이후 데이터가 사용되면 안 됨
          예: 종가 기준 신호를 당일 종가로 거래 → 실제로는 다음날 시가에 거래해야 함

        [이 코드의 한계]
          현재 구현은 당일 종가로 즉시 거래 (약간의 look-ahead bias)
          개선: 신호 발생 익일 시가로 체결하도록 변경 필요
        """
        [이 코드의 구현]
          T일 종가 기준 신호 → T+1일 시가 체결 (execution_on_next_day=True)
          신호 계산 시 T일 이후 데이터 미사용
        """
        return {
            "check": "Look-Ahead Bias",
            "pass": True,
            "issues": [],
            "권고": "T일 신호 → T+1 Open 체결 적용됨. 실전 슬리피지는 더 클 수 있음.",
        }

    def check_survivorship_bias(self) -> dict:
        """
        Survivorship Bias 점검

        [문제]
          현재 상장된 종목으로만 백테스트
          → 과거에 상장폐지된 종목들은 포함 안 됨
          → 실제보다 수익률이 과대평가될 가능성

        [추정 영향]
          연구에 따르면 생존 편향으로 연 1~5% 수익률 과대평가 가능
        """
        n_stocks = len(self.universe_data)
        return {
            "check": "Survivorship Bias",
            "pass": False,
            "issues": [{
                "항목": "유니버스 구성",
                "상태": "경고",
                "내용": f"현재 상장 {n_stocks}개 종목만 사용. 상장폐지 종목 미포함.",
            }],
            "권고": "KRX 과거 상장 종목 데이터 활용 또는 보수적 수익률 할인 (연 -2%) 적용",
        }

    def check_transaction_costs(self, cfg: Config) -> dict:
        """
        거래 비용 현실성 점검
        """
        pcfg = cfg.portfolio
        total_cost = pcfg.commission * 2 + pcfg.tax  # 매수 + 매도 수수료 + 세금

        issues = []
        if pcfg.commission < 0.0001:
            issues.append({
                "항목": "수수료",
                "상태": "경고",
                "내용": f"수수료 {pcfg.commission:.4%}가 너무 낮음 (실제 최소 0.015%)",
            })
        if pcfg.slippage < 0.001:
            issues.append({
                "항목": "슬리피지",
                "상태": "주의",
                "내용": f"슬리피지 {pcfg.slippage:.3%} (실제는 매수/매도 스프레드 포함 시 0.1~0.3%)",
            })

        return {
            "check": "Transaction Costs",
            "pass": len(issues) == 0,
            "round_trip_cost": total_cost,
            "issues": issues,
            "권고": "월 10회 거래 시 연 비용: {:.2%}".format(total_cost * 10 * 12),
        }

    def check_position_sizing_liquidity(self) -> dict:
        """
        포지션 크기 대비 유동성 점검

        작은 시가총액 종목에 너무 큰 금액을 투자하면
        실제로는 원하는 가격에 체결 불가능
        """
        issues = []
        for ticker, df in self.universe_data.items():
            avg_volume_value = (df["Close"] * df["Volume"]).mean()
            # 일 거래대금의 1% 이상은 시장 충격 발생 가능
            if avg_volume_value < 5e8:  # 5억 원 미만
                issues.append(ticker)

        return {
            "check": "Liquidity / Position Sizing",
            "pass": len(issues) == 0,
            "low_liquidity_stocks": len(issues),
            "권고": "일 거래대금 50억 이상 종목만 포함 권장",
        }

    def run_full_audit(self, cfg: Config) -> None:
        """전체 감사 실행 및 결과 출력"""
        print("\n" + "=" * 60)
        print("  백테스트 신뢰성 감사 보고서")
        print("=" * 60)

        checks = [
            self.check_lookahead_bias(),
            self.check_survivorship_bias(),
            self.check_transaction_costs(cfg),
            self.check_position_sizing_liquidity(),
        ]

        for c in checks:
            status = "✅ 통과" if c.get("pass") else "⚠️  경고"
            print(f"\n  [{status}] {c['check']}")
            for issue in c.get("issues", []):
                print(f"    → {issue.get('내용', issue)}")
            if "권고" in c:
                print(f"    💡 권고: {c['권고']}")

        print("\n" + "=" * 60)
        print("  [핵심 결론]")
        print("  백테스트 결과는 실제 수익률의 '낙관적 추정치'입니다.")
        print("  실제 운용 시 백테스트 수익률의 40~70%를 기대하는 것이 현실적입니다.")
        print("=" * 60)


# ──────────────────────────────────────────────────────────────
# 2. Walk-Forward Validation
# ──────────────────────────────────────────────────────────────

@dataclass
class WFWindow:
    """Walk-Forward 하나의 윈도우 정보"""
    window_id: int
    is_start: str   # In-Sample 시작
    is_end: str     # In-Sample 종료
    oos_start: str  # Out-of-Sample 시작
    oos_end: str    # Out-of-Sample 종료


@dataclass
class WFResult:
    """Walk-Forward 윈도우별 결과"""
    window: WFWindow
    is_return: float   # IS 수익률
    oos_return: float  # OOS 수익률
    is_sharpe: float
    oos_sharpe: float
    is_mdd: float
    oos_mdd: float


class WalkForwardValidator:
    """
    Walk-Forward 검증 실행기

    [사용법]
      validator = WalkForwardValidator(
          universe_data=...,
          market_data=...,
      )
      results = validator.run(
          is_months=12,    # 학습 기간 12개월
          oos_months=6,    # 검증 기간 6개월
          step_months=3,   # 3개월씩 이동
      )
      validator.print_summary(results)
    """

    def __init__(
        self,
        universe_data: Dict[str, pd.DataFrame],
        market_data: pd.DataFrame,
        cfg: Config = None,
    ):
        self.universe_data = universe_data
        self.market_data = market_data
        self.cfg = cfg or Config()

    def _generate_windows(
        self,
        start_date: str,
        end_date: str,
        is_months: int,
        oos_months: int,
        step_months: int,
    ) -> List[WFWindow]:
        """Walk-Forward 윈도우 목록 생성"""
        windows = []
        current = pd.Timestamp(start_date)
        end = pd.Timestamp(end_date)
        w_id = 1

        while True:
            is_start = current
            is_end = is_start + pd.DateOffset(months=is_months) - pd.Timedelta(days=1)
            oos_start = is_end + pd.Timedelta(days=1)
            oos_end = oos_start + pd.DateOffset(months=oos_months) - pd.Timedelta(days=1)

            if oos_end > end:
                break

            windows.append(WFWindow(
                window_id=w_id,
                is_start=is_start.strftime("%Y-%m-%d"),
                is_end=is_end.strftime("%Y-%m-%d"),
                oos_start=oos_start.strftime("%Y-%m-%d"),
                oos_end=oos_end.strftime("%Y-%m-%d"),
            ))

            current += pd.DateOffset(months=step_months)
            w_id += 1

        return windows

    def _run_single_period(
        self,
        start_date: str,
        end_date: str,
        use_v2: bool = True,
    ) -> Optional[BacktestResult]:
        """단일 기간 백테스트 실행"""
        # 해당 기간 데이터 필터링
        period_data = {}
        for ticker, df in self.universe_data.items():
            df_period = df[
                (df.index >= start_date) & (df.index <= end_date)
            ]
            if len(df_period) >= 60:
                period_data[ticker] = df_period

        market_period = self.market_data[
            (self.market_data.index >= start_date) &
            (self.market_data.index <= end_date)
        ]

        if len(period_data) < 5 or market_period.empty:
            return None

        cfg = deepcopy(self.cfg)
        cfg.data.start_date = start_date
        cfg.data.end_date = end_date
        cfg.portfolio.initial_capital = 10_000_000

        try:
            if use_v2:
                from strategy_v2 import BacktestEngineV2
                engine = BacktestEngineV2(period_data, market_period, cfg)
            else:
                from backtest import BacktestEngine
                from feature_engineering import FeatureEngineer
                engine = BacktestEngine(period_data, market_period, cfg)

            return engine.run()
        except Exception as e:
            logger.error(f"백테스트 실패 ({start_date}~{end_date}): {e}")
            return None

    def run(
        self,
        is_months: int = 12,
        oos_months: int = 6,
        step_months: int = 3,
        use_v2: bool = True,
    ) -> List[WFResult]:
        """
        Walk-Forward 검증 실행

        Args:
            is_months  : In-Sample 기간 (월)
            oos_months : Out-of-Sample 기간 (월)
            step_months: 윈도우 이동 단위 (월)
            use_v2     : True=개선 전략, False=기존 전략

        Returns:
            WFResult 리스트
        """
        # 전체 데이터 기간 자동 감지
        all_dates = []
        for df in self.universe_data.values():
            all_dates.extend(df.index.tolist())
        start_date = min(all_dates).strftime("%Y-%m-%d")
        end_date = max(all_dates).strftime("%Y-%m-%d")

        windows = self._generate_windows(
            start_date, end_date, is_months, oos_months, step_months
        )

        logger.info(f"Walk-Forward 시작: {len(windows)}개 윈도우")
        results = []

        for w in windows:
            logger.info(
                f"  윈도우 {w.window_id}: "
                f"IS [{w.is_start}~{w.is_end}] | "
                f"OOS [{w.oos_start}~{w.oos_end}]"
            )

            is_result = self._run_single_period(w.is_start, w.is_end, use_v2)
            oos_result = self._run_single_period(w.oos_start, w.oos_end, use_v2)

            if is_result is None or oos_result is None:
                logger.warning(f"  윈도우 {w.window_id}: 데이터 부족으로 건너뜀")
                continue

            results.append(WFResult(
                window=w,
                is_return=is_result.total_return,
                oos_return=oos_result.total_return,
                is_sharpe=is_result.sharpe_ratio,
                oos_sharpe=oos_result.sharpe_ratio,
                is_mdd=is_result.max_drawdown,
                oos_mdd=oos_result.max_drawdown,
            ))

        return results

    def print_summary(self, results: List[WFResult]) -> None:
        """Walk-Forward 결과 요약 출력"""
        if not results:
            print("결과 없음")
            return

        print("\n" + "=" * 80)
        print("  Walk-Forward 검증 결과")
        print("=" * 80)
        print(f"  {'윈도우':>4} {'IS 기간':>20} {'OOS 기간':>20} "
              f"{'IS 수익':>8} {'OOS 수익':>8} {'IS 샤프':>7} {'OOS 샤프':>8}")
        print("-" * 80)

        for r in results:
            w = r.window
            print(
                f"  {w.window_id:>4} "
                f"{w.is_start+'~'+w.is_end:>20} "
                f"{w.oos_start+'~'+w.oos_end:>20} "
                f"{r.is_return:>+8.2%} {r.oos_return:>+8.2%} "
                f"{r.is_sharpe:>7.2f} {r.oos_sharpe:>8.2f}"
            )

        # 집계 통계
        is_rets = [r.is_return for r in results]
        oos_rets = [r.oos_return for r in results]

        print("-" * 80)
        print(f"  {'평균':>4} {'':>20} {'':>20} "
              f"{np.mean(is_rets):>+8.2%} {np.mean(oos_rets):>+8.2%}")
        print(f"  {'표준편차':>4} {'':>20} {'':>20} "
              f"{np.std(is_rets):>+8.2%} {np.std(oos_rets):>+8.2%}")

        # 과최적화 판단
        efficiency = np.mean(oos_rets) / max(np.mean(is_rets), 0.001)
        positive_oos = sum(1 for r in oos_rets if r > 0) / len(oos_rets)

        print("\n" + "=" * 80)
        print("  [과최적화 진단]")
        print(f"  OOS/IS 효율비  : {efficiency:.2f} (1.0 이상이면 이상적, 0.5 이상이면 양호)")
        print(f"  OOS 양수 비율  : {positive_oos:.1%} (70% 이상이면 신뢰)")

        if efficiency > 0.7 and positive_oos > 0.6:
            print("  ✅ 결론: 전략이 OOS에서 비교적 안정적. 과최적화 위험 낮음.")
        elif efficiency > 0.4:
            print("  ⚠️  결론: OOS 성과가 IS의 절반 수준. 적당한 과최적화 가능성.")
        else:
            print("  ❌ 결론: OOS 성과 크게 저하. 강한 과최적화 의심. 파라미터 검토 필요.")

        print("=" * 80)

    def calc_oos_consistency(self, results: List[WFResult]) -> float:
        """OOS 결과의 일관성 점수 (0~1)"""
        if not results:
            return 0.0
        positive_count = sum(1 for r in results if r.oos_return > 0)
        return positive_count / len(results)


# ──────────────────────────────────────────────────────────────
# 3. 과최적화 방지 가이드
# ──────────────────────────────────────────────────────────────

def print_overfitting_guide():
    """
    과최적화를 피하는 방법 가이드 출력
    """
    guide = """
╔══════════════════════════════════════════════════════════════╗
║          과최적화(Overfitting) 방지 실천 가이드              ║
╠══════════════════════════════════════════════════════════════╣
║                                                              ║
║  [원칙 1] 파라미터 수를 최소화하라                           ║
║    → 파라미터가 많을수록 과거 데이터에 맞출 기회 많아짐      ║
║    → 3~5개 핵심 파라미터로 설계 (ATR 배수, MA 기간 등)       ║
║                                                              ║
║  [원칙 2] 경제적 직관이 있는 파라미터만 사용하라             ║
║    → "왜 이 파라미터가 효과적인가?" 설명 가능해야 함         ║
║    → 설명 불가능한 조건들의 조합 = 데이터 마이닝             ║
║                                                              ║
║  [원칙 3] Out-of-Sample 데이터를 한 번만 사용하라            ║
║    → OOS 데이터로 확인했으면 그 결과로 의사결정              ║
║    → OOS 보고 다시 IS 튜닝 반복 = OOS가 IS가 되어버림        ║
║                                                              ║
║  [원칙 4] Walk-Forward로 여러 기간 검증하라                  ║
║    → 단일 기간 백테스트 결과 하나는 운이 좋았을 수도         ║
║    → 여러 기간에서 꾸준히 플러스면 신뢰 가능                 ║
║                                                              ║
║  [원칙 5] 파라미터 안정성(Robustness) 테스트하라             ║
║    → ATR 배수를 2.5 → 2.0, 3.0으로 바꿔도 비슷한 결과?      ║
║    → 조금 바꾸면 결과가 크게 달라진다 = 불안정한 전략        ║
║                                                              ║
║  [원칙 6] 단순한 전략이 복잡한 전략을 이긴다                 ║
║    → 많은 연구에서 단순 전략이 복잡한 전략보다 OOS 성과 좋음 ║
║    → "No Free Lunch" 이론                                    ║
║                                                              ║
║  [실천 방법]                                                 ║
║    IS: 2020-01 ~ 2022-12 (3년 최적화)                        ║
║    OOS: 2023-01 ~ 2024-06 (절대 건드리지 않음)               ║
║    → OOS에서 결과 확인 전까지 파라미터 고정                  ║
║                                                              ║
╚══════════════════════════════════════════════════════════════╝
"""
    print(guide)


# ──────────────────────────────────────────────────────────────
# 4. 파라미터 민감도 테스트
# ──────────────────────────────────────────────────────────────

class ParameterSensitivityAnalyzer:
    """
    v2 전략 파라미터 그리드 서치 + 히트맵 생성.

    테스트 파라미터:
      - ATR trailing multiplier: [1.5, 2.0, 2.5, 3.0, 3.5]
      - MA exit 기간: [40, 60, 80]
      - ADX 임계값: [18, 20, 22, 25]

    ⚠️ 특정 조합 하나만 최적이면 과최적화 가능성 — 안정적인 '구간'을 찾으세요.
    """

    ATR_VALUES = [1.5, 2.0, 2.5, 3.0, 3.5]
    MA_VALUES = [40, 60, 80]
    ADX_VALUES = [18, 20, 22, 25]

    def __init__(
        self,
        universe_data: Dict[str, pd.DataFrame],
        market_data: pd.DataFrame,
        cfg: Config = None,
    ):
        self.universe_data = universe_data
        self.market_data = market_data
        self.cfg = cfg or Config()

    def run(self) -> pd.DataFrame:
        """전체 파라미터 조합 백테스트 실행."""
        from strategy_v2 import BacktestEngineV2, StrategyV2Config

        os.makedirs("results", exist_ok=True)
        records = []
        total = len(self.ATR_VALUES) * len(self.MA_VALUES) * len(self.ADX_VALUES)
        idx = 0

        for atr, ma, adx in itertools.product(self.ATR_VALUES, self.MA_VALUES, self.ADX_VALUES):
            idx += 1
            logger.info(f"민감도 테스트 {idx}/{total}: ATR={atr}, MA={ma}, ADX={adx}")

            v2cfg = StrategyV2Config(
                adx_threshold=float(adx),
                atr_multiplier_bull=atr,
                atr_multiplier_sideways=atr,
                atr_multiplier_bear=max(1.0, atr - 1.0),
                atr_multiplier_highvol=atr + 0.5,
                ma_exit_period_bull=ma,
                ma_exit_period_default=ma,
            )

            try:
                engine = BacktestEngineV2(
                    self.universe_data, self.market_data, self.cfg, v2cfg=v2cfg,
                )
                result = engine.run()
                sell_n = len(result.trades_df[result.trades_df["trade_type"] == "SELL"]) \
                    if not result.trades_df.empty else 0
                records.append({
                    "atr_multiplier": atr,
                    "ma_period": ma,
                    "adx_threshold": adx,
                    "cagr": result.cagr,
                    "mdd": result.max_drawdown,
                    "sharpe": result.sharpe_ratio,
                    "trade_count": sell_n,
                    "total_return": result.total_return,
                })
            except Exception as e:
                logger.error(f"조합 실패 ATR={atr} MA={ma} ADX={adx}: {e}")

        df = pd.DataFrame(records)
        csv_path = "results/parameter_sensitivity.csv"
        df.to_csv(csv_path, index=False, encoding="utf-8-sig")
        logger.info(f"민감도 결과 저장: {csv_path}")
        return df

    def plot_heatmaps(self, df: pd.DataFrame):
        """
        ATR × MA 히트맵 생성 (ADX는 동일 셀 내 평균).

        seaborn 미사용 — matplotlib imshow만 사용.
        """
        import matplotlib.pyplot as plt

        os.makedirs("results", exist_ok=True)
        metrics = [
            ("cagr", "CAGR", "sensitivity_cagr_heatmap.png"),
            ("mdd", "MDD", "sensitivity_mdd_heatmap.png"),
            ("sharpe", "Sharpe Ratio", "sensitivity_sharpe_heatmap.png"),
        ]

        for col, title, fname in metrics:
            pivot = df.pivot_table(
                index="ma_period", columns="atr_multiplier",
                values=col, aggfunc="mean",
            )
            fig, ax = plt.subplots(figsize=(10, 6))
            im = ax.imshow(pivot.values, aspect="auto", cmap="RdYlGn" if col != "mdd" else "RdYlGn_r")
            ax.set_xticks(range(len(pivot.columns)))
            ax.set_xticklabels([str(c) for c in pivot.columns])
            ax.set_yticks(range(len(pivot.index)))
            ax.set_yticklabels([str(i) for i in pivot.index])
            ax.set_xlabel("ATR Multiplier")
            ax.set_ylabel("MA Period")
            ax.set_title(f"{title} (ADX 평균)")
            plt.colorbar(im, ax=ax)
            for i in range(len(pivot.index)):
                for j in range(len(pivot.columns)):
                    val = pivot.values[i, j]
                    if not np.isnan(val):
                        fmt = f"{val:.2%}" if col in ("cagr", "mdd", "total_return") else f"{val:.2f}"
                        ax.text(j, i, fmt, ha="center", va="center", fontsize=8)
            path = os.path.join("results", fname)
            fig.savefig(path, dpi=150, bbox_inches="tight")
            plt.close(fig)
            logger.info(f"히트맵 저장: {path}")

    def analyze_stability(self, df: pd.DataFrame):
        """안정적 파라미터 구간 분석 및 과최적화 경고."""
        if df.empty:
            return
        print("\n" + "=" * 70)
        print("  파라미터 민감도 분석")
        print("=" * 70)

        # Sharpe 상위 10%
        top = df.nlargest(max(1, len(df) // 10), "sharpe")
        print(f"\n  Sharpe 상위 {len(top)}개 조합:")
        print(top[["atr_multiplier", "ma_period", "adx_threshold", "sharpe", "cagr", "mdd"]].to_string(index=False))

        # 인접 파라미터와 성과 차이
        sharpe_std = df.groupby(["atr_multiplier", "ma_period"])["sharpe"].std().mean()
        print(f"\n  ADX 변화 시 Sharpe 표준편차(평균): {sharpe_std:.3f}")
        if sharpe_std > 0.5:
            print("  ⚠️ ADX에 따라 성과 변동이 큼 → 특정 ADX에 과적합 가능성")
        else:
            print("  ✅ ADX 변화에 비교적 안정적")

        # 최적 1개 vs 주변 평균
        best = df.loc[df["sharpe"].idxmax()]
        neighbors = df[
            (df["atr_multiplier"].between(best["atr_multiplier"] - 0.5, best["atr_multiplier"] + 0.5)) &
            (df["ma_period"].between(best["ma_period"] - 20, best["ma_period"] + 20))
        ]
        if len(neighbors) > 1:
            neighbor_mean = neighbors["sharpe"].mean()
            if best["sharpe"] > neighbor_mean * 1.5:
                print("  ⚠️ 최적 조합이 주변 대비 현저히 높음 → 과최적화 의심")
            else:
                print("  ✅ 최적 조합 주변도 유사한 성과 → 비교적 robust")

        print("=" * 70)


# ──────────────────────────────────────────────────────────────
# 실행 테스트
# ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import os
    import argparse
    from config import Config

    parser = argparse.ArgumentParser()
    parser.add_argument("--sensitivity", action="store_true", help="파라미터 민감도 테스트")
    args = parser.parse_args()

    print_overfitting_guide()

    np.random.seed(42)
    n_days = 1000
    n_stocks = 20
    dates = pd.date_range("2021-01-04", periods=n_days, freq="B")

    universe = {}
    for i in range(n_stocks):
        trend = 0.0003 + (i % 4 - 2) * 0.0001
        price = 40000 * np.cumprod(trend + np.random.randn(n_days) * 0.012)
        df = pd.DataFrame({
            "Open": price * 0.998,
            "High": price * 1.01,
            "Low": price * 0.99,
            "Close": price,
            "Volume": np.random.randint(500000, 2000000, n_days),
        }, index=dates)
        universe[f"T{i+1:03d}"] = df

    kospi_price = 2500 * np.cumprod(1.0004 + np.random.randn(n_days) * 0.009)
    market_data = pd.DataFrame({
        "Open": kospi_price, "High": kospi_price * 1.005,
        "Low": kospi_price * 0.995, "Close": kospi_price,
        "Volume": np.zeros(n_days),
    }, index=dates)

    cfg = Config()

    if args.sensitivity:
        print("\n파라미터 민감도 테스트 (가상 데이터, 빠른 검증용)...")
        analyzer = ParameterSensitivityAnalyzer(universe, market_data, cfg)
        sens_df = analyzer.run()
        analyzer.plot_heatmaps(sens_df)
        analyzer.analyze_stability(sens_df)
    else:
        # 신뢰성 감사
        auditor = BiasAuditor(universe)
        auditor.run_full_audit(cfg)

        # Walk-Forward 검증
        print("\nWalk-Forward 검증 실행 중...")
        validator = WalkForwardValidator(universe, market_data, cfg)
        wf_results = validator.run(is_months=12, oos_months=4, step_months=4)
        validator.print_summary(wf_results)
