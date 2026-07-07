# Korean Equity Quant Trading System / 한국 주식 퀀트 트레이딩 시스템

**Momentum + Trend Following + Regime-Aware Risk Management**

A quantitative trading system that screens steadily uptrending stocks on KOSPI/KOSDAQ and automatically adjusts risk by market regime.

KOSPI/KOSDAQ에서 안정적으로 우상향하는 종목을 선별하고, 시장 체제에 맞게 리스크를 자동 조절하는 퀀트 트레이딩 시스템입니다.

---

## Project Structure / 프로젝트 구조

```
quant/
│
├── 📋 Config / 설정
│   ├── config.py               # Central strategy params / 전략 파라미터 중앙 관리
│   ├── requirements.txt        # Dependencies / 의존성 패키지
│   └── .env.example            # API key template / API 키 설정 예시
│
├── 🔧 Core pipeline (v1) / 핵심 파이프라인
│   ├── data_collector.py       # Step 1: OHLCV via pykrx / 데이터 수집
│   ├── feature_engineering.py  # Step 2: MA, RSI, MACD, ATR, ADX / 지표 생성
│   ├── scoring.py              # Step 3: 4-score ranking + signals / 스코어링·신호
│   ├── backtest.py             # Step 4: day-by-day backtest / 백테스트 엔진
│   └── visualization.py        # Step 5: charts & heatmaps / 시각화
│
├── 🚀 Strategy v2 / 개선 전략 모듈
│   ├── execution.py            # Shared fills & costs / 체결·거래비용 공통
│   ├── regime_detector.py      # Regime: BULL/BEAR/SIDEWAYS/HIGH_VOL / 체제 분류
│   ├── risk_manager.py         # ATR stop + vol sizing / 리스크 관리
│   ├── strategy_v2.py          # v2 engine + v1 vs v2 / v2 백테스트·비교
│   └── walk_forward.py         # Walk-forward + bias audit / 검증·편향 감사
│
├── 🔔 Automation / 자동화
│   ├── notifier.py             # Telegram alerts / 텔레그램 알림
│   └── broker.py               # Legacy broker — use broker/ for paper / 레거시
│
├── 🏦 Paper Trading (mock only) / 모의투자 전용
│   ├── config/
│   │   └── broker_config.py    # KIS API, safety, order policy / 브로커 설정
│   ├── broker/
│   │   ├── kis_auth.py         # OAuth token / 토큰 발급·갱신
│   │   ├── kis_client.py       # REST wrapper (retry/timeout)
│   │   ├── order_manager.py    # Limit orders + fill polling / 지정가·체결 폴링
│   │   ├── account_manager.py  # Balance & P&L / 잔고·손익
│   │   └── websocket_client.py # WebSocket skeleton (future) / 스켈레톤
│   └── live/
│       ├── live_signal_engine.py    # Live signals (reuses scoring) / 실시간 시그널
│       ├── live_execution_engine.py # Mock execution / 모의 주문 실행
│       ├── portfolio_monitor.py     # Monitoring & alerts / 모니터링·경고
│       └── scheduler.py             # Pre/intra/post market / 장 전·중·후 스케줄러
│
├── 🚪 Entry / 실행
│   └── main.py                 # demo / backtest / paper / live
│
└── 📁 Generated / 자동 생성 폴더
    ├── data/cache/             # Download cache / 데이터 캐시
    ├── results/                # Backtest & daily_paper_report.csv
    └── logs/
        ├── signals/            # Signal JSON/CSV / 시그널
        ├── orders/             # Order JSON/CSV / 주문
        ├── fills/              # Fill JSON/CSV / 체결
        └── errors/             # API errors / 오류
```

---

## Quick Start / 빠른 시작

### 1. Install / 설치

```bash
pip install -r requirements.txt
```

### 2. Demo — run with synthetic data / 데모 실행 — 가상 데이터로 즉시 확인

```bash
python3 main.py --mode demo
```

> Runs without `pykrx`. Saves 4 chart types + trade CSV to `results/`.  
> `pykrx` 없이 실행 가능. 차트 4종 + 거래 내역 CSV가 `results/`에 저장됩니다.

### 3. Backtest with real data / 실제 데이터로 백테스트

```bash
pip install pykrx

# KOSPI200 종목, 2022~2024년
python3 main.py --mode backtest --start 2022-01-01 --end 2024-12-31

# 전체 코스피
python3 main.py --mode backtest --universe KOSPI
```

### 4. v1 vs v2 comparison (KOSPI200, real data) / v1 vs v2 실데이터 비교

```bash
pip install pykrx

# KOSPI200, 2020~2024, 동일 universe로 v1/v2 비교
python3 strategy_v2.py --mode real --start 2020-01-01 --end 2024-12-31
```

> 결과: `results/v1_vs_v2_real.csv` | 섹터 skip: `results/sector_skip_log.csv`

### 5. Parameter sensitivity test / 파라미터 민감도 테스트

```bash
python3 walk_forward.py --sensitivity
```

> 결과: `results/parameter_sensitivity.csv` + 히트맵 3종

### 6. Walk-Forward validation + bias audit / Walk-Forward 검증 + 편향 감사

```bash
python3 walk_forward.py
```

### 7. Live signal scan (no orders) / 실시간 신호 스캔

```bash
# 신호만 텔레그램 발송 (주문 없음)
python3 main.py --mode live --dry-run
```

---

## Strategy / 전략 구조

### v1 Base Strategy / v1 기본 전략

#### Stock Scoring (0–100) / 종목 스코어링

| 항목 | 가중치 | 기준 |
|------|--------|------|
| 추세 점수 | 30% | MA 정배열(MA5 > MA20 > MA60 > MA120), MACD |
| 안정성 점수 | 25% | 낮은 연 변동성, 낮은 MDD |
| 모멘텀 점수 | 25% | 60일 수익률, RSI |
| 거래량 점수 | 20% | 거래량 증가, OBV 추세 |

#### Buy Conditions (all required) / 매수 조건 (모두 충족 시)

- Composite score ≥ 60 / 종합 점수 ≥ 60점
- Price > MA20, MA20 > MA60 (alignment) / 현재가 > MA20, MA20 > MA60 (정배열)
- RSI ≤ 75 (exclude overbought) / RSI ≤ 75 (과매수 제외)
- Volume ratio ≥ 1.2× / 거래량 비율 ≥ 1.2배
- Annualized vol ≤ 50% / 연 변동성 ≤ 50%
- KOSPI > MA20 (market filter) / KOSPI > MA20 (시장 필터)

#### Sell Conditions (any one) / 매도 조건 (하나 충족 시)

| Condition / 조건 | Rule / 기준 |
|------|------|
| Take profit / 목표 수익 | +10% |
| Stop loss / 손절 | -3% |
| Trend break / 추세 붕괴 | Close < MA20 |
| Max hold / 최대 보유 기간 | 60 trading days / 60 영업일 |

---

### v2 Regime-Aware Strategy / v2 개선 전략

#### v1 Failures and v2 Fixes / v1 실패 원인과 v2 해결책

| 실패 원인 | v1 | v2 개선 |
|-----------|-----|---------|
| MA20 단일 이탈 즉시 매도 | 정상 조정에도 청산 | **ATR Trailing Stop** + N일 연속 확인 |
| 고정 손절(-3%) | 변동성 무시 | **ATR × 체제별 배수** (변동성 자동 반영) |
| 모든 시장에 동일 파라미터 | 하락장에서도 공격적 매수 | **4가지 시장 체제** 자동 감지 + 파라미터 전환 |
| RSI < 75 강세주 제외 | 강한 추세주 진입 거부 | RSI 상한 **75 → 78** 완화 |
| 재진입 Cooldown 없음 | 손절 직후 재매수 → 동일 손실 | **10 영업일 재진입 금지** |

#### Regime Parameters / 시장 체제별 자동 파라미터

| 체제 | 신규 매수 | 최대 종목 | 손절 | Trailing Stop | 현금 |
|------|-----------|-----------|------|---------------|------|
| **BULL** (상승장) | 허용 | 5개 | -5% | ATR × 3.0 | 5% |
| **SIDEWAYS** (횡보) | 허용 | 3개 | -3% | ATR × 2.5 | 30% |
| **BEAR** (하락장) | **금지** | 2개 | -3% | ATR × 1.5 | 70% |
| **HIGH_VOL** (고변동) | 허용 | 3개 | -6% | ATR × 3.5 | 40% |

#### Partial Take-Profit / 분할 익절 구조

```
1st exit: 50% at 70% of target (e.g. +7%) / 1차 익절: 목표의 70% (+7%)에서 50% 매도
2nd exit: remainder at full target (e.g. +10%) / 2차 익절: 목표 100% (+10%)에서 나머지 매도
→ Lock partial gains while riding trend / 수익 일부 확보 + 추세 추종
```

#### Volatility-Based Position Sizing / 변동성 비례 포지션 사이징

```
position_shares = (capital × 1%) / (ATR × trailing_multiplier)

Example (10M KRW capital) / 예시 (자본 1,000만원):
  Low vol (ATR=500)  → 40 shares (2M = 20%) / 저변동성 → 40주
  Mid vol (ATR=1,500) → 26 shares (1.3M = 13%) / 중변동성 → 26주
  High vol (ATR=3,000) → 13 shares (650K = 6.5%) / 고변동성 → 13주
```

#### v1 vs v2 Results (synthetic data, reference only) / v1 vs v2 비교 (가상 데이터)

| Metric / 지표 | v1 | v2 |
|------|---------|---------|
| Win rate / 승률 | 29.5% | **50.3%** (+20.8%p) |
| MDD | -4.75% | **-2.55%** (46% lower / 46% 감소) |
| Profit factor / 손익비 | 1.09 | **1.15** |
| Trades / 거래 횟수 | 278 | **149** (46% fewer / 과매매 46% 감소) |

> ⚠️ Synthetic data only — real results may differ.  
> 가상 데이터 기반 수치입니다. 실제 백테스트 결과와 다를 수 있습니다.  
> Real validation: `python3 strategy_v2.py --mode real` / 실제 검증: 동일 명령

---

## Transaction Cost Model / 거래비용 모델

| 구분 | 수수료 | 슬리피지 | 세금 |
|------|--------|----------|------|
| 매수 | 0.015% | 0.1% (+ 저유동 0.2%) | — |
| 매도 | 0.015% | 0.1% (+ 저유동 0.2%) | 0.2% |

- **Low liquidity / 저유동 종목**: avg daily turnover < 5B KRW → +0.2% slippage / 일평균 거래대금 50억 미만 → 슬리피지 +0.2%
- **Fill timing / 체결 방식**: signal at T close → **T+1 open** (avoids lookahead) / T일 종가 신호 → **T+1일 시가**
- **Sector cap / 섹터 분산**: max 2 names per sector (`pykrx` classification) / 동일 섹터 최대 2종목
- Trade CSV columns / 거래 CSV 컬럼: `raw_price`, `execution_price`, `fee`, `tax`, `slippage_rate`, `total_cost`, `is_low_liquidity`

---

## Technical Indicators / 기술적 지표

| 지표 | 설명 | 활용 |
|------|------|------|
| MA5/20/60/120 | N일 이동평균 | 정배열 확인, 추세 방향 |
| RSI | 0~100 상대강도 | 과매수(>78) 진입 제한 |
| MACD | 단기-장기 EMA 차이 | 모멘텀 방향 확인 |
| ATR | 평균 실질 가격 범위 | 손절 거리, 포지션 크기 결정 |
| ADX | 추세 강도 (0~100) | 횡보장 진입 방지 (< 22 시 제외) |
| 볼린저 밴드 | MA ± 2σ | 과매수/과매도 구간 |
| OBV | 누적 거래량 방향 | 매수세 강도 확인 |
| MDD | 고점 대비 최대 낙폭 | 안정성 점수 계산 |

---

## Performance Metrics / 성과 지표 해석

| 지표 | 계산 | 기준 |
|------|------|------|
| **CAGR** | `(최종/초기)^(1/년수) - 1` | KOSPI 장기 평균 약 7~8% |
| **샤프 비율** | `(수익률 - 무위험) / 변동성` | 1.0 이상 우수, 1.5 이상 매우 우수 |
| **MDD** | 고점 대비 최대 낙폭 | -20% 이하 위험, -30% 이하 매우 위험 |
| **승률** | 수익 거래 / 전체 거래 | 50% 이상 권장 |
| **손익비** | 총 수익 / 총 손실 | 1.5 이상 권장 (가상 v2 수치 1.15는 기준 미달) |

---

## Telegram Alerts / 텔레그램 알림 설정

1. Telegram: `@BotFather` → `/newbot` → get token / 텔레그램에서 토큰 발급
2. Get Chat ID after chatting with bot / 봇과 대화 후 Chat ID 확인:  
   `https://api.telegram.org/bot{TOKEN}/getUpdates`
3. Create `.env` / `.env` 파일 생성:

```bash
cp .env.example .env
```

4. Enable in `config.py` / `config.py` 활성화:

```python
enable_telegram: bool = True
```

---

## Paper Trading (KIS Mock) / 한국투자증권 모의투자

> **⚠️ Important / 중요:** This system does **not** support live trading.  
> It connects to the **KIS paper-trading API** for educational/research validation of execution, logging, and monitoring. **Not investment advice.**
>
> 본 시스템은 **실거래를 지원하지 않습니다.** 교육·연구 목적으로 **모의투자 API**에 연결해 execution/logging/monitoring을 검증합니다. **투자 추천·수익 보장이 아닙니다.**

### Pipeline / 파이프라인

```
Research (pykrx) → Signal (scoring/regime) → Broker Execution (KIS paper) → Logging → Monitoring
```

### 1. API Key Setup / API 키 발급

#### Step 1 — Register on KIS Developer Portal / KIS 개발자 포털 가입

1. Go to [KIS Open API Portal](https://apiportal.koreainvestment.com) and sign up or log in.  
   [KIS 개발자 포털](https://apiportal.koreainvestment.com)에서 회원가입 또는 로그인합니다.

2. Open **API Application** or **My App** in the top menu.  
   상단 메뉴 **「API신청」** 또는 **「My App」** 으로 이동합니다.

3. Create a **Paper Trading (모의투자)** app — **not** live trading.  
   **모의투자** 앱을 신청합니다. (**실전투자 ❌**, **모의투자 ✅**)

4. After approval, copy **App Key** and **App Secret**.  
   승인 후 **App Key**와 **App Secret**을 복사합니다.

> Paper and live keys are different. Always use the **paper-trading** app credentials.  
> 모의투자용 키와 실전용 키는 **다릅니다**. 반드시 **모의투자** 앱의 키를 사용하세요.

#### Step 2 — Open a Paper Trading Account / 모의투자 계좌 개설

1. Open a **paper trading account** via the [KIS app](https://www.koreainvestment.com) or mock HTS if you do not have one.  
   [한국투자증권](https://www.koreainvestment.com) 앱 또는 HTS에서 **모의투자 계좌**를 개설합니다.

2. Note your account number, e.g. `50123456-01`:  
   계좌번호 예: `50123456-01`
   - First 8 digits → `KIS_ACCOUNT` / 앞 8자리
   - Last 2 digits → `KIS_ACCOUNT_PRODUCT_CODE` (usually `01`) / 뒤 2자리 (보통 `01`)

#### Step 3 — Create `.env` / `.env` 파일 작성

```bash
cp .env.example .env
```

Open `quant/.env` and fill in (no quotes, no extra spaces):  
`quant/.env`를 열고 아래처럼 입력합니다 (따옴표 없이, 공백 없이):

```env
KIS_APP_KEY=paste_your_app_key_here
KIS_APP_SECRET=paste_your_app_secret_here
KIS_ACCOUNT=50123456
KIS_ACCOUNT_PRODUCT_CODE=01
KIS_IS_PAPER_TRADING=True
```

| Variable | Description (EN) | 설명 (KO) |
|----------|------------------|-----------|
| `KIS_APP_KEY` | App Key from KIS portal | KIS 포털에서 발급한 App Key |
| `KIS_APP_SECRET` | App Secret from KIS portal | KIS 포털에서 발급한 App Secret |
| `KIS_ACCOUNT` | First 8 digits of paper account | 모의계좌번호 앞 8자리 |
| `KIS_ACCOUNT_PRODUCT_CODE` | Product code (usually `01`) | 계좌상품코드 (보통 `01`) |
| `KIS_IS_PAPER_TRADING` | Must be `True` — system exits if `False` | 반드시 `True` — `False`면 즉시 종료 |

> Never commit `.env` to git (already in `.gitignore`).  
> `.env`는 git에 커밋하지 마세요 (`.gitignore`에 포함됨).

#### Step 4 — Verify / 동작 확인

```bash
python3 main.py --mode paper --once
```

**Success / 성공 시** logs show:  
로그에 아래가 보이면 정상입니다:
```
Paper Trading Scheduler 시작 (모의투자 전용)
=== once 모드: 1회 사이클 실행 ===
=== 장 전 준비 ===
```

**Common errors / 흔한 오류:**

| Message | Fix (EN) | 해결 (KO) |
|---------|----------|-----------|
| `KIS_APP_KEY / KIS_APP_SECRET이 설정되지 않았습니다` | Check `.env` values | `.env` 값 확인 |
| `KIS 인증 실패` | Fix typos; use paper keys, not live | 오타 확인; 모의투자 키 사용 |
| `KIS_ACCOUNT가 필요합니다` | Enter 8-digit account number | 계좌번호 8자리 입력 |

### 2. Run / 실행

```bash
# One-shot test (works off-hours & weekends with --once)
# 1회 스캔 테스트 (--once는 장외·주말에도 동작)
python3 main.py --mode paper --once

# Scheduler: pre-market → intraday → post-market report
# 스케줄러 상시 실행 (장 전 universe → 장중 signal/order → 장후 리포트)
python3 main.py --mode paper
```

### 3. Daily Schedule / 일일 동작 방식

| Time (KST) | Action (EN) | 동작 (KO) |
|------------|-------------|-----------|
| 30 min before open | Load universe, compute regime | universe 로드, regime 계산 |
| 09:00–15:20 | Signal scan every 5 min → **limit** orders → fill polling → monitoring | 5분마다 signal scan → **지정가** 주문 → 체결 폴링 → 모니터링 |
| After close | Append `results/daily_paper_report.csv` | `results/daily_paper_report.csv` 일일 리포트 생성 |

**Order policy / 주문 정책:** No market orders. BUY = best_ask × 1.001, SELL = best_bid × 0.999 (limit only).  
시장가 금지. BUY = best_ask × 1.001, SELL = best_bid × 0.999 (지정가만).

### 4. Safety Guards / 안전장치

- `KIS_IS_PAPER_TRADING=False` → immediate exit / **즉시 종료**
- Live API URL detected → immediate exit / 실전 API URL 감지 → **즉시 종료**
- Max 50 orders/day, max daily loss -3%, max 10 positions / 일일 최대 주문 50회, 일일 최대 손실 -3%, 최대 포지션 10개
- `SafetyGuard.panic_sell_all()` — emergency liquidate all (paper) / 긴급 전량 매도 (모의)

### 5. Log Structure / 로그 구조

| Folder | Contents (EN) | 내용 (KO) |
|--------|---------------|-----------|
| `logs/signals/` | timestamp, ticker, signal_type, score, regime, price | 시그널 기록 |
| `logs/orders/` | order_id, quantity, requested_price, submitted_time | 주문 기록 |
| `logs/fills/` | fill_price, slippage, latency_ms | 체결 기록 |
| `logs/errors/` | timeout, auth failure, rejected order, rate limit | API 오류 |

### 6. Execution Risk (Backtest vs Paper) / 체결 리스크 (백테스트 vs Paper)

| Item | Backtest | Paper Live |
|------|----------|------------|
| Fill / 체결 | Next-day open assumed | KIS paper API limit fills |
| Slippage / 슬리피지 | Fixed % model | Bid-ask spread + 1–3s delay |
| Unfilled / 미체결 | None | Possible when spread is wide |
| Data / 데이터 | Final OHLCV | Intraday partial → prior-day fallback |
| Regime / 체제 | 20–60 day lag | Same lag applied |

### 7. Known Limitations / 실시간 시스템 한계

- REST polling (WebSocket not implemented) → quote latency  
  REST 폴링 기반 (WebSocket 미구현) → 호가 지연
- pykrx universe is not refreshed intraday  
  pykrx universe는 장중 실시간 갱신 아님
- Regime filter cannot detect bear-market onset instantly  
  regime filter는 하락 초입을 즉시 감지하지 못함
- Paper fills ≠ live market (liquidity, slippage)  
  모의투자 체결 환경 ≠ 실전 (유동성·슬리피지 차이)

### 8. Legacy `live` Mode / 레거시 live 모드

```bash
python3 main.py --mode live --dry-run   # legacy broker.py signal scan only
```

Use `--mode paper` for the new paper-trading pipeline.  
새 paper trading은 `--mode paper`를 사용하세요.

---

## Backtest Reliability / 백테스트 신뢰성 및 한계

### Validate with walk_forward.py / walk_forward.py 로 검증

```bash
python3 walk_forward.py
```

Runs bias audit + Walk-Forward OOS validation automatically.  
편향 감사(Bias Audit) + Walk-Forward OOS 검증을 자동으로 실행합니다.

### Major Biases / 주요 편향

| Bias / 편향 | Description / 내용 | Impact / 영향 추정 |
|------|------|-----------|
| **Survivorship / 생존 편향** | Listed stocks only (no delistings) / 상장폐지 제외 | +1~5% p.a. overestimate / 연 +1~5% 과대평가 |
| **Look-Ahead** | Same-day fill vs next-day open / 당일 vs 익일 시가 | ~0.1~0.3% slippage underestimate |
| **Cost underestimate / 거래비용 과소** | Spread & impact not fully modeled / 스프레드·충격 미반영 | Worse for small caps / 소형주일수록 큼 |

### Anti-Overfitting Rules / 과최적화 방지 수칙

1. **Minimize parameters / 파라미터 수 최소화** — ATR mult, MA period, ADX threshold / ATR 배수, MA, ADX 3개 핵심
2. **Hold out OOS once / OOS 데이터 분리** — check OOS only once after tuning / 최적화 후 OOS는 한 번만
3. **Walk-Forward / Walk-Forward 검증** — consistent OOS across windows / 여러 기간 OOS 일관성
4. **Sensitivity test / 파라미터 민감도** — stable results when ATR 2.0↔3.0 / ATR 변경해도 유사해야 신뢰
5. **Keep it simple / 단순함 유지** — more rules → curve fitting / 조건 증가 → 과적합 위험

---

## ML Roadmap / 머신러닝 기반 확장 방향

### Short-term (1–3 months) / 단기 (1~3개월)
- **WebSocket quotes / WebSocket 실시간 호가** — implement `broker/websocket_client.py`
- **async/event-driven** — REST polling → event architecture / REST 폴링 → 이벤트 기반
- XGBoost/LightGBM score-weight optimization / 스코어 가중치 데이터 기반 최적화
- **HMM regime classifier / HMM 체제 분류기** — upgrade regime detection

### Mid-term (3–6 months) / 중기 (3~6개월)
- **Portfolio optimizer** — risk parity, sector-neutral / 리스크 패리티·섹터 neutral
- LSTM/Transformer multivariate forecasting / 다변량 시계열 예측
- Fundamentals (PER, PBR, ROE) + technical multifactor / 재무 + 기술 멀티팩터
- News sentiment (NLP) / 뉴스 감성 분석 결합

### Long-term (6+ months) / 장기 (6개월+)
- RL (PPO/DQN) position-sizing agent / 강화학습 포지션 사이징
- Ensemble: technical + fundamental + sentiment + regime / 앙상블 통합
- Risk-parity portfolio optimization / 리스크 패리티 최적화

---

## Disclaimer / 면책 조항

This project is for **educational and research purposes only**.  
We are not responsible for losses from actual trading.  
**Backtest returns ≠ real returns.** Trade at your own risk.

이 프로젝트는 **교육 및 연구 목적**으로 작성되었습니다.  
실제 투자에서의 손실에 대해 책임지지 않습니다.  
**백테스트 수익률 ≠ 실제 수익률.** 투자는 본인 책임 하에 신중하게 진행하세요.
