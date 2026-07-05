# 한국 주식 퀀트 트레이딩 시스템

**Momentum + Trend Following + Regime-Aware Risk Management**  
KOSPI/KOSDAQ에서 안정적으로 우상향하는 종목을 선별하고, 시장 체제에 맞게 리스크를 자동 조절하는 퀀트 트레이딩 시스템입니다.

---

## 프로젝트 구조

```
quant/
│
├── 📋 설정
│   ├── config.py               # 전략 파라미터 중앙 관리
│   ├── requirements.txt        # 의존성 패키지
│   └── .env.example            # API 키 설정 예시
│
├── 🔧 핵심 파이프라인 (v1 기본 전략)
│   ├── data_collector.py       # 1단계: pykrx 기반 OHLCV 데이터 수집
│   ├── feature_engineering.py  # 2단계: MA, RSI, MACD, ATR, ADX 등 지표 생성
│   ├── scoring.py              # 3단계: 4점수 종목 스코어링 + 매수/매도 신호
│   ├── backtest.py             # 4단계: Day-by-Day 백테스트 엔진
│   └── visualization.py        # 5단계: 누적수익률, 히트맵, 기여도 차트
│
├── 🚀 개선 전략 모듈 (v2)
│   ├── execution.py            # 체결·거래비용·익일 주문 공통
│   ├── regime_detector.py      # 시장 체제 분류 (BULL/BEAR/SIDEWAYS/HIGH_VOL)
│   ├── risk_manager.py         # ATR Trailing Stop + 변동성 비례 포지션 사이징
│   ├── strategy_v2.py          # v2 백테스트 엔진 + v1 vs v2 비교
│   └── walk_forward.py         # Walk-Forward 검증 + 백테스트 편향 감사
│
├── 🔔 자동화
│   ├── notifier.py             # 텔레그램 매수/매도 알림
│   └── broker.py               # (레거시) 단일 파일 브로커 — paper는 broker/ 사용
│
├── 🏦 Paper Trading (모의투자 전용)
│   ├── config/
│   │   └── broker_config.py    # KIS API·안전장치·주문 정책 설정
│   ├── broker/
│   │   ├── kis_auth.py         # OAuth 토큰 발급·갱신
│   │   ├── kis_client.py       # REST API wrapper (retry/timeout)
│   │   ├── order_manager.py    # 지정가 주문·체결 폴링
│   │   ├── account_manager.py  # 잔고·포지션·손익
│   │   └── websocket_client.py # WebSocket 스켈레톤 (향후)
│   └── live/
│       ├── live_signal_engine.py    # 실시간 시그널 (scoring 재사용)
│       ├── live_execution_engine.py # 모의 주문 실행·검증
│       ├── portfolio_monitor.py     # 포트폴리오 모니터링·경고
│       └── scheduler.py               # 장 전/중/후 스케줄러
│
├── 🚪 실행
│   └── main.py                 # demo / backtest / paper / live
│
└── 📁 자동 생성 폴더
    ├── data/cache/             # 다운로드 데이터 캐시
    ├── results/                # 백테스트·daily_paper_report.csv
    └── logs/
        ├── signals/            # 시그널 JSON/CSV
        ├── orders/             # 주문 JSON/CSV
        ├── fills/              # 체결 JSON/CSV
        └── errors/             # API 오류 JSON/CSV
```

---

## 빠른 시작

### 1. 설치

```bash
pip install -r requirements.txt
```

### 2. 데모 실행 — 가상 데이터로 즉시 확인

```bash
python3 main.py --mode demo
```

> `pykrx` 없이 실행 가능. 차트 4종 + 거래 내역 CSV가 `results/`에 저장됩니다.

### 3. 실제 데이터로 백테스트

```bash
pip install pykrx

# KOSPI200 종목, 2022~2024년
python3 main.py --mode backtest --start 2022-01-01 --end 2024-12-31

# 전체 코스피
python3 main.py --mode backtest --universe KOSPI
```

### 4. v1 vs v2 실데이터 비교 (KOSPI200)

```bash
pip install pykrx

# KOSPI200, 2020~2024, 동일 universe로 v1/v2 비교
python3 strategy_v2.py --mode real --start 2020-01-01 --end 2024-12-31
```

> 결과: `results/v1_vs_v2_real.csv` | 섹터 skip: `results/sector_skip_log.csv`

### 5. 파라미터 민감도 테스트

```bash
python3 walk_forward.py --sensitivity
```

> 결과: `results/parameter_sensitivity.csv` + 히트맵 3종

### 6. Walk-Forward 검증 + 편향 감사

```bash
python3 walk_forward.py
```

### 7. 실시간 신호 스캔

```bash
# 신호만 텔레그램 발송 (주문 없음)
python3 main.py --mode live --dry-run
```

---

## 전략 구조

### v1 기본 전략

#### 종목 스코어링 (0~100점)

| 항목 | 가중치 | 기준 |
|------|--------|------|
| 추세 점수 | 30% | MA 정배열(MA5 > MA20 > MA60 > MA120), MACD |
| 안정성 점수 | 25% | 낮은 연 변동성, 낮은 MDD |
| 모멘텀 점수 | 25% | 60일 수익률, RSI |
| 거래량 점수 | 20% | 거래량 증가, OBV 추세 |

#### 매수 조건 (모두 충족 시)

- 종합 점수 ≥ 60점
- 현재가 > MA20, MA20 > MA60 (정배열)
- RSI ≤ 75 (과매수 제외)
- 거래량 비율 ≥ 1.2배
- 연 변동성 ≤ 50%
- KOSPI > MA20 (시장 필터)

#### 매도 조건 (하나 충족 시)

| 조건 | 기준 |
|------|------|
| 목표 수익 | +10% |
| 손절 | -3% |
| 추세 붕괴 | 종가 < MA20 |
| 최대 보유 기간 | 60 영업일 |

---

### v2 개선 전략 — Regime-Aware

#### v1의 핵심 실패 원인과 해결책

| 실패 원인 | v1 | v2 개선 |
|-----------|-----|---------|
| MA20 단일 이탈 즉시 매도 | 정상 조정에도 청산 | **ATR Trailing Stop** + N일 연속 확인 |
| 고정 손절(-3%) | 변동성 무시 | **ATR × 체제별 배수** (변동성 자동 반영) |
| 모든 시장에 동일 파라미터 | 하락장에서도 공격적 매수 | **4가지 시장 체제** 자동 감지 + 파라미터 전환 |
| RSI < 75 강세주 제외 | 강한 추세주 진입 거부 | RSI 상한 **75 → 78** 완화 |
| 재진입 Cooldown 없음 | 손절 직후 재매수 → 동일 손실 | **10 영업일 재진입 금지** |

#### 시장 체제별 자동 파라미터

| 체제 | 신규 매수 | 최대 종목 | 손절 | Trailing Stop | 현금 |
|------|-----------|-----------|------|---------------|------|
| **BULL** (상승장) | 허용 | 5개 | -5% | ATR × 3.0 | 5% |
| **SIDEWAYS** (횡보) | 허용 | 3개 | -3% | ATR × 2.5 | 30% |
| **BEAR** (하락장) | **금지** | 2개 | -3% | ATR × 1.5 | 70% |
| **HIGH_VOL** (고변동) | 허용 | 3개 | -6% | ATR × 3.5 | 40% |

#### 분할 익절 구조

```
1차 익절: 목표 수익의 70% (예: +7%) 도달 시 보유 50% 매도
2차 익절: 목표 수익 100% (예: +10%) 도달 시 나머지 매도
→ 수익 일부 확보 + 추세 계속 추종 가능
```

#### 변동성 비례 포지션 사이징

```
position_shares = (자본 × 1%) / (ATR × trailing_multiplier)

예시 (자본 1,000만원):
  저변동성 종목 (ATR=500원)  → 40주 (200만원 = 20%)
  중변동성 종목 (ATR=1,500원) → 26주 (130만원 = 13%)
  고변동성 종목 (ATR=3,000원) → 13주 (65만원 = 6.5%)
```

#### v1 vs v2 비교 결과 — 가상 데이터, 참고용

| 지표 | v1 기존 | v2 개선 |
|------|---------|---------|
| 승률 | 29.5% | **50.3%** (+20.8%p) |
| MDD | -4.75% | **-2.55%** (46% 감소) |
| 손익비 | 1.09 | **1.15** |
| 거래 횟수 | 278회 | **149회** (과매매 46% 감소) |

> ⚠️ 가상 데이터 기반 수치입니다. 실제 백테스트 결과와 다를 수 있습니다.
> 실제 검증: `python3 strategy_v2.py --mode real`

---

## 거래비용 모델

| 구분 | 수수료 | 슬리피지 | 세금 |
|------|--------|----------|------|
| 매수 | 0.015% | 0.1% (+ 저유동 0.2%) | — |
| 매도 | 0.015% | 0.1% (+ 저유동 0.2%) | 0.2% |

- **저유동 종목**: 일평균 거래대금 50억 원 미만 → 슬리피지 +0.2%
- **체결 방식**: T일 종가 신호 → **T+1일 시가** 체결 (lookahead bias 방지)
- **섹터 분산**: 동일 섹터 최대 2종목 (`pykrx` 업종 분류)
- 거래 CSV 컬럼: `raw_price`, `execution_price`, `fee`, `tax`, `slippage_rate`, `total_cost`, `is_low_liquidity`

---

## 기술적 지표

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

## 성과 지표 해석

| 지표 | 계산 | 기준 |
|------|------|------|
| **CAGR** | `(최종/초기)^(1/년수) - 1` | KOSPI 장기 평균 약 7~8% |
| **샤프 비율** | `(수익률 - 무위험) / 변동성` | 1.0 이상 우수, 1.5 이상 매우 우수 |
| **MDD** | 고점 대비 최대 낙폭 | -20% 이하 위험, -30% 이하 매우 위험 |
| **승률** | 수익 거래 / 전체 거래 | 50% 이상 권장 |
| **손익비** | 총 수익 / 총 손실 | 1.5 이상 권장 (가상 v2 수치 1.15는 기준 미달) |

---

## 텔레그램 알림 설정

1. 텔레그램에서 `@BotFather` → `/newbot` → 토큰 발급
2. 봇과 대화 후 Chat ID 확인: `https://api.telegram.org/bot{TOKEN}/getUpdates`
3. `.env` 파일 생성:

```bash
cp .env.example .env
```

4. `config.py` 활성화:

```python
enable_telegram: bool = True
```

---

## 한국투자증권 모의투자 (Paper Trading)

> **⚠️ 중요:** 본 시스템은 **실거래를 지원하지 않습니다.**  
> 교육·연구 목적으로 **모의투자 API**에 연결해 execution/logging/monitoring을 검증합니다.  
> **투자 추천·수익 보장이 아닙니다.**

### 파이프라인

```
Research (pykrx) → Signal (scoring/regime) → Broker Execution (KIS 모의) → Logging → Monitoring
```

### 1. API 키 발급

1. [KIS 개발자 포털](https://apiportal.koreainvestment.com) 회원가입
2. **모의투자** 앱 등록 → `App Key` / `App Secret` 발급
3. [모의투자 HTS](https://www.koreainvestment.com) 또는 앱에서 **모의투자 계좌** 개설
4. `.env` 파일 작성:

```bash
cp .env.example .env
```

```env
KIS_APP_KEY=발급받은_키
KIS_APP_SECRET=발급받은_시크릿
KIS_ACCOUNT=50123456          # 계좌 앞 8자리
KIS_ACCOUNT_PRODUCT_CODE=01
KIS_IS_PAPER_TRADING=True     # False면 즉시 중단 (필수)
```

### 2. 실행

```bash
# 1회 스캔 테스트 (장중 권장)
python3 main.py --mode paper --once

# 스케줄러 상시 실행 (장 전 universe → 장중 signal/order → 장후 리포트)
python3 main.py --mode paper
```

### 3. Live Mode 동작 방식

| 시간 | 동작 |
|------|------|
| 장 시작 30분 전 | universe 로드, regime 계산 |
| 09:00~15:20 | 5분마다 signal scan → **지정가** 주문 → 체결 폴링 → 모니터링 |
| 장 종료 후 | `results/daily_paper_report.csv` 일일 리포트 생성 |

**주문 정책:** 시장가 금지. BUY = best_ask × 1.001, SELL = best_bid × 0.999 (지정가만).

### 4. 안전장치 (Safety)

- `KIS_IS_PAPER_TRADING=False` → **즉시 종료**
- 실전 API URL 감지 → **즉시 종료**
- 일일 최대 주문 50회, 일일 최대 손실 -3%, 최대 포지션 10개
- `SafetyGuard.panic_sell_all()` — 긴급 전량 매도 (모의)

### 5. 로그 구조

| 폴더 | 내용 |
|------|------|
| `logs/signals/` | timestamp, ticker, signal_type, score, regime, price |
| `logs/orders/` | order_id, quantity, requested_price, submitted_time |
| `logs/fills/` | fill_price, slippage, latency_ms |
| `logs/errors/` | timeout, auth failure, rejected order, rate limit |

### 6. Execution Risk (실제와의 차이)

| 항목 | 백테스트 | Paper Live |
|------|----------|------------|
| 체결 | 익일 Open 가정 | KIS 모의 API 실체결 (지정가) |
| 슬리피지 | 고정 % 모델 | 호가 스프레드 + 체결 지연(1~3초) |
| 미체결 | 없음 | 스프레드 넓을 때 미체결 가능 |
| 데이터 | 확정 OHLCV | 장중 불완전 데이터 → 전일까지 fallback |
| 체제 | 지연 20~60일 | 동일 지연 적용 |

### 7. 실시간 시스템 한계

- REST 폴링 기반 (WebSocket 미구현) → 호가 지연
- pykrx universe는 장중 실시간 갱신 아님
- regime filter는 하락 초입을 즉시 감지하지 못함
- 모의투자 체결 환경 ≠ 실전 (유동성·슬리피지 차이)

### 8. 레거시 live 모드

```bash
python3 main.py --mode live --dry-run   # 구 broker.py 기반 신호 스캔
```

새 paper trading은 `--mode paper`를 사용하세요.

---

## 백테스트 신뢰성 및 한계

### walk_forward.py 로 검증

```bash
python3 walk_forward.py
```

편향 감사(Bias Audit) + Walk-Forward OOS 검증을 자동으로 실행합니다.

### 주요 편향

| 편향 | 내용 | 영향 추정 |
|------|------|-----------|
| **생존 편향** | 현재 상장 종목만 사용 (상장폐지 제외) | 연 +1~5% 과대평가 |
| **Look-Ahead Bias** | 당일 종가 신호 → 당일 체결 (현실은 익일 시가) | 약 0.1~0.3% 슬리피지 과소 |
| **거래비용 과소** | 실제 스프레드·충격 비용 미반영 | 소형주일수록 영향 큼 |

### 과최적화 방지 수칙

1. **파라미터 수 최소화** — ATR 배수, MA 기간, ADX 임계값 3개가 핵심
2. **OOS 데이터 분리** — 최적화 후 OOS는 단 한 번만 확인
3. **Walk-Forward 검증** — `walk_forward.py`로 여러 기간 OOS 성과 일관성 확인
4. **파라미터 민감도 테스트** — ATR 배수 2.5 → 2.0/3.0으로 바꿔도 결과 유사해야 신뢰
5. **단순함 유지** — 조건이 늘어날수록 과거 데이터 맞춤(Curve Fitting) 위험 증가

---

## 머신러닝 기반 확장 방향

### 단기 (1~3개월)
- **WebSocket 실시간 호가** — `broker/websocket_client.py` 구현
- **async/event-driven** — REST 폴링 → 이벤트 기반 아키텍처
- XGBoost/LightGBM으로 스코어 가중치를 데이터 기반으로 최적화
- **HMM regime classifier** — 체제 분류기 고도화

### 중기 (3~6개월)
- **Portfolio optimizer** — 리스크 패리티·섹터 neutral 최적화
- LSTM/Transformer 기반 다변량 시계열 예측
- 재무 데이터(PER, PBR, ROE) + 기술적 지표 멀티팩터 모델
- 뉴스 감성 분석(NLP) 결합

### 장기 (6개월+)
- 강화학습(PPO/DQN) 기반 포지션 사이징 에이전트
- 앙상블: 기술적 + 재무 + 감성 + 체제 분류 통합
- 리스크 패리티 기반 포트폴리오 최적화

---

## 면책 조항

이 프로젝트는 **교육 및 연구 목적**으로 작성되었습니다.  
실제 투자에서의 손실에 대해 책임지지 않습니다.  
**백테스트 수익률 ≠ 실제 수익률.** 투자는 본인 책임 하에 신중하게 진행하세요.
