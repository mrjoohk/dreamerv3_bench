# DreamerV3 실험 환경 사용 매뉴얼

## 목차

1. [환경 설정](#1-환경-설정)
2. [실험 실행](#2-실험-실행)
3. [학습 모니터링](#3-학습-모니터링)
4. [시각화 및 결과 분석](#4-시각화-및-결과-분석)
5. [체크포인트 및 이어 학습](#5-체크포인트-및-이어-학습)
6. [실험 설정 커스터마이징](#6-실험-설정-커스터마이징)
7. [디렉토리 구조](#7-디렉토리-구조)
8. [알려진 이슈 및 설계 결정](#8-알려진-이슈-및-설계-결정)
9. [트러블슈팅](#9-트러블슈팅)

---

## 1. 환경 설정

### 가상환경 활성화

```bash
source ~/dreamer/bin/activate
```

### 패키지 확인

```bash
pip list | grep -E "jax|flax|tensorboard|pillow|crafter"
```

### GPU 확인

```bash
nvidia-smi
python -c "import jax; print(jax.devices())"
```

---

## 2. 실험 실행

### 2.1 YAML 런처로 실행 (권장)

```bash
# 실험 정의 확인 (dry-run)
python scripts/run_experiment.py experiments/exp002_crafter_s25m.yaml --dry-run

# 실제 실행
python scripts/run_experiment.py experiments/exp002_crafter_s25m.yaml
```

### 2.2 직접 플래그로 실행

```bash
python -m dreamerv3.main \
  --configs crafter crafter_gpu16 \
  --logdir ./logdir/my_exp \
  --run.steps 1100000
```

### 2.3 GPU 프리셋 선택

| 프리셋 | VRAM | 파라미터 수 | 권장 GPU |
|--------|------|------------|---------|
| `crafter_gpu8` | 8~12 GB | ~12M | RTX 3080 |
| `crafter_gpu16` | 14~16 GB | ~25M | RTX 3090 / 4080 |

`configs.yaml`에서 각 프리셋의 `batch_size`, `units`, `cnn_depth` 등을 확인할 수 있다.

### 2.4 제공된 실험 YAML 목록

| 파일 | 설명 |
|------|------|
| `exp001_crafter_s12m.yaml` | size12m / RTX 3080 (8~12 GB) |
| `exp002_crafter_s25m.yaml` | size25m / RTX 3090 (16 GB) — 1.1M 스텝 완주 |
| `exp002_crafter_s25m_cont.yaml` | exp002 이어 학습 (1.1M → 2M, 권고 HP 반영) |
| `exp002_crafter_s25m_eval.yaml` | 체크포인트 평가 전용 (eval_only 모드) |
| `exp002_crafter_s25m_report.yaml` | openloop 이미지 리포트 생성 |

---

## 3. 학습 모니터링

### 3.1 TensorBoard

```bash
tensorboard --logdir ./logdir/exp002_crafter_s25m --port 6006
# 브라우저: http://localhost:6006
```

> **주의**: TF events의 openloop 이미지는 "IMAGES" 탭이 아닌 "TIME SERIES" →
> `report/openloop/image` 항목에서 확인한다.

### 3.2 실시간 점수 확인

```bash
tail -f logdir/exp002_crafter_s25m/metrics.jsonl | python -c "
import sys, json
for line in sys.stdin:
    row = json.loads(line)
    if 'episode/score' in row:
        print(f\"step={row['step']:>8,}  score={row['episode/score']:.2f}\")
"
```

### 3.3 Achievement 달성률 확인 (`env.crafter.logs: True` 필요)

```bash
tail -f logdir/exp002_crafter_s25m/metrics.jsonl | python -c "
import sys, json
for line in sys.stdin:
    row = json.loads(line)
    ach = {k.replace('epstats/log/achievement_',''):v
           for k,v in row.items() if 'achievement' in k}
    if ach:
        print(f\"step={row.get('step',0):>9,}  {ach}\")
"
```

`env.crafter.logs: True`를 설정하면 `metrics.jsonl`에 `epstats/log/achievement_*` 키가 추가된다. 이 설정 없이는 achievement별 분류가 불가능하다.

### 3.4 자동 진단 (diagnose.py)

```bash
# 전체 실험 목록 진단
python dashboard/diagnose.py --logdir ./logdir

# 특정 실험 진단
python dashboard/diagnose.py --logdir ./logdir --run exp002_crafter_s25m

# 최근 N개 포인트 기준 판단
python dashboard/diagnose.py --logdir ./logdir --window 100
```

임계값 기준으로 각 메트릭을 정상/경고/위험으로 분류해 출력한다.

### 3.5 GPU·RAM 상태 확인

```bash
watch -n 2 nvidia-smi

# replay 버퍼 RAM 확인
tail -3 logdir/exp002_crafter_s25m/metrics.jsonl | python -c "
import sys, json
for l in sys.stdin:
    r = json.loads(l)
    if 'replay/ram_gb' in r:
        print(f\"replay={r['replay/ram_gb']:.1f}GB  proc={r.get('usage/psutil/proc_ram_gb',0):.1f}GB\")
"
```

---

## 4. 시각화 및 결과 분석

### 4.1 전체 시각화 (그래프 + openloop GIF)

```bash
python scripts/visualize_metrics.py --logdir ./logdir/exp002_crafter_s25m
```

생성 파일 (`logdir/exp002_crafter_s25m/plots/`):

| 파일 | 내용 |
|------|------|
| `episode_score.png` | 에피소드 점수 추이 |
| `episode_length.png` | 에피소드 길이 추이 |
| `train_losses.png` | 손실 함수 추이 (image/dyn/rep/rew 등) |
| `fps.png` | 처리 속도 (policy/train FPS) |
| `ram_usage.png` | RAM 사용량 추이 |
| `openloop.gif` | 월드 모델 예측 애니메이션 (50프레임) |
| `openloop_images/*.png` | openloop 개별 PNG (스텝별 3장: obs/pred/error) |

```bash
# 그래프만 (이미지 추출 건너뜀)
python scripts/visualize_metrics.py --logdir ./logdir/exp002_crafter_s25m --no-images

# openloop GIF만
python scripts/visualize_metrics.py --logdir ./logdir/exp002_crafter_s25m --images-only

# 저장 경로 지정
python scripts/visualize_metrics.py --logdir ./logdir/exp002_crafter_s25m --outdir ./my_plots
```

### 4.2 openloop GIF 구조

GIF 각 프레임은 가로로 이어붙인 3장의 이미지다:

```
[ 실제 관측 (obs) | 모델 예측 (pred) | 픽셀 오차 (error) ]
```

- 프레임 수 = 기록된 report 이벤트 수 (기본 최대 50개)
- 각 스텝별 PNG: `openloop_images/report_openloop_image_step{STEP}_f{N}.png`

### 4.3 Action-Reward/Penalty 로그

```bash
# 최근 400 chunk 분석 및 콘솔 출력
python scripts/action_reward_log.py --logdir ./logdir/exp002_crafter_s25m

# chunk 수 지정
python scripts/action_reward_log.py --logdir ./logdir/exp002_crafter_s25m --chunks 100

# CSV 저장 (스프레드시트 분석용)
python scripts/action_reward_log.py --logdir ./logdir/exp002_crafter_s25m --out reward_events.csv
```

출력 내용:
- 보상 크기 분포 (achievement +1.0 / 소량 +0.1 / 패널티 -0.x)
- Action별 achievement 보상 횟수·합계·패널티 횟수
- Achievement 보상 기여율 Top 10
- 패널티 기여율 Top 5

### 4.4 다중 실험 비교 (plot.py)

```bash
# 여러 실험의 episode/score를 하나의 그래프에 비교
python plot.py \
  --indir ./logdir \
  --outdir ./comparison_plots \
  --xaxis step \
  --yaxis "episode/score"
```

단일 실험 분석은 `visualize_metrics.py`, 실험 간 비교는 `plot.py`를 사용한다.

---

## 5. 체크포인트 및 이어 학습

### 5.1 체크포인트 확인

```bash
ls logdir/exp002_crafter_s25m/ckpt/
# latest  →  가장 최근 체크포인트
```

### 5.2 이어 학습 (동일 logdir — 권장)

같은 `logdir`를 유지하면 체크포인트가 자동 감지되고 step 카운터가 이어진다:

```bash
python scripts/run_experiment.py experiments/exp002_crafter_s25m_cont.yaml
```

`exp002_crafter_s25m_cont.yaml`은 다음 변경사항을 포함한다:

| 항목 | 기존 | 변경 | 이유 |
|------|------|------|------|
| `replay.size` | 5,000,000 | **400,000** | RAM 30GB 머신에서 초과 방지 |
| `env.crafter.logs` | False | **True** | achievement 달성률 추적 |
| `run.steps` | 1,100,000 | **2,000,000** | 점수 미수렴, 900K 추가 |
| `agent.opt.lr` | 4e-5 | **6e-5** | dyn loss 증가 억제 |
| `agent.imag_loss.actent` | 3e-4 | **5e-4** | stone/iron-tier 탐색 강화 |

> **replay 버퍼 재구축**: 이어 학습 시작 시 버퍼가 새로 채워진다. 400K 스텝(약 40분)
> 동안 `replay_ratio`가 목표값(512)보다 낮게 유지되며, 이 기간 동안의 낮은 성능은 정상이다.

### 5.3 다른 logdir로 이어 학습

모델 가중치만 로드하고 logdir를 새로 시작하려면 `run.from_checkpoint`를 지정한다. 이 경우 step 카운터는 0에서 시작한다:

```bash
python -m dreamerv3.main \
  --configs crafter crafter_gpu16 \
  --logdir ./logdir/new_exp \
  --run.from_checkpoint ./logdir/exp002_crafter_s25m/ckpt/latest \
  --run.steps 1000000
```

### 5.4 평가 전용

```bash
python scripts/run_experiment.py experiments/exp002_crafter_s25m_eval.yaml
```

### 5.5 openloop 리포트 생성

```bash
python scripts/run_experiment.py experiments/exp002_crafter_s25m_report.yaml
tensorboard --logdir ./logdir/exp002_report --port 6006
```

---

## 6. 실험 설정 커스터마이징

### 6.1 새 실험 YAML 작성

`experiments/exp_template.yaml`을 복사해 수정한다:

```yaml
name: my_exp

configs:
  - crafter          # 환경 기본 설정
  - crafter_gpu16    # GPU 프리셋

flags:
  seed: 0
  logdir: ./logdir/my_exp
  run.steps: 1000000
  run.log_every: 120       # 로그 기록 주기 (초)
  run.report_every: 300    # openloop 리포트 주기 (초)
  run.save_every: 900      # 체크포인트 저장 주기 (초)
  replay.size: 400000      # RAM 30GB 기준 안전 상한
  env.crafter.logs: True   # achievement별 달성률 기록
```

### 6.2 replay 버퍼 용량 계산

replay 버퍼는 RSSM 상태(deter, stoch)를 함께 저장하기 때문에 step당 약 **30 KB**를 사용한다:

```
replay_size × 30 KB = 필요 RAM
400,000 × 30 KB  ≈  12 GB   ← 30 GB 머신 권장 상한
500,000 × 30 KB  ≈  15 GB
1,000,000 × 30 KB ≈ 30 GB   ← 30 GB 머신 한계 초과
```

`replay.size: 5000000`(upstream 기본값)은 150 GB가 필요하므로 소비자 머신에서는 **반드시 축소**해야 한다.

### 6.3 주요 하이퍼파라미터

`dreamerv3/configs.yaml` 및 실험 YAML 플래그로 오버라이드할 수 있다:

| 파라미터 | 기본값 | 설명 |
|----------|--------|------|
| `batch_size` | 16 | 학습 배치 크기 |
| `batch_length` | 64 | 시퀀스 길이 |
| `run.train_ratio` | 512 | env step당 gradient update 수 |
| `agent.opt.lr` | 4e-5 | 전체 모델 학습률 |
| `agent.imag_loss.actent` | 3e-4 | 정책 엔트로피 보너스 (탐색 강도) |
| `replay.size` | 5,000,000 | 버퍼 최대 스텝 수 (**반드시 조정**) |
| `env.crafter.logs` | False | achievement 로깅 활성화 |

### 6.4 로거 출력 설정

```yaml
logger:
  outputs: [jsonl, tb]   # jsonl + TensorBoard (GPU 프리셋 기본값)
  # outputs: [jsonl]     # jsonl만
```

---

## 7. 디렉토리 구조

```
dreamerv3/
├── dreamerv3/                      # 핵심 알고리즘
│   ├── agent.py                    # Agent (Encoder/Decoder/Actor-Critic)
│   ├── rssm.py                     # RSSM 월드 모델
│   ├── main.py                     # 학습 진입점
│   └── configs.yaml                # 전체 하이퍼파라미터
│
├── embodied/                       # RL 인프라 라이브러리
│   ├── core/                       # driver, replay, streams, wrappers
│   ├── envs/                       # 환경 어댑터 (crafter, atari, dmc 등)
│   ├── jax/                        # JAX 학습 유틸리티
│   ├── run/                        # 학습 루프 (train, eval_only, parallel)
│   └── tests/                      # 유닛 테스트
│
├── experiments/                    # 실험 정의 YAML
│   ├── exp001_crafter_s12m.yaml    # size12m / RTX 3080
│   ├── exp002_crafter_s25m.yaml    # size25m / RTX 3090 (1.1M 완주)
│   ├── exp002_crafter_s25m_cont.yaml  # 이어 학습 (→ 2M)
│   ├── exp002_crafter_s25m_eval.yaml  # 평가 전용
│   ├── exp002_crafter_s25m_report.yaml # openloop 리포트
│   └── exp_template.yaml
│
├── scripts/
│   ├── run_experiment.py           # YAML → dreamer_main() 런처
│   ├── visualize_metrics.py        # 그래프 5종 + openloop GIF 생성
│   └── action_reward_log.py        # replay에서 action별 보상/패널티 집계
│
├── dashboard/
│   ├── tboutput.py                 # TF-free TensorBoard 기록 모듈
│   ├── diagnose.py                 # 메트릭 임계값 자동 진단 CLI
│   ├── reader.py                   # metrics.jsonl 리더
│   ├── server.py                   # 대시보드 웹 서버
│   └── static/                     # 대시보드 UI (HTML/JS/CSS)
│
├── logdir/                         # 학습 결과 (git 제외)
│   └── exp002_crafter_s25m/
│       ├── ckpt/                   # 체크포인트 (latest 심볼릭 링크 포함)
│       ├── plots/                  # 시각화 출력
│       │   ├── openloop.gif        # 월드 모델 예측 애니메이션
│       │   └── openloop_images/    # 스텝별 PNG (obs/pred/error 3장)
│       ├── metrics.jsonl           # 스칼라 메트릭 로그
│       ├── scores.jsonl            # 에피소드 점수 로그
│       └── events.out.tfevents.*  # TensorBoard 이벤트
│
├── scores/                         # 공식 벤치마크 baseline 점수
├── plot.py                         # 다중 실험 비교 플롯 (upstream)
├── CLAUDE.md                       # Claude Code 에이전트 설정
├── GLOBAL_RULES.md                 # 워크플로우 규칙
├── MANUAL.md                       # 이 파일
└── project_summary.md              # 프로젝트 진행 요약
```

---

## 8. 알려진 이슈 및 설계 결정

### 8.1 exp002 학습 결과 요약 (1.1M 스텝)

| 항목 | 값 |
|------|---|
| 최근 500 에피소드 평균 점수 | **10.18** / 22 |
| 최고 점수 | 14.1 |
| 점수 10 이상 비율 | 72.4% |
| 에피소드당 평균 사망 | 5.48회 (step 166 중앙값) |
| Policy FPS | 9.6 |
| GPU 연산 점유율 | 85% |

### 8.2 메트릭 해석 기준

| 메트릭 | 정상 | 주의 | 위험 |
|--------|------|------|------|
| `train/loss/image` | < 50 | 50~150 | > 150 |
| `train/loss/dyn` | 안정 유지 | 지속 상승 | > 20 |
| `train/loss/rew` | < 0.5 | 0.5~1.5 | > 1.5 |
| `train/opt/grad_norm` | < 100 | 100~500 | > 500 |
| `train/ent/action` | > 0.2 | 0.1~0.2 | < 0.1 (과수렴) |
| `replay/replay_ratio` | ~목표값 | ±20% | ±50% 이상 |

- **`dyn` 손실 증가**: 에이전트가 다양한 상태를 경험할수록 KL 발산이 커지는 경향. 학습 자체는 정상일 수 있으나 지속 증가 시 학습률 상향 검토.
- **`policy` 손실 ≈ 0**: DreamerV3의 정상 거동. imagined rollout 위에서 학습되고 advantage normalization이 적용되어 그래디언트가 작음.
- **`rand/action`**: 초기 높은 탐색 후 안정화. 후기에 다시 증가하면 정책 불안정 신호.

### 8.3 설계 결정 사항

| 결정 | 선택 | 이유 |
|------|------|------|
| TensorBoard 연동 | `tboutput.py` 자체 구현 | TF 설치 없이 동작. `tensorboard` 패키지만으로 event 파일 직접 기록 |
| replay 버퍼 용량 | 400K (이어 학습부터) | step당 30KB × 5M = 150GB 불가. 30GB 머신 기준 400K ≈ 12GB |
| openloop 이미지 추출 | tensor 섹션 직접 파싱 + GIF 합성 | TF events에서 images가 아닌 tensors 섹션에 저장됨 |
| 실험 관리 | YAML + 런처 스크립트 분리 | 재현성 확보, git으로 실험 설정 추적 가능 |

---

## 9. 트러블슈팅

### RAM 부족 / OOM

```bash
# replay 버퍼 용량 축소 (가장 효과적)
replay.size: 400000   # 실험 YAML에 추가

# 더 작은 GPU 프리셋으로 전환
--configs crafter crafter_gpu8   # 대신 crafter_gpu16

# batch_size 직접 축소
--batch_size=8
```

replay 버퍼 RAM 계산: `replay.size × 30KB`. 30GB 머신에서는 400K(12GB)가 안전 상한이다.

### `[TBOutput] skip ...: has no attribute 'TensorProto'`

`summary_pb2`에 `TensorProto`가 없어 발생. `dashboard/tboutput.py`의 `_make_value()`에서 올바른 모듈을 임포트해야 한다 (수정됨):

```python
# 수정 전 (오류)
from tensorboard.compat.proto import summary_pb2
tensor = summary_pb2.TensorProto(...)

# 수정 후 (정상)
from tensorboard.compat.proto import summary_pb2, tensor_pb2
tensor = tensor_pb2.TensorProto(...)
```

### openloop_images 디렉토리는 생기지만 파일이 없음

`report/openloop/image`가 TF events의 `tensors` 섹션에 저장되어 있어 발생 (수정됨). `visualize_metrics.py`를 최신 버전으로 사용한다:

```bash
python scripts/visualize_metrics.py --logdir ./logdir/exp002_crafter_s25m --images-only
# 정상: "텐서 이미지 저장: report/openloop/image (150장, 50스텝)"
```

### JAX GPU 미인식

```bash
python -c "import jax; print(jax.devices())"
# [CpuDevice(id=0)] 출력 시 CUDA/cuDNN 버전 확인
pip install --upgrade "jax[cuda12]"
```

### Crafter 환경 로드 실패

```bash
pip install crafter
# 또는
pip install -r requirements.txt
```

### Atari 환경 버전 충돌

```bash
pip install "ale_py==0.8.1"   # requirements.txt 핀 버전 사용
```

### metrics.jsonl이 비어있거나 업데이트가 느림

`run.log_every` 주기가 길거나 학습 초기일 수 있다. 기본값 120초를 단축한다:

```yaml
run.log_every: 30
```

### achievement 메트릭이 metrics.jsonl에 없음

`env.crafter.logs: False`(기본값)이면 achievement 데이터가 수집되지 않는다. 실험 YAML에 추가한다:

```yaml
env.crafter.logs: True
```

### 이어 학습 초기에 replay_ratio가 낮음

정상 동작이다. 버퍼가 비어있는 상태에서 재시작하면 `replay.size`만큼 스텝이 쌓일 때까지 ratio가 낮다. 400K 설정 기준 약 40분 후 목표값(512)에 수렴한다.
