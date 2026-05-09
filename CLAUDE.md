# Agent Configuration

## 핵심 규칙
이 프로젝트의 모든 작업은 **`GLOBAL_RULES.md`의 지침을 따른다**.
작업 시작 전 반드시 `GLOBAL_RULES.md`를 읽을 것.

## 실행 환경
- Python 실행파일: `~/dreamer/bin/python`
- 가상환경 활성화: `source ~/dreamer/bin/activate`

## 코드베이스 구조

```
dreamerv3/                      # 프로젝트 루트
├── dreamerv3/                  # 핵심 알고리즘
│   ├── agent.py                # Agent (Encoder/Decoder/Actor-Critic 통합)
│   ├── rssm.py                 # RSSM 월드 모델
│   ├── main.py                 # 학습 진입점 (script 분기: train/eval/parallel)
│   └── configs.yaml            # 전체 하이퍼파라미터 (GPU 프리셋 포함)
│
├── embodied/                   # RL 인프라 라이브러리
│   ├── core/                   # 기반 컴포넌트
│   │   ├── driver.py           # 환경-에이전트 루프
│   │   ├── replay.py           # 경험 리플레이 버퍼
│   │   ├── streams.py          # 배치 스트림 (Stateless, Consec)
│   │   ├── selectors.py        # 리플레이 샘플링 전략 (Uniform/Priority/Recency)
│   │   └── wrappers.py         # 환경 래퍼 (NormalizeAction, ClipAction 등)
│   ├── envs/                   # 환경 어댑터
│   │   ├── crafter.py          # Crafter (현재 실험 대상)
│   │   ├── atari.py            # Atari
│   │   ├── dmc.py              # DeepMind Control Suite
│   │   └── ...                 # dmlab, minecraft, loconav, procgen 등
│   ├── jax/                    # JAX 학습 유틸리티
│   │   ├── agent.py            # JAX Agent 베이스
│   │   ├── nets.py             # 신경망 레이어
│   │   ├── heads.py            # MLPHead 등 출력 헤드
│   │   ├── opt.py              # 옵티마이저 (AGC, schedule)
│   │   └── transform.py        # JIT/병렬화 변환
│   ├── run/                    # 학습 루프 스크립트
│   │   ├── train.py            # 단일 프로세스 학습
│   │   ├── train_eval.py       # 학습+평가 동시 실행
│   │   ├── eval_only.py        # 평가 전용
│   │   └── parallel.py         # 분산/병렬 실행
│   └── tests/                  # 유닛 테스트
│
├── experiments/                # 실험 정의 YAML
│   ├── exp001_crafter_s12m.yaml  # size12m / RTX 3080 (8~12GB)
│   ├── exp002_crafter_s25m.yaml  # size25m / RTX 3090 (16GB) ← 현재 실행 중
│   └── exp_template.yaml
│
├── scripts/
│   └── run_experiment.py       # YAML → dreamer_main() 런처
│
├── dashboard/                  # 시각화 서버
│   ├── tboutput.py             # TF-free TensorBoard 기록 모듈
│   ├── server.py               # 대시보드 웹 서버
│   └── reader.py               # metrics.jsonl 리더
│
├── logdir/                     # 학습 결과 (git 제외)
│   └── exp002_crafter_s25m/    # 체크포인트, metrics.jsonl, scores.jsonl
│
├── scores/                     # 공식 벤치마크 점수 (baselines)
├── GLOBAL_RULES.md             # 작업 워크플로우 규칙 (필독)
├── project_summary.md          # 프로젝트 진행 요약
└── requirements.txt
```
