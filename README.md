# DreamerV3 Crafter Benchmark

DreamerV3 기반 Crafter 환경 벤치마크 프로젝트.  
RTX 3090 (16 GB VRAM) / WSL2 (Ubuntu 24.04) 환경에서 25M 파라미터 모델로 학습합니다.

## 현재 결과

| 실험 | Steps | Score (최근 100ep) | 비고 |
|------|-------|-------------------|------|
| exp002_crafter_s25m | 3M | **13.0** | 최고 17.1, 학습 중 |

Wood·Stone tier 달성, Iron tier 돌파 진행 중.

## 프로젝트 구조

```
dreamerv3/
├── dreamerv3/          # 핵심 알고리즘 (Agent, RSSM, Configs)
├── embodied/           # RL 인프라 (Driver, Replay, Wrappers)
├── experiments/        # 실험 정의 YAML
├── scripts/            # 실험 런처, 시각화 유틸
├── dashboard/          # 웹 대시보드 (metrics 시각화 + TensorBoard 연동)
├── logdir/             # 학습 결과 (git 제외 — metrics.jsonl, scores.jsonl 제외)
└── scores/             # 벤치마크 유틸 (json.gz 베이스라인 데이터 git 제외)
```

## 환경 설정

**요구 사항:** Python 3.11+, CUDA 12.x, NVIDIA GPU (VRAM 8 GB 이상)

```sh
# 가상환경 생성 및 패키지 설치
python -m venv ~/dreamer
source ~/dreamer/bin/activate
pip install -U -r requirements.txt
```

### GPU 프리셋

`dreamerv3/configs.yaml`에 정의된 Consumer GPU 프리셋:

| 프리셋 | VRAM | 파라미터 수 | 권장 GPU |
|--------|------|------------|----------|
| `crafter_gpu8` | 8–12 GB | ~12M | RTX 3080 |
| `crafter_gpu16` | 14–16 GB | ~25M | RTX 3090 / 4080 |

## 실험 실행

실험 설정은 `experiments/` 디렉토리의 YAML 파일로 관리합니다.

```sh
source ~/dreamer/bin/activate

# 드라이런 (설정 확인)
python scripts/run_experiment.py experiments/exp002_crafter_s25m.yaml --dry-run

# 학습 실행
python scripts/run_experiment.py experiments/exp002_crafter_s25m.yaml
```

이어 학습은 동일한 `--logdir`을 지정하면 체크포인트를 자동으로 재개합니다:

```sh
python scripts/run_experiment.py experiments/exp002_crafter_s25m_260509.yaml
```

## 대시보드

학습 진행 상황을 웹 브라우저에서 실시간으로 확인합니다.

```sh
# WSL 터미널에서 실행
source ~/dreamer/bin/activate
bash dashboard/run.sh --logdir ./logdir --port 7860

# Windows CMD에서 실행 (WSL2 TensorBoard 자동 연동)
python \\wsl.localhost\Ubuntu-24.04\home\user\dreamerv3\dashboard\server.py \
  --logdir \\wsl.localhost\Ubuntu-24.04\home\user\dreamerv3\logdir \
  --port 7860
```

브라우저에서 `http://localhost:7860` 접속.

## 학습 진단

```sh
python dashboard/diagnose.py --logdir ./logdir --run exp002_crafter_s25m
```

## 주요 설정 팁

- 전체 설정 옵션은 `dreamerv3/configs.yaml` 참조. dot notation으로 오버라이드 가능:  
  `--agent.opt.lr=4e-5`
- **RAM 주의**: 기본 `replay.size=5000000`은 ~150 GB 필요.  
  RTX 3090 환경(32 GB RAM)에서는 `replay.size: 600000` 권장 (~18 GB).
- Achievement 별 달성률 로깅: `--env.crafter.logs=True`
- `--jax.platform cpu`로 CPU 실행 가능 (테스트용).
- `debug` config 블록으로 네트워크·배치 크기를 줄여 빠른 반복 가능:  
  `--configs crafter debug`

## 원본 논문

```bibtex
@article{hafner2025dreamerv3,
  title={Mastering diverse control tasks through world models},
  author={Hafner, Danijar and Pasukonis, Jurgis and Ba, Jimmy and Lillicrap, Timothy},
  journal={Nature},
  pages={1--7},
  year={2025},
  publisher={Nature Publishing Group}
}
```

- [논문 (arXiv)](https://arxiv.org/pdf/2301.04104)
- [원본 저장소](https://github.com/danijar/dreamerv3)
