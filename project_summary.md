# DreamerV3 실험 환경 구축 — Project Summary

> **목적**: DreamerV3 공개 코드베이스를 소비자급 GPU(RTX 3080/3090)에서 효율적으로 실험할 수 있도록 환경 정비 및 Crafter 벤치마크 학습 실행
> **기간**: 2026-04-20 ~ 진행 중
> **최종 업데이트**: 2026-04-30

---

## 1. 프로젝트 개요

- **배경**: Hafner et al. (Nature 2025)의 DreamerV3 — 고정 하이퍼파라미터로 다양한 도메인을 마스터하는 월드 모델 기반 RL 알고리즘. 공개 레포를 로컬 GPU 환경에 맞게 실험 세팅.
- **목표**: (1) GPU 메모리 제약에 맞는 모델 크기 프리셋 추가, (2) 실험 관리 자동화 스크립트 구축, (3) TensorBoard 시각화 파이프라인 연결, (4) Crafter 환경에서 학습 재현
- **주요 사용자/수혜자**: 개인 연구 목적 — DreamerV3 알고리즘 이해 및 실험 반복 효율화

---

## 2. 설계 및 구현 과정

### 2.1 설계 단계

| 단계 | 내용 | 판단 근거 |
|------|------|-----------|
| GPU 프리셋 설계 | `size12m`(8~12GB), `size25m`(16GB) 프리셋 정의 | 논문 기본 `size200m`은 고사양 GPU 필요 — 소비자급 RTX로 실험 가능한 최대 크기 선택 |
| 실험 관리 구조 | YAML 기반 실험 파일 + 런처 스크립트 분리 | 커맨드라인 플래그 반복 입력 오류 방지 및 실험 재현성 확보 |
| 로깅 방식 | TensorBoard(`tb`) 출력 모듈 별도 구현 | `elements`의 기본 TensorBoardOutput은 TensorFlow 의존성 필요 — tensorflow-free 대안 자체 구현 |
| 워크플로우 규칙 | GLOBAL_RULES.md로 파일 관리 9개 규칙 정의 | 분석→검토→산출물 3단계 파이프라인, xlsx 로그 의무화 |

### 2.2 구현 단계

| 구현 항목 | 방법/도구 | 완료 여부 |
|----------|----------|----------|
| GPU 프리셋 추가 | `configs.yaml`에 `crafter_gpu8`, `crafter_gpu16` 블록 추가 | ✅ |
| 실험 런처 | `scripts/run_experiment.py` — YAML 파싱 후 `dreamer_main()` 호출 | ✅ |
| 실험 YAML | `experiments/exp001_crafter_s12m.yaml`, `exp002_crafter_s25m.yaml` | ✅ |
| TBOutput 모듈 | `dashboard/tboutput.py` — tensorflow 없이 TF event 파일 직접 기록 | ✅ |
| exp002 학습 완주 | `crafter_gpu16` 프리셋, size25m, 1.1M 스텝 완료 | ✅ |
| 시각화 스크립트 | `scripts/visualize_metrics.py` — 그래프 5종 + openloop GIF 생성 | ✅ |
| Action-Reward 로그 | `scripts/action_reward_log.py` — replay 버퍼에서 보상/패널티 이벤트 추출 | ✅ |
| 사용 매뉴얼 | `MANUAL.md` — 환경설정부터 시각화·트러블슈팅까지 전체 가이드 | ✅ |
| 이어 학습 설정 | `experiments/exp002_crafter_s25m_cont.yaml` — 하이퍼파라미터 권고 반영 | ✅ |

### 2.3 테스트 및 검증

- `--dry-run` 플래그로 런처 YAML 파싱/argv 변환 검증
- `debug` config로 소규모 학습 루프 동작 확인
- exp002 완주: 1.1M 스텝, 최종 평균 점수 10.18 (최근 500 에피소드 기준)
- `scripts/visualize_metrics.py` — 5종 그래프 + 50프레임 openloop GIF 정상 생성 확인
- `scripts/action_reward_log.py` — 380K 스텝 분석, 이벤트 분류 정상 동작 확인
- `dashboard/tboutput.py` TensorProto 버그 수정 후 string 값 기록 정상 확인

---

## 3. 겪었던 문제점

| # | 문제 | 원인 | 영향 |
|---|------|------|------|
| 1 | `elements` TensorBoardOutput이 TF 의존성 필요 | upstream이 tensorflow를 전제로 설계됨 | TB 시각화 불가 — 별도 모듈 구현 필요 |
| 2 | upstream 병렬 드라이버 인수 버그 | `parallel driver argument` 오류 (commit `bfcdfc1`) | `parallel` 스크립트 실행 시 크래시 |
| 3 | 소비자 GPU 메모리 한계 | 기본값이 `size200m` (>40GB VRAM 상정) | batch_size/모델 크기 조정 없이 OOM |
| 4 | Atari 환경 버전 충돌 | `ale_py` 버전 비호환 | Atari 환경 로드 실패 |
| 5 | `visualize_metrics.py` openloop 파일 미생성 | `report/openloop/image`가 TF events의 `images`가 아닌 `tensors` 섹션에 저장됨. 코드에서 `tensor_tags`를 탐지만 하고 처리 로직 없음 | openloop_images 디렉토리는 생기지만 내부 파일 없음 |
| 6 | `tboutput.py` 반복 경고 출력 | `TensorProto`가 `summary_pb2`가 아닌 `tensor_pb2`에 위치. `summary_pb2.TensorProto` 참조 시 AttributeError 발생 | `usage/nvsmi/output`, `timer` 등 string 값이 TensorBoard에 기록되지 않음 |
| 7 | replay 버퍼 RAM 초과 | `replay.size: 5M`으로 설정 시 step당 ~30KB(RSSM 상태 포함) × 1.1M = 30.5GB 소비. 총 RAM 30.1GB 초과 | 가용 RAM 0.1GB 미만, 스왑 의존, OOM 위험 |

---

## 4. 극복 방법

| # | 문제 (연결) | 해결 방법 | 결과 |
|---|------------|----------|------|
| 1 | TF 의존성 | `dashboard/tboutput.py` 독립 구현 — `tensorboard` 패키지만 사용해 event 파일 직접 기록 | TB 시각화 정상 작동 |
| 2 | 병렬 드라이버 버그 | upstream commit `bfcdfc1` 패치 반영 (`embodied/core/driver.py`) | parallel 스크립트 정상화 |
| 3 | GPU 메모리 | `size12m`/`size25m` 프리셋 + `batch_size` 축소 (8/16) + `gpuflags: True` | RTX 3080/3090에서 안정 실행 |
| 4 | Atari 버전 충돌 | `requirements.txt` 및 Dockerfile에 `ale_py` 버전 핀 (commit `7949c3c`, `ec433ce`) | Atari 환경 로드 정상화 |
| 5 | openloop 이미지 미생성 | TF events tensor 구조 분석 (`string_val[0]=width`, `[1]=height`, `[2:]`=PNG 3장). `extract_tf_images()`에 tensor 처리 로직 추가. PNG 3장을 가로로 이어붙여 50프레임 GIF 생성 | openloop 150장 PNG + 6.8MB GIF 정상 생성 |
| 6 | TensorProto 오류 | `dashboard/tboutput.py`의 `_make_value()`에서 `summary_pb2.TensorProto` → `tensor_pb2.TensorProto`로 수정 (올바른 모듈 임포트) | string 값 정상 기록, 경고 출력 없음 |
| 7 | replay RAM 초과 | `exp002_crafter_s25m_cont.yaml`에 `replay.size: 400000` 적용 (5M→400K). 400K × 30KB ≈ 12GB로 축소 | RAM 사용량 정상화 예상 |

---

## 5. 개선점 및 교훈

### 5.1 기술적 개선점
- `tboutput.py`의 히스토그램/비디오 경로 미검증 → scalar, string, image, GIF 모두 확인됨 (이슈 해소)
- replay 버퍼 capacity 설정 시 `step당 바이트 × capacity`로 RAM 사전 추정 필수 — RSSM 상태 포함 시 step당 ~30KB

### 5.2 프로세스 개선점
- `0.FilesUpdate.xlsx` / `1.PromptsUpdate.xlsx` 로그 파일이 아직 openpyxl로 생성되지 않은 상태 — GLOBAL_RULES.md Rule 4/8 미이행
- 실험 결과를 `experiments/` YAML과 연결하는 결과 기록 컨벤션 부재 (점수, 완료 스텝, 메모 등)

### 5.3 핵심 교훈 (Key Takeaways)
1. upstream 의존성(TF, ale_py)은 버전을 핀하지 않으면 환경 변화에 취약 — `requirements.txt`와 `Dockerfile`을 항상 함께 업데이트
2. 소비자 GPU 실험 시 모델 크기 프리셋을 사전 정의해두면 실험 반복 속도가 크게 향상됨
3. tensorflow-free TensorBoard 기록은 `tensorboard.summary.writer.event_file_writer.EventFileWriter`로 구현 가능 — TF 없이도 동일한 시각화 활용 가능
4. TF event proto 모듈은 역할별로 분리됨 — `Summary`/`SummaryMetadata`는 `summary_pb2`, `TensorProto`는 `tensor_pb2`에서 임포트
5. TF events의 openloop 이미지는 `images` 섹션이 아닌 `tensors` 섹션에 저장됨 — EventAccumulator 태그 확인 후 `Tensors()` API로 접근해야 함

---

## 6. 현재 상태 및 다음 단계

**현재 상태**: 🔄 exp002 이어 학습 진행 예정 (1.1M → 2M 스텝)

### exp002 학습 결과 요약 (1.1M 스텝 기준)

| 항목 | 값 |
|------|---|
| 총 에피소드 | 5,535 |
| 최근 500 에피소드 평균 점수 | **10.18** |
| 최고 점수 | 14.1 |
| 점수 10 이상 비율 | 72.4% |
| Policy FPS | 9.6 |
| GPU 연산 점유율 | 85% |
| 에피소드당 평균 사망 | 5.48회 |

### 남은 작업
- [ ] exp002 이어 학습 완주 (2M 스텝, `exp002_crafter_s25m_cont.yaml`)
- [ ] 이어 학습 후 achievement별 달성률 분석 (`env.crafter.logs: True` 적용됨)
- [ ] 2M 스텝 기준 Crafter score 리포트 작성 (baselines.yaml과 비교)
- [ ] exp001_crafter_s12m 실행 및 size12m vs size25m 성능 비교
- [ ] `0.FilesUpdate.xlsx` / `1.PromptsUpdate.xlsx` GLOBAL_RULES 준수 초기화

### 알려진 이슈
- exp002 이어 학습 시 replay 버퍼 재구축 시간 약 40분 소요 (400K 스텝 채울 때까지 train_ratio 저하)
- stone/iron-tier 행동(`make_stone_pickaxe` 0.72%, `make_iron_pickaxe` 0.83%) 과소 탐색 → `actent: 5e-4`로 완화 예정

---

## 핵심 설계 결정 (Key Decisions)

| 결정 | 선택한 방법 | 기각한 대안 | 이유 |
|------|------------|------------|------|
| 모델 크기 프리셋 | `size12m`(12M param) / `size25m`(25M param) | 논문 기본 `size200m` | 소비자 GPU VRAM 8~16GB 한계 — OOM 없이 실험 가능한 최대 크기 |
| TensorBoard 연동 | `tboutput.py` 자체 구현 (TF-free) | `elements.TensorBoardOutput` 사용 | TensorFlow 설치 없이도 동작해야 함 — `tensorboard` 패키지만으로 event 파일 직접 기록 |
| 실험 관리 | YAML + 런처 스크립트 분리 | 커맨드라인 플래그 직접 입력 | 실험 재현성 및 설정 버전 관리 — git으로 실험 설정 추적 가능 |
| 로거 출력 (GPU 프리셋) | `jsonl + tb` | `jsonl + scope` (upstream 기본) | scope viewer 별도 설치 없이 TB로 시각화 — 더 범용적인 툴 |
| openloop 이미지 추출 | tensor 섹션 직접 파싱 + GIF 합성 | TensorBoard UI 직접 사용 | 스크립트 자동화 및 오프라인 분석 가능 |
| replay 버퍼 용량 | `400K` (이어 학습부터 적용) | 기존 `5M` | RAM 30GB 머신에서 step당 30KB × 5M = 150GB 불가 — 400K × 30KB ≈ 12GB로 안전 |

---

## 7. 참고 자료 및 산출물

| 유형 | 파일/링크 | 설명 |
|------|----------|------|
| 논문 | arxiv 2301.04104 | Hafner et al. DreamerV3 (Nature 2025) |
| 핵심 코드 | `dreamerv3/agent.py` | Agent, RSSM Encoder/Decoder 통합 |
| 핵심 코드 | `dreamerv3/rssm.py` | RSSM 월드 모델 구현 |
| 설정 | `dreamerv3/configs.yaml` | 모든 실험 config (GPU 프리셋 포함) |
| 실험 정의 | `experiments/exp002_crafter_s25m.yaml` | 1.1M 스텝 완주 실험 |
| 실험 정의 | `experiments/exp002_crafter_s25m_cont.yaml` | 이어 학습 (1.1M→2M, 권고 HP 반영) |
| 런처 | `scripts/run_experiment.py` | YAML → dreamer_main() 자동 변환 실행 |
| 시각화 | `scripts/visualize_metrics.py` | 그래프 5종 + openloop GIF 생성 |
| 보상 로그 | `scripts/action_reward_log.py` | replay 버퍼에서 action별 보상/패널티 집계 |
| TBOutput | `dashboard/tboutput.py` | TF-free TensorBoard 기록 모듈 (TensorProto 버그 수정됨) |
| 매뉴얼 | `MANUAL.md` | 환경 설정·실험 실행·시각화·트러블슈팅 전체 가이드 |
| 워크플로우 규칙 | `GLOBAL_RULES.md` | 파일 관리 9개 규칙 (분석→검토→산출물) |
| 로그 | `logdir/exp002_crafter_s25m/` | 체크포인트, metrics.jsonl, scores.jsonl, openloop GIF |
