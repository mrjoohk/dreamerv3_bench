#!/usr/bin/env python3
"""
DreamerV3 학습 진단 CLI.

사용법:
  python dashboard/diagnose.py --logdir ./logdir
  python dashboard/diagnose.py --logdir ./logdir --run exp002_crafter_s25m
  python dashboard/diagnose.py --logdir ./logdir --window 100
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from dashboard.reader import MetricsReader

# ── 임계값 정의 ──────────────────────────────────────────────────────────────
# 각 항목: (warn_op, warn_val, danger_op, danger_val, direction, label)
#   op: '>' | '<' | 'rise' (지속 상승 추세) | 'fall' (지속 하락 추세) | 'nonzero'
#   direction: '↓좋음' | '↑좋음' | '→안정'
THRESHOLDS = {
    # ── 섹션 1: 월드 모델 ──────────────────────────────────────────────────
    'train/loss/image':  ('>', 50,   '>',  150,  '↓좋음', '이미지 재구성 손실'),
    'train/loss/rew':    ('>', 0.5,  '>',  1.5,  '↓좋음', '보상 예측 손실'),
    'train/loss/con':    ('>', 0.5,  '>',  1.0,  '↓좋음', '에피소드 종료 예측 손실'),
    'train/loss/dyn':    ('rise', None, '>',  20.0, '→안정', 'KL 손실(동적)'),
    'train/loss/rep':    ('rise', None, '>',  20.0, '→안정', 'KL 손실(표현)'),
    # ── 섹션 2: 정책 / 가치 ───────────────────────────────────────────────
    'train/loss/policy': ('>', 0.05, '>',  0.2,  '↓좋음', '정책 손실'),
    'train/loss/value':  ('rise', None, '>',  8.0,  '→안정', '가치 함수 손실'),
    'train/loss/repval': ('rise', None, '>',  8.0,  '→안정', '리플레이 가치 손실'),
    'train/ent/action':  ('<', 0.1,  '<',  0.02, '→안정', '정책 엔트로피(행동)'),
    'train/rand/action': ('<', 0.05, '<',  0.01, '→안정', '정책 무작위성'),
    # ── 섹션 3: 그래디언트 ─────────────────────────────────────────────────
    'train/opt/grad_norm':     ('>', 300,  '>',  1000, '↓후안정', '그래디언트 노름'),
    'train/opt/grad_overflow': ('nonzero', None, 'nonzero', None, '=0', '그래디언트 오버플로우'),
    'train/opt/update_rms':    ('rise', None, None, None, '→안정', '파라미터 업데이트 RMS'),
    # ── 섹션 4: 학습 진행 ──────────────────────────────────────────────────
    'train/rew':             ('fall', None, None, None, '↑좋음', '상상 보상 평균'),
    'replay/replay_ratio':   ('>', 624,  '<',  416,  '→안정', '리플레이 비율 (목표 520)'),
    # ── 섹션 5: 시스템 리소스 ──────────────────────────────────────────────
    'fps/train':                          ('fall', None, None, None, '→안정', '학습 FPS'),
    'usage/nvsmi/compute_avg/gpu0':       ('<', 0.7,  '<',  0.4,  '↑좋음', 'GPU 연산 사용률'),
    'usage/psutil/total_ram_frac':        ('>', 0.85, '>',  0.95, '→안정', 'RAM 사용률'),
}

SECTIONS = [
    ('월드 모델 손실', [
        'train/loss/image', 'train/loss/rew', 'train/loss/con',
        'train/loss/dyn', 'train/loss/rep',
    ]),
    ('정책 / 가치 함수', [
        'train/loss/policy', 'train/loss/value', 'train/loss/repval',
        'train/ent/action', 'train/rand/action',
    ]),
    ('그래디언트 건강도', [
        'train/opt/grad_norm', 'train/opt/grad_overflow', 'train/opt/update_rms',
    ]),
    ('학습 진행도', [
        'train/rew', 'replay/replay_ratio',
    ]),
    ('시스템 리소스', [
        'fps/train',
        'usage/nvsmi/compute_avg/gpu0',
        'usage/psutil/total_ram_frac',
    ]),
]

DANGER_ADVICE = {
    'train/opt/grad_norm':     '→ agc 값 낮추기 (0.3→0.1) 또는 lr 낮추기 (4e-5→1e-5)',
    'train/opt/grad_overflow': '→ compute_dtype을 bfloat16으로 확인, lr 낮추기',
    'train/loss/image':        '→ enc/dec depth 또는 deter 크기 확인, warmup 부족 여부 점검',
    'train/loss/dyn':          '→ free_nats 값 높이기, deter 크기 축소 검토',
    'train/loss/rep':          '→ free_nats 값 높이기, rep loss_scale 낮추기 (0.1→0.05)',
    'train/loss/value':        '→ value lr 별도 낮추기, slowvalue rate 낮추기 (0.02→0.01)',
    'train/ent/action':        '→ actent 계수 높이기 (3e-4→1e-3), 탐험 부족 의심',
    'train/rand/action':       '→ actent 계수 높이기, 정책 붕괴 가능성 점검',
    'usage/psutil/total_ram_frac': '→ replay buffer size 줄이기, batch_size 줄이기',
    'usage/nvsmi/compute_avg/gpu0': '→ batch_size 늘리기, jax.gpuflags 활성화 확인',
}


# ── 유틸 ──────────────────────────────────────────────────────────────────────

def _slope(series, n):
    """마지막 n개 포인트의 선형 추세 기울기 (정규화). series: [[step, val], ...]"""
    pts = series[-n:] if len(series) >= n else series
    if len(pts) < 3:
        return 0.0
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    x0, y0 = xs[0], ys[0]
    # 간단한 최소제곱 기울기
    n_ = len(xs)
    sx = sum(x - x0 for x in xs)
    sy = sum(y - y0 for y in ys)
    sxx = sum((x - x0) ** 2 for x in xs)
    sxy = sum((x - x0) * (y - y0) for x, y in zip(xs, ys))
    denom = n_ * sxx - sx * sx
    if denom == 0:
        return 0.0
    slope = (n_ * sxy - sx * sy) / denom
    # y 범위 대비 정규화
    yrange = max(ys) - min(ys) + 1e-8
    return slope / yrange * (xs[-1] - xs[0] + 1e-8)


def _trend_label(slope_norm):
    if slope_norm > 0.05:
        return '↑상승'
    elif slope_norm < -0.05:
        return '↓하락'
    else:
        return '→안정'


def _eval_status(key, val, slope_norm):
    """(status_str, is_warn, is_danger) 반환"""
    if key not in THRESHOLDS:
        return '   OK', False, False
    warn_op, warn_val, danger_op, danger_val, _, _ = THRESHOLDS[key]

    def _check(op, threshold, v, s):
        if op is None:
            return False
        if op == '>':
            return v > threshold
        if op == '<':
            return v < threshold
        if op == 'rise':
            return s > 0.15
        if op == 'fall':
            return s < -0.15
        if op == 'nonzero':
            return v != 0
        return False

    is_danger = _check(danger_op, danger_val, val, slope_norm)
    is_warn = (not is_danger) and _check(warn_op, warn_val, val, slope_norm)

    if is_danger:
        return '🚨 DANGER', False, True
    if is_warn:
        return '⚠️  WARN  ', True, False
    return '✅ OK    ', False, False


# ── 출력 ──────────────────────────────────────────────────────────────────────

W = 100

def _hr(char='─'):
    print(char * W)

def _header(title):
    _hr('═')
    print(f'  {title}')
    _hr('═')

def _section(title):
    print()
    _hr()
    print(f'  ▶ {title}')
    _hr()
    print(f'  {"메트릭":<42} {"현재값":>12} {"추세":>6}  {"상태"}')
    _hr('·')


def print_row(key, val, series, window):
    if key not in THRESHOLDS:
        label = key
        direction = ''
    else:
        _, _, _, _, direction, label = THRESHOLDS[key]

    slope = _slope(series, window) if series else 0.0
    trend = _trend_label(slope)
    status, _, _ = _eval_status(key, val, slope)

    val_str = f'{val:.4g}' if isinstance(val, float) else str(val)
    print(f'  {label:<42} {val_str:>12} {trend:>6}  {status}   [{direction}]')
    return status


def _read_scores(logdir, run):
    path = Path(logdir) / run / 'scores.jsonl'
    if not path.exists():
        return []
    scores = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
            scores.append(row.get('episode/score', 0))
        except Exception:
            pass
    return scores


# ── 메인 ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description='DreamerV3 학습 진단')
    parser.add_argument('--logdir', default='./logdir', help='logdir 경로')
    parser.add_argument('--run', default=None, help='실행 이름 (없으면 최신 run 자동 선택)')
    parser.add_argument('--window', type=int, default=50, help='추세 계산 윈도우 (데이터포인트 수)')
    args = parser.parse_args()

    reader = MetricsReader(Path(args.logdir))
    runs = reader.list_runs()
    if not runs:
        print(f'[오류] {args.logdir} 에서 실행 결과를 찾을 수 없습니다.')
        sys.exit(1)

    if args.run:
        run = args.run
    else:
        run = runs[0]['name']

    data = reader.read_metrics(run, smooth=1)
    latest = reader.get_latest(run)
    metrics_series = data['metrics']
    current = latest['values']
    last_step = latest['step']

    _header(f'DreamerV3 학습 진단  ─  run: {run}  (step {last_step:,})')

    warn_keys = []
    danger_keys = []

    for section_title, keys in SECTIONS:
        _section(section_title)
        for key in keys:
            val = current.get(key)
            series = metrics_series.get(key, [])
            if val is None:
                print(f'  {"(데이터 없음) " + key:<42} {"—":>12}')
                continue
            slope = _slope(series, args.window) if series else 0.0
            status_str, is_warn, is_danger = _eval_status(key, val, slope)
            trend = _trend_label(slope)
            _, _, _, _, direction, label = THRESHOLDS.get(key, (None,)*4 + ('', key))
            val_str = f'{val:.4g}' if isinstance(val, float) else str(val)
            print(f'  {label:<42} {val_str:>12} {trend:>6}  {status_str}   [{direction}]')
            if is_danger:
                danger_keys.append(key)
            elif is_warn:
                warn_keys.append(key)

    # 에피소드 점수 섹션 (별도 처리)
    scores = _read_scores(args.logdir, run)
    print()
    _hr()
    print('  ▶ 에피소드 점수')
    _hr()
    if scores:
        recent = scores[-100:]
        avg_recent = sum(recent) / len(recent)
        avg_all = sum(scores) / len(scores)
        trend_score = '↑상승' if avg_recent > avg_all * 1.05 else ('↓하락' if avg_recent < avg_all * 0.95 else '→안정')
        print(f'  {"에피소드 점수 (최근 100 평균)":<42} {avg_recent:>12.2f} {trend_score:>6}')
        print(f'  {"에피소드 점수 (전체 평균)":<42} {avg_all:>12.2f}')
        print(f'  {"총 에피소드 수":<42} {len(scores):>12,}')
        if avg_recent <= 0:
            warn_keys.append('episode/score')
    else:
        print('  (scores.jsonl 없음)')

    # ── 종합 판정 ──────────────────────────────────────────────────────────
    print()
    _hr('═')
    print('  ▶ 종합 판정')
    _hr('═')

    if danger_keys:
        print(f'  🚨 학습 중단 검토  — DANGER {len(danger_keys)}개, WARNING {len(warn_keys)}개')
        print()
        print('  [DANGER 항목 및 권장 조치]')
        for key in danger_keys:
            _, _, _, _, _, label = THRESHOLDS.get(key, (None,)*5 + (key,))
            advice = DANGER_ADVICE.get(key, '→ 해당 메트릭 추세를 상세 확인하세요.')
            print(f'    • {label}')
            print(f'      {advice}')
    elif warn_keys:
        print(f'  ⚠️  모니터링 강화  — WARNING {len(warn_keys)}개')
        print()
        print('  [WARNING 항목]')
        for key in warn_keys:
            _, _, _, _, _, label = THRESHOLDS.get(key, (None,)*5 + (key,))
            print(f'    • {label}')
        print()
        print('  권장: 추이를 계속 관찰하되 즉각적인 중단은 불필요합니다.')
    else:
        print('  ✅ 계속 학습  — 모든 지표 정상 범위')

    _hr('═')
    print()


if __name__ == '__main__':
    main()
