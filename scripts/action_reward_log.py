#!/usr/bin/env python3
"""
replay buffer에서 action-reward/penalty 이벤트를 추출해 로그를 출력한다.

사용법:
  python scripts/action_reward_log.py --logdir ./logdir/exp002_crafter_s25m
  python scripts/action_reward_log.py --logdir ./logdir/exp002_crafter_s25m --chunks 200
  python scripts/action_reward_log.py --logdir ./logdir/exp002_crafter_s25m --out reward_log.csv
"""

import argparse
import csv
import pathlib
import sys

import numpy as np

ACTION_NAMES = [
    "noop", "move_left", "move_right", "move_up", "move_down", "do",
    "sleep", "place_stone", "place_table", "place_furnace", "place_plant",
    "make_wood_pickaxe", "make_stone_pickaxe", "make_iron_pickaxe",
    "make_wood_sword", "make_stone_sword", "make_iron_sword",
]

# Crafter 보상 구조 (근사)
# +1.0 : achievement 달성 (첫 번째만)
# +0.1 : 체력 회복 (소량)
# -0.x : 체력 손실 / 사망
REWARD_LABEL = {
    "positive_large": lambda r: r >= 0.5,   # achievement
    "positive_small": lambda r: 0.0 < r < 0.5,  # 체력 회복 등 소량 보상
    "penalty":        lambda r: r < 0.0,    # 피해 / 사망
}


def analyze_replay(logdir: pathlib.Path, n_chunks: int) -> dict:
    replay_dir = logdir / "replay"
    files = sorted(replay_dir.glob("*.npz"))
    if not files:
        print(f"[오류] replay 파일 없음: {replay_dir}")
        sys.exit(1)

    sample = files[-n_chunks:] if n_chunks < len(files) else files

    # 집계 구조
    action_count       = np.zeros(17, dtype=np.int64)
    action_rew_large   = np.zeros(17, dtype=np.int64)   # achievement 보상
    action_rew_small   = np.zeros(17, dtype=np.int64)   # 소량 보상
    action_penalty     = np.zeros(17, dtype=np.int64)   # 패널티
    action_rew_sum     = np.zeros(17)
    action_pen_sum     = np.zeros(17)

    reward_hist = {}          # {round(r, 1): count}
    total_steps = 0
    events = []               # (chunk_idx, t, action_name, reward_type, reward_val)

    for ci, fpath in enumerate(sample):
        data = np.load(fpath, allow_pickle=True)
        actions = data["action"]
        rewards = data["reward"]

        for t in range(len(actions)):
            a = int(actions[t])
            r = float(rewards[t])
            action_count[a] += 1
            total_steps += 1

            rv = round(r, 1)
            reward_hist[rv] = reward_hist.get(rv, 0) + 1

            if REWARD_LABEL["positive_large"](r):
                action_rew_large[a] += 1
                action_rew_sum[a] += r
                rtype = "achievement"
            elif REWARD_LABEL["positive_small"](r):
                action_rew_small[a] += 1
                action_rew_sum[a] += r
                rtype = "small_reward"
            elif REWARD_LABEL["penalty"](r):
                action_penalty[a] += 1
                action_pen_sum[a] += r
                rtype = "penalty"
            else:
                rtype = None

            if rtype:
                events.append((ci, t, ACTION_NAMES[a], rtype, r))

    return {
        "total_steps": total_steps,
        "action_count": action_count,
        "action_rew_large": action_rew_large,
        "action_rew_small": action_rew_small,
        "action_penalty": action_penalty,
        "action_rew_sum": action_rew_sum,
        "action_pen_sum": action_pen_sum,
        "reward_hist": reward_hist,
        "events": events,
    }


def print_report(res: dict):
    total = res["total_steps"]
    cnt   = res["action_count"]
    rl    = res["action_rew_large"]
    rs    = res["action_rew_small"]
    pen   = res["action_penalty"]
    rsum  = res["action_rew_sum"]
    psum  = res["action_pen_sum"]

    print(f"\n분석 스텝 수: {total:,}")
    print(f"보상 사건 (achievement): {rl.sum():,} ({rl.sum()/total*100:.2f}%)")
    print(f"보상 사건 (소량):        {rs.sum():,} ({rs.sum()/total*100:.2f}%)")
    print(f"패널티 사건:             {pen.sum():,} ({pen.sum()/total*100:.2f}%)")

    print("\n=== 보상 크기 분포 ===")
    for rv in sorted(res["reward_hist"].keys()):
        cnt_r = res["reward_hist"][rv]
        tag = ""
        if rv > 0.5:
            tag = "← achievement"
        elif 0.0 < rv <= 0.5:
            tag = "← 소량 보상 (체력 회복 등)"
        elif rv < 0:
            tag = "← 패널티 (피해/사망)"
        print(f"  reward={rv:+.1f}: {cnt_r:6,}회  {tag}")

    print()
    print("=== Action별 보상·패널티 집계 ===")
    header = (
        f"{'ID':<3} {'Action':<25} {'빈도%':<7} "
        f"{'Achievement':>12} {'소량보상':>8} {'패널티':>8} "
        f"{'보상합':>8} {'패널티합':>9} {'순보상':>9}"
    )
    print(header)
    print("-" * 100)
    for i in range(17):
        if cnt[i] == 0:
            continue
        freq = cnt[i] / total * 100
        net = rsum[i] + psum[i]
        print(
            f"{i:<3} {ACTION_NAMES[i]:<25} {freq:<7.2f} "
            f"{rl[i]:>12,} {rs[i]:>8,} {pen[i]:>8,} "
            f"{rsum[i]:>8.1f} {psum[i]:>9.1f} {net:>9.1f}"
        )

    print()
    print("=== Achievement 보상 기여율 Top 10 ===")
    ranked = sorted(
        [(i, rl[i]) for i in range(17) if rl[i] > 0],
        key=lambda x: -x[1]
    )
    total_ach = rl.sum()
    for rank, (i, c) in enumerate(ranked[:10], 1):
        bar = "█" * int(c / ranked[0][1] * 25)
        print(f"  {rank:2}. {ACTION_NAMES[i]:<22} {c:6,}회  ({c/total_ach*100:.1f}%)  {bar}")

    print()
    print("=== 패널티 기여율 Top 5 ===")
    ranked_pen = sorted(
        [(i, pen[i]) for i in range(17) if pen[i] > 0],
        key=lambda x: -x[1]
    )
    total_pen = pen.sum()
    for rank, (i, c) in enumerate(ranked_pen[:5], 1):
        print(f"  {rank}. {ACTION_NAMES[i]:<22} {c:6,}회  ({c/total_pen*100:.1f}%)")


def save_csv(events: list, out_path: pathlib.Path):
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["chunk_idx", "step_in_chunk", "action", "reward_type", "reward_value"])
        for row in events:
            writer.writerow(row)
    print(f"\nCSV 저장: {out_path} ({len(events):,}건)")


def main():
    parser = argparse.ArgumentParser(description="Action-Reward 이벤트 로그 추출")
    parser.add_argument("--logdir", default="./logdir/exp002_crafter_s25m")
    parser.add_argument("--chunks", type=int, default=400,
                        help="분석할 최신 chunk 수 (기본 400)")
    parser.add_argument("--out", default="",
                        help="CSV 출력 경로 (생략 시 저장 안 함)")
    args = parser.parse_args()

    logdir = pathlib.Path(args.logdir)
    if not logdir.exists():
        print(f"[오류] logdir 없음: {logdir}")
        sys.exit(1)

    print(f"logdir: {logdir}")
    res = analyze_replay(logdir, args.chunks)
    print_report(res)

    if args.out:
        save_csv(res["events"], pathlib.Path(args.out))


if __name__ == "__main__":
    main()
