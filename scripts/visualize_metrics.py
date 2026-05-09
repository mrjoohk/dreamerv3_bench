#!/usr/bin/env python3
"""
metrics.jsonl 시각화 + TF 이벤트에서 openloop 이미지 추출.

사용법:
  python scripts/visualize_metrics.py --logdir ./logdir/exp002_crafter_s25m
  python scripts/visualize_metrics.py --logdir ./logdir/exp002_crafter_s25m --outdir ./plots
  python scripts/visualize_metrics.py --logdir ./logdir/exp002_crafter_s25m --images-only
"""

import argparse
import json
import pathlib
from collections import defaultdict

import numpy as np


# ─────────────────────────── metrics.jsonl 로더 ─────────────────────────── #

def load_metrics(logdir: pathlib.Path) -> dict[str, tuple[list, list]]:
    """JSONL 파일에서 {metric_name: (steps, values)} 딕셔너리 반환."""
    path = logdir / "metrics.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"metrics.jsonl 없음: {path}")

    data: dict[str, list] = defaultdict(list)
    steps: dict[str, list] = defaultdict(list)

    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            step = row.get("step", 0)
            for k, v in row.items():
                if k == "step" or not isinstance(v, (int, float)):
                    continue
                data[k].append(float(v))
                steps[k].append(int(step))

    return {k: (steps[k], data[k]) for k in data}


# ─────────────────────────── 그래프 그리기 ─────────────────────────────── #

def smooth(values: list, window: int = 20) -> np.ndarray:
    arr = np.array(values, dtype=float)
    if len(arr) < window:
        return arr
    kernel = np.ones(window) / window
    pad = np.pad(arr, (window // 2, window - window // 2 - 1), mode="edge")
    return np.convolve(pad, kernel, mode="valid")[: len(arr)]


def plot_metrics(metrics: dict, outdir: pathlib.Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[경고] matplotlib 미설치. pip install matplotlib")
        return

    outdir.mkdir(parents=True, exist_ok=True)

    # ── 1. 에피소드 점수 ────────────────────────────────────────────────── #
    if "episode/score" in metrics:
        fig, ax = plt.subplots(figsize=(10, 4))
        xs, ys = metrics["episode/score"]
        ax.scatter(xs, ys, s=4, alpha=0.3, color="steelblue", label="raw")
        ax.plot(xs, smooth(ys, 40), color="steelblue", lw=1.5, label="smoothed")
        ax.set_xlabel("Environment Steps")
        ax.set_ylabel("Episode Score")
        ax.set_title("Crafter Episode Score")
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(outdir / "episode_score.png", dpi=150)
        plt.close(fig)
        print(f"  저장: {outdir / 'episode_score.png'}")

    # ── 2. 에피소드 길이 ────────────────────────────────────────────────── #
    if "episode/length" in metrics:
        fig, ax = plt.subplots(figsize=(10, 4))
        xs, ys = metrics["episode/length"]
        ax.plot(xs, smooth(ys, 40), color="darkorange", lw=1.5)
        ax.set_xlabel("Environment Steps")
        ax.set_ylabel("Episode Length (steps)")
        ax.set_title("Episode Length")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(outdir / "episode_length.png", dpi=150)
        plt.close(fig)
        print(f"  저장: {outdir / 'episode_length.png'}")

    # ── 3. 주요 손실 함수 ───────────────────────────────────────────────── #
    loss_keys = [k for k in metrics if k.startswith("train/loss/")]
    if loss_keys:
        fig, ax = plt.subplots(figsize=(10, 5))
        colors = plt.cm.tab10(np.linspace(0, 1, len(loss_keys)))
        for (k, c) in zip(sorted(loss_keys), colors):
            xs, ys = metrics[k]
            label = k.replace("train/loss/", "")
            ax.plot(xs, smooth(ys, 30), lw=1.2, label=label, color=c)
        ax.set_xlabel("Environment Steps")
        ax.set_ylabel("Loss")
        ax.set_title("Training Losses")
        ax.legend(fontsize=8, ncol=2)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(outdir / "train_losses.png", dpi=150)
        plt.close(fig)
        print(f"  저장: {outdir / 'train_losses.png'}")

    # ── 4. FPS ──────────────────────────────────────────────────────────── #
    fps_keys = [k for k in metrics if k.startswith("fps/")]
    if fps_keys:
        fig, ax = plt.subplots(figsize=(10, 4))
        for k in fps_keys:
            xs, ys = metrics[k]
            ax.plot(xs, smooth(ys, 20), lw=1.2, label=k.replace("fps/", ""))
        ax.set_xlabel("Environment Steps")
        ax.set_ylabel("FPS")
        ax.set_title("Throughput")
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(outdir / "fps.png", dpi=150)
        plt.close(fig)
        print(f"  저장: {outdir / 'fps.png'}")

    # ── 5. 메모리/GPU 사용량 ────────────────────────────────────────────── #
    ram_key = "usage/psutil/proc_ram_gb"
    if ram_key in metrics:
        fig, ax = plt.subplots(figsize=(10, 4))
        xs, ys = metrics[ram_key]
        ax.plot(xs, ys, lw=1, color="crimson")
        ax.set_xlabel("Environment Steps")
        ax.set_ylabel("RAM (GB)")
        ax.set_title("Process RAM Usage")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(outdir / "ram_usage.png", dpi=150)
        plt.close(fig)
        print(f"  저장: {outdir / 'ram_usage.png'}")

    print(f"\n그래프 {len(list(outdir.glob('*.png')))}개 저장 완료 → {outdir}")


# ─────────────────── TF 이벤트 → openloop 이미지 추출 ────────────────────── #

PNG_MAGIC = b"\x89PNG"
GIF_MAGIC = b"GIF"


def _png_frames_from_string_val(string_val: list) -> list:
    """tensor string_val에서 PNG/GIF 바이트만 추출."""
    return [s for s in string_val if s[:4] == PNG_MAGIC or s[:3] == GIF_MAGIC]


def extract_tf_images(logdir: pathlib.Path, outdir: pathlib.Path) -> None:
    """TF 이벤트 파일에서 openloop/* 이미지/비디오 태그를 추출해 PNG+GIF 저장."""
    try:
        from tensorboard.backend.event_processing.event_accumulator import (
            EventAccumulator,
            DEFAULT_SIZE_GUIDANCE,
        )
    except ImportError:
        print("[경고] tensorboard 미설치 → TF 이미지 추출 건너뜀.")
        print("       pip install tensorboard  후 재실행하세요.")
        return

    tf_files = sorted(logdir.glob("events.out.tfevents.*"))
    if not tf_files:
        print("[정보] TF 이벤트 파일 없음 (report 실행 전일 수 있음).")
        return

    print(f"\nTF 이벤트 로딩 중 ({len(tf_files)}개 파일)...")
    size_guidance = {**DEFAULT_SIZE_GUIDANCE, "images": 50, "tensors": 50}
    ea = EventAccumulator(str(logdir), size_guidance=size_guidance)
    ea.Reload()

    img_tags = [t for t in ea.Tags().get("images", []) if "openloop" in t]
    tensor_tags = [t for t in ea.Tags().get("tensors", []) if "openloop" in t]

    if not img_tags and not tensor_tags:
        print("[정보] openloop 이미지 태그 없음.")
        print("       exp002_report.yaml 실행 후 TensorBoard에서 확인하세요:")
        print("       tensorboard --logdir ./logdir/exp002_report --port 6006")
        return

    try:
        from PIL import Image
        import io
    except ImportError:
        print("[경고] Pillow 미설치 → pip install Pillow")
        return

    img_outdir = outdir / "openloop_images"
    img_outdir.mkdir(parents=True, exist_ok=True)

    # ── images 섹션 처리 (legacy format) ─────────────────────────────────── #
    for tag in img_tags:
        events = ea.Images(tag)
        safe_tag = tag.replace("/", "_")
        for i, ev in enumerate(events):
            img = Image.open(io.BytesIO(ev.encoded_image_string))
            fname = img_outdir / f"{safe_tag}_step{ev.step:08d}_{i:02d}.png"
            img.save(fname)
        print(f"  이미지 저장: {tag} ({len(events)}개)")

    # ── tensors 섹션 처리 (DreamerV3 실제 저장 형식) ─────────────────────── #
    # tensor 구조: string_val[0]=width, [1]=height, [2:]= PNG 바이트 N장
    gif_frames: list[Image.Image] = []

    for tag in tensor_tags:
        events = ea.Tensors(tag)
        safe_tag = tag.replace("/", "_")
        saved = 0

        for ev in events:
            frames_bytes = _png_frames_from_string_val(ev.tensor_proto.string_val)
            if not frames_bytes:
                continue

            # 개별 PNG 저장
            step_imgs: list[Image.Image] = []
            for fi, raw in enumerate(frames_bytes):
                img = Image.open(io.BytesIO(raw))
                fname = img_outdir / f"{safe_tag}_step{ev.step:08d}_f{fi:02d}.png"
                img.save(fname)
                step_imgs.append(img.copy())
                saved += 1

            # 3장(obs|pred|error)을 가로로 이어붙여 GIF 프레임 1장 생성
            if step_imgs:
                widths = [im.width for im in step_imgs]
                max_h = max(im.height for im in step_imgs)
                composite = Image.new("RGB", (sum(widths), max_h), (0, 0, 0))
                x = 0
                for im in step_imgs:
                    composite.paste(im.convert("RGB"), (x, 0))
                    x += im.width
                gif_frames.append(composite)

        if saved:
            print(f"  텐서 이미지 저장: {tag} ({saved}장, {len(events)}스텝)")

    # ── GIF 생성 ──────────────────────────────────────────────────────────── #
    if gif_frames:
        gif_path = outdir / "openloop.gif"
        gif_frames[0].save(
            gif_path,
            format="GIF",
            save_all=True,
            append_images=gif_frames[1:],
            duration=200,
            loop=0,
        )
        print(f"  GIF 저장: {gif_path} ({len(gif_frames)}프레임)")
    else:
        print("[정보] GIF 프레임 없음 — 텐서에 PNG 데이터가 없습니다.")

    print(f"\nopenloop 이미지 → {img_outdir}")


# ───────────────────────────── 요약 출력 ────────────────────────────────── #

def print_summary(metrics: dict) -> None:
    print("\n" + "=" * 55)
    print("  학습 결과 요약")
    print("=" * 55)

    def last_n_avg(key, n=50):
        if key not in metrics:
            return None
        _, ys = metrics[key]
        return float(np.mean(ys[-n:])) if ys else None

    def last_val(key):
        if key not in metrics:
            return None
        _, ys = metrics[key]
        return ys[-1] if ys else None

    score = last_n_avg("episode/score")
    length = last_n_avg("episode/length")
    total_steps = last_val("replay/items")
    fps = last_n_avg("fps/policy", 20)

    if score is not None:
        print(f"  Episode Score (최근 50개 평균): {score:.2f}")
    if length is not None:
        print(f"  Episode Length (최근 50개 평균): {length:.0f} steps")
    if total_steps is not None:
        print(f"  총 환경 스텝: {int(total_steps):,}")
    if fps is not None:
        print(f"  Policy FPS (최근 평균): {fps:.1f}")

    loss_img = last_n_avg("train/loss/image", 20)
    loss_dyn = last_n_avg("train/loss/dyn", 20)
    if loss_img is not None:
        print(f"  Loss/image: {loss_img:.3f}")
    if loss_dyn is not None:
        print(f"  Loss/dyn:   {loss_dyn:.3f}")

    print("=" * 55)


# ───────────────────────────── CLI ──────────────────────────────────────── #

def main():
    parser = argparse.ArgumentParser(description="DreamerV3 결과 시각화")
    parser.add_argument("--logdir", default="./logdir/exp002_crafter_s25m",
                        help="학습 logdir 경로")
    parser.add_argument("--outdir", default="",
                        help="그래프 저장 경로 (기본: logdir/plots/)")
    parser.add_argument("--images-only", action="store_true",
                        help="TF 이벤트 이미지만 추출")
    parser.add_argument("--no-images", action="store_true",
                        help="TF 이미지 추출 건너뜀")
    args = parser.parse_args()

    logdir = pathlib.Path(args.logdir)
    outdir = pathlib.Path(args.outdir) if args.outdir else logdir / "plots"

    if not logdir.exists():
        print(f"[오류] logdir 없음: {logdir}")
        return

    print(f"logdir: {logdir}")
    print(f"outdir: {outdir}")

    metrics = load_metrics(logdir)
    print(f"메트릭 {len(metrics)}개 로드 완료.")

    print_summary(metrics)

    if not args.images_only:
        print("\n[그래프 생성]")
        plot_metrics(metrics, outdir)

    if not args.no_images:
        print("\n[openloop 이미지 추출]")
        extract_tf_images(logdir, outdir)


if __name__ == "__main__":
    main()
