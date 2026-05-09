#!/usr/bin/env python3
"""
실험 YAML을 읽어 dreamerv3 학습을 실행하는 런처.

사용법:
  python scripts/run_experiment.py experiments/exp001_crafter_s12m.yaml
  python scripts/run_experiment.py experiments/exp001_crafter_s12m.yaml --dry-run
"""

import argparse
import pathlib
import sys

import ruamel.yaml as yaml

ROOT = pathlib.Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))


def build_argv(exp: dict) -> list[str]:
    configs = exp.get("configs", ["defaults"])
    flags = exp.get("flags", {})

    argv = ["--configs"] + [str(c) for c in configs]
    for key, val in flags.items():
        argv.append(f"--{key}={val}")
    return argv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("exp_yaml", help="실험 YAML 파일 경로")
    parser.add_argument("--dry-run", action="store_true", help="argv 출력만 하고 실행하지 않음")
    args = parser.parse_args()

    exp_path = pathlib.Path(args.exp_yaml)
    if not exp_path.exists():
        print(f"[ERROR] 실험 파일을 찾을 수 없음: {exp_path}")
        sys.exit(1)

    exp = yaml.YAML(typ="safe").load(exp_path.read_text(encoding="utf-8"))
    argv = build_argv(exp)

    name = exp.get("name", exp_path.stem)
    print(f"[실험] {name}")
    print(f"[argv] {' '.join(argv)}")

    if args.dry_run:
        print("[dry-run] 실행 없이 종료합니다.")
        return

    from dreamerv3.main import main as dreamer_main
    dreamer_main(argv)


if __name__ == "__main__":
    main()
