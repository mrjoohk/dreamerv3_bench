#!/usr/bin/env bash
# dashboard/run.sh — 가상환경으로 대시보드 서버 실행
# 사용법: bash dashboard/run.sh [--logdir ./logdir] [--port 7860] [--no-tb]
set -e
VENV=~/dreamer
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# 호출 위치 기준 상대 경로를 절대 경로로 변환하여 cd 이후에도 유효하도록 처리
ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --logdir)
      ARGS+=("$1" "$(realpath "$2" 2>/dev/null || echo "$2")")
      shift 2
      ;;
    *)
      ARGS+=("$1")
      shift
      ;;
  esac
done

source "$VENV/bin/activate"
cd "$SCRIPT_DIR"
exec python server.py "${ARGS[@]}"
