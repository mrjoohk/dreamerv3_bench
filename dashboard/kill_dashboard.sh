#!/usr/bin/env bash
# dashboard/kill_dashboard.sh
# server.py 프로세스 및 점유 소켓을 정리합니다.
# 사용법: bash dashboard/kill_dashboard.sh [PORT]

PORT=${1:-7860}

echo "[kill_dashboard] Stopping server.py on port $PORT..."

# 1) server.py 프로세스 종료
PIDS=$(pgrep -f "server\.py" 2>/dev/null)
if [ -n "$PIDS" ]; then
    echo "  kill pids: $PIDS"
    kill $PIDS 2>/dev/null
    sleep 0.5
    # 남아있으면 강제 종료
    PIDS=$(pgrep -f "server\.py" 2>/dev/null)
    [ -n "$PIDS" ] && kill -9 $PIDS 2>/dev/null
fi

# 2) 포트 점유 프로세스 강제 종료
SOCK_PIDS=$(lsof -ti:"$PORT" 2>/dev/null)
if [ -n "$SOCK_PIDS" ]; then
    echo "  force-kill port $PORT pids: $SOCK_PIDS"
    kill -9 $SOCK_PIDS 2>/dev/null
fi

# 3) TIME_WAIT 소켓 확인
sleep 0.3
REMAINING=$(ss -tlnp 2>/dev/null | grep ":$PORT ")
if [ -n "$REMAINING" ]; then
    echo "  [warn] socket still present (TIME_WAIT): $REMAINING"
else
    echo "  port $PORT is clear."
fi

echo "[kill_dashboard] Done."
