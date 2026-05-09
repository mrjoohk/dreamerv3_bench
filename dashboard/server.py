#!/home/user/dreamer/bin/python3
"""
DreamerV3 Web Dashboard — stdlib only (+ tensorboard for TB server).

Usage:
  python dashboard/server.py --logdir ./logdir --port 7860
"""

import argparse
import mimetypes
import socket
import subprocess
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs

from reader import MetricsReader
from api import handle_api

STATIC_DIR = Path(__file__).parent / 'static'
IS_WINDOWS = sys.platform == 'win32'


def find_free_port(start: int) -> int:
    for port in range(start, start + 20):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind(('0.0.0.0', port))
                return port
            except OSError:
                continue
    return start


def _find_tensorboard() -> str:
    """가상환경 또는 PATH에서 tensorboard 실행 파일 위치 반환."""
    venv_tb = Path(sys.executable).parent / 'tensorboard'
    if venv_tb.exists():
        return str(venv_tb)
    import shutil
    tb = shutil.which('tensorboard')
    if tb:
        return tb
    return 'tensorboard'


def _to_wsl_path(windows_path: str) -> str:
    """Windows UNC WSL 경로(\\wsl.localhost\Distro\...)를 WSL 내부 경로로 변환."""
    try:
        result = subprocess.run(
            ['wsl', 'wslpath', '-u', windows_path],
            capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=5
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except Exception:
        pass
    import re
    m = re.match(r'\\\\wsl[.$][^\\]+\\[^\\]+(.+)', windows_path)
    if m:
        return m.group(1).replace('\\', '/')
    return windows_path


def _check_wsl_available() -> None:
    """Windows 실행 시 WSL 사용 가능 여부를 확인하고, 없으면 경고한다."""
    try:
        result = subprocess.run(
            ['wsl', '--status'],
            capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=5
        )
        if result.returncode != 0:
            print('[warn] WSL을 찾을 수 없습니다. TensorBoard는 --no-tb 옵션으로 비활성화하거나 WSL을 설치하세요.')
    except FileNotFoundError:
        print('[warn] wsl 명령을 찾을 수 없습니다. WSL2가 설치되어 있는지 확인하세요.')
    except Exception as e:
        print(f'[warn] WSL 상태 확인 실패: {e}')


def _kill_stale_tensorboards(port_start: int, port_end: int) -> None:
    """지정 포트 범위에서 실행 중인 TensorBoard 프로세스를 정리한다."""
    if IS_WINDOWS:
        return
    try:
        result = subprocess.run(
            ['ss', '-tlnp'],
            capture_output=True, text=True, timeout=3
        )
        import re
        for line in result.stdout.splitlines():
            m = re.search(r':(\d+)\s.*pid=(\d+)', line)
            if not m:
                continue
            port, pid = int(m.group(1)), int(m.group(2))
            if port_start <= port <= port_end:
                try:
                    import os
                    os.kill(pid, 15)  # SIGTERM
                except ProcessLookupError:
                    pass
    except Exception:
        pass


def start_tensorboard(logdir: Path, port: int) -> subprocess.Popen | None:
    # Windows에서 실행 시 WSL의 tensorboard를 직접 호출
    if IS_WINDOWS:
        wsl_logdir = _to_wsl_path(str(logdir))
        cmd = ['wsl', '--exec', '/home/user/dreamer/bin/tensorboard',
               '--logdir', wsl_logdir,
               '--port', str(port),
               '--host', '0.0.0.0',
               '--reload_interval', '10',
               '--samples_per_plugin', 'scalars=0,images=100']
    else:
        tb_cmd = _find_tensorboard()
        cmd = [tb_cmd,
               '--logdir', str(logdir),
               '--port', str(port),
               '--host', '0.0.0.0',
               '--reload_interval', '10',
               '--samples_per_plugin', 'scalars=0,images=100']
    try:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            encoding='utf-8',
            errors='replace',
        )
        # TF 초기화까지 최대 5초 대기
        for _ in range(10):
            time.sleep(0.5)
            if proc.poll() is not None:
                err = proc.stderr.read()[-500:]  # text mode — decode 불필요
                print(f'[warn] TensorBoard exited (code {proc.returncode})')
                if err.strip():
                    print(f'[warn] TB stderr: {err.strip()}')
                return None
        return proc
    except FileNotFoundError:
        print('[warn] TensorBoard 실행 파일을 찾을 수 없습니다. (pip install tensorboard)')
        return None
    except Exception as e:
        print(f'[warn] TensorBoard start failed: {e}')
        return None


def make_handler(reader: MetricsReader, tb_port: int | None):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_GET(self):
            parsed = urlparse(self.path)
            path = parsed.path
            query = parse_qs(parsed.query)

            # TensorBoard 포트 정보 엔드포인트 (handle_api보다 먼저 처리)
            if path == '/api/tbport':
                import json
                body = json.dumps({'port': tb_port}).encode()
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(body)))
                self.send_header('Access-Control-Allow-Origin', '*')
                self.end_headers()
                self.wfile.write(body)
                return

            if path.startswith('/api/'):
                handle_api(self, reader, path, query)
                return

            if path.startswith('/giffile/'):
                # /giffile/{run}/{tag}/{filename}
                parts = path[len('/giffile/'):].split('/', 2)
                if len(parts) == 3:
                    gif_path = reader.logdir / parts[0] / 'gifs' / parts[1] / parts[2]
                    if gif_path.exists() and gif_path.is_file():
                        ext = gif_path.suffix.lower()
                        ctype = 'image/gif' if ext == '.gif' else 'image/png'
                        body = gif_path.read_bytes()
                        self.send_response(200)
                        self.send_header('Content-Type', ctype)
                        self.send_header('Content-Length', str(len(body)))
                        self.send_header('Cache-Control', 'public, max-age=86400')
                        self.end_headers()
                        self.wfile.write(body)
                        return
                self.send_response(404)
                self.end_headers()
                return

            if path == '/':
                path = '/index.html'
            file_path = STATIC_DIR / path.lstrip('/')
            if not file_path.exists() or not file_path.is_file():
                self.send_response(404)
                self.end_headers()
                return

            mime, _ = mimetypes.guess_type(str(file_path))
            body = file_path.read_bytes()
            self.send_response(200)
            self.send_header('Content-Type', mime or 'application/octet-stream')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return Handler


def main():
    parser = argparse.ArgumentParser(description='DreamerV3 Web Dashboard')
    parser.add_argument('--logdir', default='./logdir')
    parser.add_argument('--port', type=int, default=7860)
    parser.add_argument('--host', default='0.0.0.0')
    parser.add_argument('--no-tb', action='store_true', help='TensorBoard 비활성화')
    args = parser.parse_args()

    # 실행 환경 확인
    if IS_WINDOWS:
        print('[info] 실행 환경: Windows')
        _check_wsl_available()
    else:
        print('[info] 실행 환경: Linux/macOS')

    logdir = Path(args.logdir).expanduser().resolve()
    if not logdir.exists():
        print(f'[ERROR] logdir not found: {logdir}')
        return

    # TensorBoard 시작
    tb_proc = None
    tb_port = None
    if not args.no_tb:
        _kill_stale_tensorboards(7861, 7880)
        time.sleep(0.5)
        tb_port = find_free_port(7861)
        print(f'Starting TensorBoard on port {tb_port}...')
        tb_proc = start_tensorboard(logdir, tb_port)
        if tb_proc:
            print(f'TensorBoard: http://localhost:{tb_port}')
        else:
            print('[warn] TensorBoard failed to start. Dashboard only mode.')
            print('[hint] --no-tb 옵션으로 TensorBoard 없이 실행하거나, 수동으로 tensorboard --logdir 를 실행하세요.')
            tb_port = None

    reader = MetricsReader(logdir)
    handler = make_handler(reader, tb_port)
    ThreadingHTTPServer.allow_reuse_address = True
    ThreadingHTTPServer.allow_reuse_port = True
    server = ThreadingHTTPServer((args.host, args.port), handler)
    server.socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)

    print(f'Dashboard:   http://localhost:{args.port}')
    print(f'Logdir:      {logdir}')
    print('Ctrl+C to stop.')
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print('\nStopped.')
    finally:
        if tb_proc:
            tb_proc.terminate()


if __name__ == '__main__':
    main()
