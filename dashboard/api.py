import json
from urllib.parse import urlparse, parse_qs


def json_response(handler, data, status=200):
    body = json.dumps(data, ensure_ascii=False).encode('utf-8')
    handler.send_response(status)
    handler.send_header('Content-Type', 'application/json; charset=utf-8')
    handler.send_header('Content-Length', str(len(body)))
    handler.send_header('Access-Control-Allow-Origin', '*')
    handler.end_headers()
    handler.wfile.write(body)


def error_response(handler, msg, status=400):
    json_response(handler, {'error': msg}, status)


def handle_api(handler, reader, path: str, query: dict):
    if path == '/api/runs':
        json_response(handler, {'runs': reader.list_runs()})

    elif path == '/api/metrics':
        run = (query.get('run', [''])[0]).strip()
        if not run:
            return error_response(handler, 'run parameter required')
        since_step = int(query.get('since_step', ['0'])[0])
        smooth = int(query.get('smooth', ['10'])[0])
        json_response(handler, reader.read_metrics(run, since_step, smooth))

    elif path == '/api/latest':
        run = (query.get('run', [''])[0]).strip()
        if not run:
            return error_response(handler, 'run parameter required')
        json_response(handler, reader.get_latest(run))

    elif path == '/api/compare':
        runs_raw = query.get('runs', [''])[0]
        runs = [r.strip() for r in runs_raw.split(',') if r.strip()]
        if not runs:
            return error_response(handler, 'runs parameter required')
        metric = query.get('metric', ['episode/score'])[0]
        smooth = int(query.get('smooth', ['10'])[0])
        json_response(handler, reader.compare(runs, metric, smooth))

    elif path == '/api/gifs':
        run = (query.get('run', [''])[0]).strip()
        if not run:
            return error_response(handler, 'run parameter required')
        json_response(handler, reader.list_gifs(run))

    elif path == '/api/config':
        run = (query.get('run', [''])[0]).strip()
        if not run:
            return error_response(handler, 'run parameter required')
        json_response(handler, reader.get_config(run))

    else:
        error_response(handler, 'not found', 404)
