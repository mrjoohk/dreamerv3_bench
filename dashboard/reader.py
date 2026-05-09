import json
import threading
from pathlib import Path


ALERT_THRESHOLDS = {
    'train/opt/grad_norm': ('>', 1000),
    'train/loss/image': ('>', 200),
    'usage/nvsmi/compute_avg/gpu0': ('<', 0.20),
}


class MetricsReader:
    def __init__(self, logdir: Path):
        self.logdir = Path(logdir)
        self._lock = threading.Lock()
        self._offsets: dict[str, int] = {}
        self._cache: dict[str, list] = {}  # run -> list of {step, key: val, ...}

    def list_runs(self) -> list[dict]:
        runs = []
        for d in sorted(self.logdir.iterdir()):
            if not d.is_dir():
                continue
            jsonl = d / 'metrics.jsonl'
            if not jsonl.exists():
                continue
            rows = self._read_new_rows(d.name)
            last_step = rows[-1].get('step', 0) if rows else 0
            runs.append({
                'name': d.name,
                'last_step': last_step,
                'last_modified': jsonl.stat().st_mtime,
                'has_config': (d / 'config.yaml').exists(),
            })
        runs.sort(key=lambda r: r['last_modified'], reverse=True)
        return runs

    def _read_new_rows(self, run: str) -> list:
        path = self.logdir / run / 'metrics.jsonl'
        if not path.exists():
            return self._cache.get(run, [])

        with self._lock:
            file_size = path.stat().st_size
            offset = self._offsets.get(run, 0)

            # 파일이 리셋된 경우 (재학습)
            if offset > file_size:
                offset = 0
                self._cache[run] = []

            if offset == file_size:
                return self._cache.get(run, [])

            with open(path, 'rb') as f:
                f.seek(offset)
                new_data = f.read()
                self._offsets[run] = f.tell()

            rows = self._cache.setdefault(run, [])
            for line in new_data.decode('utf-8', errors='replace').splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
            return rows

    def read_metrics(self, run: str, since_step: int = 0, smooth: int = 10) -> dict:
        rows = self._read_new_rows(run)
        if not rows:
            return {'last_step': 0, 'metrics': {}}

        series: dict[str, list] = {}
        for row in rows:
            step = row.get('step')
            if step is None or step <= since_step:
                continue
            for key, val in row.items():
                if key == 'step':
                    continue
                if not isinstance(val, (int, float)):
                    continue
                series.setdefault(key, []).append([step, val])

        if smooth > 1:
            for key in series:
                series[key] = self._smooth_ema(series[key], smooth)

        last_step = rows[-1].get('step', 0)
        return {'last_step': last_step, 'metrics': series}

    def _smooth_ema(self, series: list, alpha: int) -> list:
        if not series:
            return series
        w = 1.0 / (alpha + 1)
        result = []
        s = series[0][1]
        for step, val in series:
            s = (1 - w) * s + w * val
            result.append([step, round(s, 6)])
        return result

    def get_latest(self, run: str) -> dict:
        rows = self._read_new_rows(run)
        merged = {}
        for row in rows:
            merged.update(row)
        step = merged.pop('step', 0)
        values = {k: v for k, v in merged.items() if isinstance(v, (int, float))}
        alerts = {}
        for key, (op, threshold) in ALERT_THRESHOLDS.items():
            val = values.get(key)
            if val is not None:
                triggered = (val > threshold) if op == '>' else (val < threshold)
                if triggered:
                    alerts[key] = val
        return {'step': step, 'values': values, 'alerts': alerts}

    def get_config(self, run: str) -> dict:
        path = self.logdir / run / 'config.yaml'
        if not path.exists():
            return {}
        try:
            import ruamel.yaml as yaml
            data = yaml.YAML(typ='safe').load(path.read_text(encoding='utf-8'))
            return data or {}
        except Exception:
            return {'raw': path.read_text(encoding='utf-8')}

    def list_gifs(self, run: str) -> dict:
        gifs_root = self.logdir / run / 'gifs'
        if not gifs_root.exists():
            return {'tags': {}}
        result = {}
        for tag_dir in sorted(gifs_root.iterdir()):
            if not tag_dir.is_dir():
                continue
            tag = tag_dir.name
            self._ensure_png_filmstrips(tag_dir)
            entries = []
            for f in sorted(tag_dir.iterdir()):
                if f.suffix not in ('.gif', '.png'):
                    continue
                try:
                    step = int(f.stem)
                except ValueError:
                    continue
                url = f'/giffile/{run}/{tag}/{f.name}'
                entries.append({'step': step, 'url': url, 'ext': f.suffix[1:]})
            if entries:
                result[tag] = entries
        return {'tags': result}

    def _ensure_png_filmstrips(self, tag_dir: Path) -> None:
        try:
            from PIL import Image
        except ImportError:
            return
        for gif_file in sorted(tag_dir.glob('*.gif')):
            png_file = tag_dir / (gif_file.stem + '.png')
            if png_file.exists():
                continue
            try:
                gif = Image.open(gif_file)
                frames = []
                try:
                    while True:
                        frames.append(gif.copy().convert('RGB'))
                        gif.seek(gif.tell() + 1)
                except EOFError:
                    pass
                if not frames:
                    continue
                W, H = frames[0].size
                strip = Image.new('RGB', (W * len(frames), H))
                for i, frame in enumerate(frames):
                    strip.paste(frame, (i * W, 0))
                strip.save(png_file, format='PNG')
            except Exception:
                continue

    def compare(self, runs: list[str], metric: str, smooth: int = 10) -> dict:
        series = {}
        for run in runs:
            data = self.read_metrics(run, since_step=0, smooth=smooth)
            pts = data['metrics'].get(metric, [])
            if pts:
                series[run] = pts
        return {'metric': metric, 'series': series}
