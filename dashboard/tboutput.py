"""
TensorBoard output for DreamerV3 logger.
Uses standalone `tensorboard` package only — no tensorflow dependency.
Supports scalars, histograms, images, and videos (GIF).
"""
import io
import struct
import time
import threading
import numpy as np
from pathlib import Path


class TBOutput:
    """Drop-in replacement for elements TensorBoardOutput without tensorflow."""

    def __init__(self, logdir, fps=15, parallel=True):
        self._logdir = Path(str(logdir))
        self._fps = fps
        self._writer = None
        self._lock = threading.Lock()
        self._current_step = 0

    def _get_writer(self):
        if self._writer is None:
            from tensorboard.summary.writer.event_file_writer import EventFileWriter
            self._logdir.mkdir(parents=True, exist_ok=True)
            self._writer = EventFileWriter(str(self._logdir), max_queue_size=100, flush_secs=10)
        return self._writer

    def _save_media(self, tag: str, step: int, data: bytes, ext: str):
        safe = tag.replace('/', '_').replace('\\', '_')
        d = self._logdir / 'gifs' / safe
        d.mkdir(parents=True, exist_ok=True)
        (d / f'{int(step):08d}{ext}').write_bytes(data)
        files = sorted(d.glob(f'*{ext}'))
        for old in files[:-100]:
            try:
                old.unlink()
            except OSError:
                pass

    def __call__(self, summaries):
        from tensorboard.compat.proto import event_pb2, summary_pb2
        with self._lock:
            writer = self._get_writer()
            bystep = {}
            for step, name, value in summaries:
                bystep.setdefault(step, []).append((name, value))

            for step, items in sorted(bystep.items()):
                self._current_step = step
                pb_values = []
                for name, value in items:
                    try:
                        v = self._make_value(name, value, step)
                        if v is not None:
                            pb_values.append(v)
                    except Exception as e:
                        print(f'[TBOutput] skip {name}: {e}')

                if pb_values:
                    summary = summary_pb2.Summary(value=pb_values)
                    event = event_pb2.Event(
                        wall_time=time.time(),
                        step=int(step),
                        summary=summary,
                    )
                    writer.add_event(event)
            writer.flush()

    def _make_value(self, name, value, step):
        from tensorboard.compat.proto import summary_pb2, tensor_pb2
        if isinstance(value, str):
            meta = summary_pb2.SummaryMetadata(
                plugin_data=summary_pb2.SummaryMetadata.PluginData(plugin_name='text'))
            tensor = tensor_pb2.TensorProto(
                dtype=7, string_val=[value.encode()])
            return summary_pb2.Summary.Value(tag=name, metadata=meta, tensor=tensor)

        value = np.asarray(value)
        ndim = len(value.shape)

        if ndim == 0:  # scalar
            return summary_pb2.Summary.Value(
                tag=name, simple_value=float(value))

        if ndim == 1:  # histogram
            return self._histogram_value(name, value)

        if ndim == 2:  # grayscale image (H, W)
            return self._image_value(name, value[..., None])

        if ndim == 3:  # image (H, W, C)
            return self._image_value(name, value)

        if ndim == 4:  # video (T, H, W, C)
            return self._gif_value(name, value)

        return None

    def _histogram_value(self, name, arr):
        from tensorboard.compat.proto import summary_pb2
        arr = arr.astype(np.float64).flatten()
        if len(arr) > 1024:
            arr = np.random.choice(arr, 1024, replace=False)
        counts, edges = np.histogram(arr, bins=min(30, len(arr)))
        histo = summary_pb2.HistogramProto(
            min=float(arr.min()),
            max=float(arr.max()),
            num=float(len(arr)),
            sum=float(arr.sum()),
            sum_squares=float((arr ** 2).sum()),
            bucket_limit=list(edges[1:]),
            bucket=list(counts.astype(float)),
        )
        return summary_pb2.Summary.Value(tag=name, histo=histo)

    def _image_value(self, name, arr):
        from tensorboard.compat.proto import summary_pb2
        from PIL import Image
        if arr.dtype != np.uint8:
            arr = np.clip(arr * 255, 0, 255).astype(np.uint8)
        H, W, C = arr.shape
        mode = 'L' if C == 1 else ('RGBA' if C == 4 else 'RGB')
        img = Image.fromarray(arr[:, :, 0] if C == 1 else arr, mode=mode)
        buf = io.BytesIO()
        img.save(buf, format='PNG')
        encoded = buf.getvalue()
        self._save_media(name, self._current_step, encoded, '.png')
        img_pb = summary_pb2.Summary.Image(
            height=H, width=W, colorspace=C,
            encoded_image_string=encoded)
        return summary_pb2.Summary.Value(tag=name, image=img_pb)

    def _gif_value(self, name, video):
        from tensorboard.compat.proto import summary_pb2
        from PIL import Image
        if video.dtype != np.uint8:
            video = np.clip(video * 255, 0, 255).astype(np.uint8)
        try:
            encoded = _encode_gif(video, self._fps)
        except Exception:
            return self._image_value(name, video[0])
        self._save_media(name, self._current_step, encoded, '.gif')
        # Save horizontal filmstrip PNG (all frames side-by-side)
        T, H, W, C = video.shape
        strip = video.transpose(1, 0, 2, 3).reshape(H, T * W, C)
        mode = 'L' if C == 1 else ('RGBA' if C == 4 else 'RGB')
        arr = strip[:, :, 0] if C == 1 else strip
        strip_buf = io.BytesIO()
        Image.fromarray(arr, mode).save(strip_buf, format='PNG')
        self._save_media(name, self._current_step, strip_buf.getvalue(), '.png')
        img_pb = summary_pb2.Summary.Image(
            height=H, width=W, colorspace=C,
            encoded_image_string=encoded)
        return summary_pb2.Summary.Value(tag=name, image=img_pb)

    def close(self):
        if self._writer:
            self._writer.close()


def _encode_gif(frames, fps):
    """Encode frames (T,H,W,C) as animated GIF bytes using PIL."""
    from PIL import Image
    T, H, W, C = frames.shape
    pil_frames = []
    for f in frames:
        if f.dtype != np.uint8:
            f = np.clip(f * 255, 0, 255).astype(np.uint8)
        mode = 'L' if C == 1 else 'RGB'
        pil_frames.append(Image.fromarray(f[:, :, 0] if C == 1 else f, mode))
    buf = io.BytesIO()
    pil_frames[0].save(
        buf, format='GIF', save_all=True,
        append_images=pil_frames[1:],
        duration=int(1000 / fps), loop=0)
    return buf.getvalue()
