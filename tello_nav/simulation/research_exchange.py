"""Bounded, atomic real-prediction exchange; original receipt time is immutable."""
import json
import math
import queue
import threading
from pathlib import Path
import numpy as np
from .depth_provider import Estimate

class PredictionWriter:
    def __init__(self, path):
        self.path = Path(path)
        self.queue = queue.Queue(1)
        self.stopped = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def publish(self, estimate):
        try:
            self.queue.put_nowait(estimate)
        except queue.Full:
            try:
                self.queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self.queue.put_nowait(estimate)
            except queue.Full:
                pass

    def _run(self):
        while not self.stopped.is_set():
            try:
                e = self.queue.get(timeout=.1)
            except queue.Empty:
                continue
            meta = {k: getattr(e, k) for k in ('index', 'timestamp', 'received', 'processed',
                    'latency_s', 'source', 'valid_coverage', 'calibration_id', 'units', 'convention')}
            try:
                tmp = self.path.with_suffix('.tmp')
                with tmp.open('wb') as f:
                    np.savez(f, depth=e.depth, metadata=json.dumps(meta))
                tmp.replace(self.path)
            except OSError:
                pass  # Missing exchange becomes stale; never extend the receipt deadline.

    def close(self):
        self.stopped.set()
        self.thread.join(timeout=.5)


def read_prediction(path):
    try:
        with np.load(path, allow_pickle=False) as f:
            meta = json.loads(str(f['metadata']))
            e = Estimate(depth=f['depth'].copy(), **meta)
        if (e.source != 'da3' or not isinstance(e.index,int) or e.index < 0
                or not all(math.isfinite(v) for v in (e.timestamp,e.received,e.processed,e.latency_s,e.valid_coverage))):
            return None
        return e
    except (OSError, ValueError, KeyError, TypeError, EOFError):
        return None
