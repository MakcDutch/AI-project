"""Source-explicit estimates and latest-only asynchronous neural inference."""
from dataclasses import dataclass
import hashlib
import importlib.util
import json
from pathlib import Path
import threading
import time

import numpy as np

from tello_nav.replay.model_provider import create_model_provider
from tello_nav.replay.video import Frame

SOURCES = ('gazebo_gt', 'da3', 'metric3d')
CHECKPOINTS = {'da3': 'depth-anything/DA3METRIC-LARGE',
               'metric3d': 'metric_depth_vit_small_800k.pth'}


@dataclass(frozen=True)
class Estimate:
    index: int
    timestamp: float
    received: float  # Original image receipt, NOT inference completion!
    depth: np.ndarray
    processed: float
    latency_s: float
    source: str
    valid_coverage: float
    calibration_id: str | None = None
    units: str = 'm'
    convention: str = 'camera_z'

    def __post_init__(self):
        if self.units != 'm' or self.convention != 'camera_z':
            raise ValueError('simulation requires optical-axis Z meters')
        if (self.depth.ndim != 2 or not np.issubdtype(self.depth.dtype, np.floating)
                or self.processed < self.received or self.latency_s < 0):
            raise ValueError('invalid depth estimate contract')


def validate_prediction(depth, shape):
    if (not isinstance(depth, np.ndarray) or depth.shape != shape
            or not np.issubdtype(depth.dtype, np.number) or np.iscomplexobj(depth)):
        raise ValueError('prediction must align exactly with the input RGB image')
    depth = depth.astype('f4', copy=True)
    depth[~np.isfinite(depth) | (depth <= 0)] = np.nan
    return depth


class GroundTruthProvider:
    source = 'gazebo_gt'
    error = None
    dropped = 0
    def __init__(self, camera):
        self.camera = camera
    def latest(self):
        frame = self.camera.snapshot()['frame']
        if frame is None:
            return None
        return Estimate(frame.index, frame.timestamp, frame.received, frame.depth,
                        frame.received, 0., self.source, float(np.isfinite(frame.depth).mean()))
    def close(self):
        pass


class NeuralProvider:
    """At most one running input and one latest observation; no FIFO backlog.

    No GT is passed to this object or to the shared model adapter. Predictions
    keep their original RGB capture/receipt times even if they finish late.
    """
    def __init__(self, source, backend, calibration_id):
        if source not in SOURCES[1:]:
            raise ValueError('not a neural source')
        self.source, self.backend, self.calibration_id = source, backend, calibration_id
        self.condition = threading.Condition()
        self.pending = self.result = None
        self.error = None
        self.dropped = 0
        self.last_submitted = -1
        self.stopping = False
        self.worker = threading.Thread(target=self._work, daemon=True, name=source+'-latest-only')
        self.worker.start()

    def submit(self, frame):
        if frame is None:
            return
        with self.condition:
            if frame.index <= self.last_submitted or self.error or self.stopping:
                return
            self.last_submitted = frame.index
            if self.pending is not None:
                self.dropped += 1
            self.pending = frame
            self.condition.notify()

    def _work(self):
        while True:
            with self.condition:
                self.condition.wait_for(lambda: self.pending is not None or self.stopping)
                if self.stopping:
                    return
                frame, self.pending = self.pending, None
            try:
                start = time.monotonic()
                depth = validate_prediction(self.backend.predict(Frame(frame.index, frame.timestamp,
                    frame.rgb, 'gazebo_simulation_capture')), frame.rgb.shape[:2])
                end = time.monotonic()
                result = Estimate(frame.index, frame.timestamp, frame.received, depth, end,
                    end-start, self.source, float(np.isfinite(depth).mean()), self.calibration_id)
                with self.condition:
                    self.result = result
            except Exception as exc:
                with self.condition:
                    self.error = f'{type(exc).__name__}: {exc}'
                    self.result = None
                return

    def latest(self):
        with self.condition:
            return self.result

    def close(self):
        with self.condition:
            self.stopping = True
            self.pending = None
            self.condition.notify()
        self.worker.join(timeout=1)  # Never hold up landing on a blocked GPU call.


class PrecisionBackend:
    """Optional measured Metric3D autocast; original wrapper owns all geometry."""
    def __init__(self, backend):
        self.backend, self.model = backend, backend.model
    def predict(self, frame):
        import torch
        with torch.autocast(device_type='cuda', dtype=torch.float16):
            return self.backend.predict(frame)
    def metadata(self):
        return dict(self.backend.metadata(), precision='cuda_fp16_autocast')


def model_backend(source, calibration_path, device, allow_download, precision='native',da3_config=None):
    if da3_config is not None:
        from tello_nav.replay.da3_optimized import DA3_CONFIGS,optimized_provider
        if source!='da3' or precision!='native' or da3_config not in DA3_CONFIGS:
            raise ValueError('explicit DA3 config requires source da3, native outer precision and a known configuration')
    required = ['torch','torchvision','depth_anything_3'] if source == 'da3' else ['torch','torchvision','mmcv','timm']
    missing = [name for name in required if importlib.util.find_spec(name) is None]
    if missing:
        raise RuntimeError('missing neural dependencies: ' + ', '.join(missing))
    # Existing wrappers own all normalization, resizing and canonical->metric scaling.
    backend = create_model_provider(source, calibration_path, device=device,
                                    allow_model_download=allow_download)
    if da3_config is not None:return optimized_provider(backend,DA3_CONFIGS[da3_config])
    if precision != 'native':
        if precision != 'fp16' or source != 'metric3d' or not device.startswith('cuda'):
            raise ValueError('fp16 autocast option supports Metric3D on CUDA only; DA3 keeps its own precision')
        return PrecisionBackend(backend)
    return backend


def model_identity(source, backend):
    """Identify actual checkpoint bytes when exposed by the existing loader cache."""
    import torch
    paths = []
    if source == 'metric3d':
        paths = [Path(torch.hub.get_dir()) / 'checkpoints' / CHECKPOINTS[source]]
    else:
        from huggingface_hub import try_to_load_from_cache
        path = try_to_load_from_cache(CHECKPOINTS[source], 'model.safetensors')
        if isinstance(path, str):
            paths = [Path(path)]
    hashes = {}
    for path in paths:
        if path.is_file():
            digest = hashlib.sha256()
            with path.open('rb') as handle:
                for chunk in iter(lambda: handle.read(1024*1024), b''):
                    digest.update(chunk)
            hashes[path.name] = digest.hexdigest()
    import inspect
    wrapper = Path(inspect.getfile(type(backend.model)))
    adapter = Path(inspect.getfile(type(backend)))
    metadata = backend.metadata().copy()
    metadata.pop('calibration', None)  # Compare geometry, not a run-specific pathname.
    gpu = torch.cuda.get_device_properties(0) if str(backend.model.device).startswith('cuda') else None
    return dict(source=source, checkpoint=CHECKPOINTS[source], checkpoint_sha256=hashes,
                torch_version=torch.__version__, device=str(backend.model.device),
                gpu=(dict(name=gpu.name, total_memory=gpu.total_memory, capability=[gpu.major,gpu.minor]) if gpu else None),
                cuda_runtime=torch.version.cuda, torch_cpu_threads=torch.get_num_threads(),
                wrapper_sha256=hashlib.sha256(wrapper.read_bytes()).hexdigest(),
                shared_adapter_sha256=hashlib.sha256(adapter.read_bytes()).hexdigest(),
                model_metadata=metadata)


def validate_navigation_report(path, source, calibration_id, identity, rig):
    if not path:
        raise ValueError('neural flight requires --perception-report from stationary perception first')
    report = json.loads(Path(path).read_text())
    result = report.get('sources', {}).get(source, {})
    if (report.get('schema') != 'gazebo_rgb_perception_v2'
            or report.get('platform_model') != 'x500_depth_0'
            or report.get('rig') != rig or report.get('calibration_id') != calibration_id
            or result.get('identity') != identity or not identity['checkpoint_sha256']
            or result.get('eligible_for_navigation') is not True):
        raise ValueError('stationary metric/alignment/performance gate not passed for this exact camera/model/device')
    # Do not trust a hand-edited boolean or a single lucky sample.
    if not navigation_eligible(result.get('measurements', [])):
        raise ValueError('stationary report measurements do not meet navigation gates')


def navigation_eligible(rows):
    if len(rows) < 5:
        return False
    good = all(r.get('metrics', {}).get('paired_coverage', 0) >= .9
               and r['metrics']['AbsRel'] <= .25
               and .75 <= r['metrics']['median_scale_ratio'] <= 1.25
               and r.get('sector_coverage_ok', False) for r in rows)
    latency = [r['receipt_to_completion_wall_s'] for r in rows]
    # Additional conservative .15 WALL-second admission ceiling; this is distinct
    # from the controller's .15 SIM-second reaction parameter. Keep runtime deadlines unchanged.
    duration = rows[-1]['completed_monotonic_s']-rows[0]['started_monotonic_s']
    return bool(good and np.percentile(latency, 95) <= .15 and duration > 0 and len(rows)/duration >= 5)
