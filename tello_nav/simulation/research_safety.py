"""Independent, latched policy for UNQUALIFIED Gazebo research only.

No model, ReactiveController or hardware adapter dependency. The policy runs on
its own thread; every dispatch checks its heartbeat and the original RGB age.
The existing PX4Adapter also retains its independent 300 ms stream watchdog.
"""
from dataclasses import dataclass
import math
import threading
import time
import numpy as np
from .safety_monitor import Velocity

LABEL = 'UNQUALIFIED — SIMULATION ONLY'
MAX_AGE = .150  # WALL seconds from ORIGINAL RGB receipt, including exchange IO.


def gt_clearance(depth, intrinsics, offset):
    """Minimum Z distance inside a conservative body sweep; no model scaling.

    Pinned zero-rotation mount only, checked by the harness. Use pixel centers.
    0.5 m body radius plus 0.1 m sweep margin excludes floor below the body.
    Unknown central data fails closed instead of implying infinite clearance.
    """
    if depth.shape != (intrinsics.height, intrinsics.width):
        return None
    k = np.asarray(intrinsics.k).reshape(3, 3)
    v, u = np.indices(depth.shape)
    valid = np.isfinite(depth) & (depth > 0)
    roi = valid[depth.shape[0]//4:3*depth.shape[0]//4,
                depth.shape[1]//3:2*depth.shape[1]//3]
    if roi.size == 0 or roi.mean() < .9:
        return None
    lateral = (u+.5-k[0, 2])/k[0, 0]*depth + offset[1]
    down = (v+.5-k[1, 2])/k[1, 1]*depth - offset[2]
    inside = valid & (np.abs(lateral) <= .6) & (np.abs(down) <= .5)
    return float(depth[inside].min()+offset[0]-.5) if inside.any() else None


@dataclass(frozen=True)
class Observation:
    now: float
    gt_received: float | None
    clock_received: float | None
    pose_received: float | None
    contacts_verified: float | None
    telemetry_received: float | None
    attitude_received: float | None
    connected: bool
    collision: bool
    clearance: float | None
    x: float
    y: float
    z: float
    speed: float
    yaw: float
    roll: float
    pitch: float
    sim_time: float
    error: str | None = None


def health_problem(o, active=False):
    if o.error:
        return o.error
    if not o.connected:
        return 'PX4 connection lost'
    if o.collision:
        return 'Gazebo collision'
    if any(not math.isfinite(v) for v in (o.now, o.x, o.y, o.z, o.speed,
                                          o.yaw, o.roll, o.pitch, o.sim_time)):
        return 'invalid simulator/telemetry value'
    if any(s is None or not math.isfinite(s) or not 0 <= o.now-s <= .5 for s in
           (o.gt_received, o.clock_received, o.pose_received, o.contacts_verified,
            o.telemetry_received, o.attitude_received)):
        return 'GT/clock/pose/contact/telemetry timeout'
    if abs((o.yaw-90+180)%360-180) > 10 or max(abs(o.roll), abs(o.pitch)) > 10:
        return 'heading/attitude envelope'
    if abs(o.y) > .55 or not -.3 <= o.x <= 4.6 or not -.1 <= o.z <= 2.1:
        return 'corridor position envelope'
    if o.speed > .4:
        return 'measured speed envelope'
    if active:
        if o.z < .3:
            return 'flight altitude below envelope'
        if o.clearance is None or not math.isfinite(o.clearance):
            return 'unknown GT clearance'
        if o.clearance <= 1.0:
            return 'GT clearance <= 1.0 m'
    return None


class Supervisor:
    def __init__(self, observe, emergency, *, clock=time.monotonic):
        self.observe, self.emergency, self.clock = observe, emergency, clock
        self.lock = threading.Lock()
        self.shutdown = threading.Event()
        self.active = False
        self.reason = None
        self.updated = None
        self.observation = None
        self.thread = threading.Thread(target=self._run, daemon=True,
                                       name='independent-research-supervisor')

    def start(self):
        self.thread.start()

    def stop(self, reason):
        with self.lock:
            self.reason = self.reason or reason

    def step(self):
        try:
            o = self.observe()
            reason = 'operator stop' if self.emergency() else health_problem(o, self.active)
        except Exception as exc:
            o, reason = None, 'supervisor input failed: '+str(exc)
        with self.lock:
            self.updated, self.observation = self.clock(), o
            self.reason = self.reason or reason

    def _run(self):
        while not self.shutdown.is_set():
            self.step()
            self.shutdown.wait(.025)

    def status(self):
        with self.lock:
            reason = self.reason
            if self.updated is None or not 0 <= self.clock()-self.updated <= .15:
                reason = reason or 'supervisor unresponsive'
            return reason, self.observation

    def close(self):
        self.shutdown.set()
        self.thread.join(timeout=1)


def arbitrate(requested, estimate, now, supervisor_reason, *, calibration_id, shape):
    """Only this result can cross the research harness's command boundary."""
    if supervisor_reason:
        return Velocity(), 'operator_stop' if supervisor_reason == 'operator stop' else 'safety_supervisor'
    if (estimate is None or not math.isfinite(estimate.received)
            or not 0 <= now-estimate.received <= MAX_AGE):
        return Velocity(), 'stale_depth'
    if (not all(math.isfinite(v) for v in (estimate.timestamp, estimate.processed, estimate.latency_s, estimate.valid_coverage))
            or estimate.processed > now or estimate.valid_coverage < .9
            or estimate.source != 'da3' or estimate.units != 'm' or estimate.convention != 'camera_z'
            or estimate.calibration_id != calibration_id or estimate.depth.shape != shape
            or not np.isfinite(estimate.depth).all() or np.any(estimate.depth <= 0)):
        return Velocity(), 'invalid_depth'
    if (any(not math.isfinite(v) for v in requested.values())
            or not 0 <= requested.forward_m_s <= .2
            or any(v != 0 for v in requested.values()[1:])):
        return Velocity(), 'safety_supervisor'
    return requested, 'DA3_controller' if requested.forward_m_s == 0 else None


class CommandBoundary:
    """Harness owns the only SDK adapter; model/monitor have no SDK reference."""
    def __init__(self, adapter, supervisor, calibration_id, shape):
        self._adapter, self.supervisor = adapter, supervisor
        self.calibration_id, self.shape = calibration_id, shape

    async def dispatch(self, requested, estimate):
        reason, _ = self.supervisor.status()
        applied, stop = arbitrate(requested, estimate, time.monotonic(), reason,
                                 calibration_id=self.calibration_id, shape=self.shape)
        # Recheck after array validation; never extend the original input deadline.
        reason, _ = self.supervisor.status()
        _, o = self.supervisor.status()
        if o is None or estimate is not None and not 0 <= o.sim_time-estimate.timestamp <= .5:
            reason = reason or 'model simulation timestamp stale/future'
        if reason or (estimate is not None and time.monotonic()-estimate.received > MAX_AGE):
            applied = Velocity()
            stop = ('operator_stop' if reason == 'operator stop' else
                    'safety_supervisor' if reason else 'stale_depth')
        await self._adapter.send(applied)
        return applied, stop
