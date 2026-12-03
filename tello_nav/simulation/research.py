"""UNQUALIFIED — SIMULATION ONLY. Separate operator-started research harness.

Normal runner/report qualification is never invoked or modified. Only the owned,
local prepared corridor SITL can be used. Check mode cannot take off.
"""
import argparse
import asyncio
from dataclasses import asdict, replace
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import threading
import time
import numpy as np
from tello_nav.controller import ControllerConfig, ReactiveController, ControlCommand
from tello_nav.replay.logging import plain
from . import demo
from .px4_adapter import PX4Adapter, verify_sitl
from .rgb_camera import GazeboRGBDCamera, sdf_intrinsics, rig_contract
from .runner import wait_ready, guarded
from .research_exchange import read_prediction
from .research_safety import (LABEL, MAX_AGE, Supervisor, Observation, CommandBoundary,
                              arbitrate, gt_clearance, health_problem)
from .safety_monitor import Limits, Velocity, map_command
from .shadow_feed import ActiveFeed

SCENARIOS = {'clear': dict(altitude=1.5, duration=12., travel=1.),
             'wall': dict(altitude=1.5, duration=35., travel=4.5),
             'failure': dict(altitude=.6, duration=35., travel=4.5)}


def context():
    c = demo.require_prepared()
    if c.get('world') != 'corridor' or not c.get('partition', '').startswith('ai_project_demo_'):
        raise PermissionError('Owned isolated corridor demonstration required')
    if (demo.identity(c['px4']['pid']) != c['px4']
            or os.environ.get('GZ_PARTITION') != c['partition']
            or os.environ.get('GZ_IP') != '127.0.0.1'):
        raise PermissionError('SITL identity/loopback Gazebo partition mismatch')
    verify_sitl(c['root'], c['px4']['pid'])
    sc = demo.read('shadow_config') or {}
    if not demo.alive(demo.read('shadow')) or sc.get('partition') != c['partition']:
        raise PermissionError('Live owned DA3 monitor/exchange required')
    output = Path(sc['output']).resolve()
    if output.parent != (demo.STATE/'shadow_runs').resolve():
        raise PermissionError('Prediction exchange must belong to current demo')
    identity = json.loads((output/'identity.json').read_text())
    if (identity.get('source') != 'da3' or identity.get('checkpoint') != 'depth-anything/DA3METRIC-LARGE'
            or not identity.get('checkpoint_sha256')
            or identity.get('model_metadata',{}).get('inference_configuration') !=
               dict(resolution=504,precision='native',path='fast',sky_policy='legacy_fill')):
        raise PermissionError('Real DA3 Metric Large checkpoint identity required')
    status = subprocess.check_output([str(Path(c['root'])/'build/px4_sitl_default/bin/px4-commander'),
                                      'status'], text=True, timeout=5)
    if '[commander] Disarmed' not in status:
        raise PermissionError('Research must begin on ground with Disarmed confirmed')
    return c, output, identity


async def run(args):
    c, prediction_dir, identity = context()
    if args.action=='start':
        deadline=time.monotonic()+2
        while demo.read('flight') != demo.identity(os.getpid()) and time.monotonic()<deadline:
            await asyncio.sleep(.01)
        if not c.get('flown') or demo.read('flight') != demo.identity(os.getpid()):
            raise PermissionError('Movement requires the owned manual demo_research.sh start lifecycle')
    out = Path(args.output);out.mkdir(parents=True, exist_ok=False)
    cfg = ControllerConfig(**json.loads((demo.PROJECT/'simulation/configs/x500.json').read_text())['controller'])
    limits = Limits(horizontal_m_s=.2)  # RC 15/20 => requested 0.15 m/s; original controller unchanged.
    rig = c.get('camera_overlay') or c['root']
    rk, dk = sdf_intrinsics(rig)
    extr = rig_contract(rig)
    mount = np.asarray(extr['camera_link_pose_x500'])
    sensor = np.asarray(extr['sensor_pose_camera_link'])
    if mount.shape != (6,) or sensor.shape != (6,) or not np.allclose(mount[3:]+sensor[3:], 0):
        raise PermissionError('Only the verified zero-rotation X500 camera mount is supported')
    offset = mount[:3]+sensor[:3]
    camera = GazeboRGBDCamera(calibration=(rk, dk))
    adapter = PX4Adapter(root=c['root'], pid=c['px4']['pid'], simulation_only=True)
    adapter.simulation_snapshot = camera.snapshot
    emergency = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, emergency.set)
    estop_file = demo.STATE/'research_estop.json'
    def stopped():
        return emergency.is_set() or estop_file.exists()
    phase = 'preflight';last_control = time.monotonic();cache = [-1, None];contact_graph = [0., None]
    def observe():
        s, t = camera.snapshot(), adapter.telemetry
        f, p = s['frame'], s['pose'] or {}
        if time.monotonic()-contact_graph[0] >= .2:
            publishers, _ = camera.node.topic_info('/wall_contacts')
            verified = bool(publishers) and all(x.msg_type_name=='gz.msgs.Contacts' for x in publishers)
            contact_graph[:] = [time.monotonic(), time.monotonic() if verified else None]
        if f is not None and f.index != cache[0]:
            cache[:] = [f.index, gt_clearance(f.depth, dk, offset)]
        clearance = min(cache[1], 6.-p.get('x', 0)-.5) if cache[1] is not None else None
        error = s['error'] or adapter.failure
        if phase in ('takeoff','active'):
            e_health = read_prediction(prediction_dir/'prediction.npz')
            if e_health is None or not 0 <= time.monotonic()-e_health.received <= 1.:
                error = error or 'model unresponsive for 1 WALL second'
        if phase == 'active' and time.monotonic()-last_control > .3:
            error = error or 'controller loop unresponsive'
        if phase == 'active' and t.mode != 'OFFBOARD':
            error = error or 'OFFBOARD mode lost'
        return Observation(time.monotonic(), f.received if f else None,
            s['clock_received'], s['pose_received'], contact_graph[1], t.received,
            t.attitude_received, t.connected, s['collision'], clearance,
            p.get('x', math.nan), p.get('y', math.nan), p.get('z', math.nan),
            math.hypot(t.vn, t.ve), t.yaw_deg, t.roll_deg, t.pitch_deg,
            s['sim_time'] if s['sim_time'] is not None else math.nan, error)
    supervisor = Supervisor(observe, stopped)
    boundary = CommandBoundary(adapter, supervisor, rk.fingerprint, (rk.height, rk.width))
    feed = ActiveFeed(demo.STATE/'active.json')
    log = (out/'commands.jsonl').open('w')
    report = dict(label=LABEL, qualified=False, flight_requested=args.action=='start',
                  scenario=args.scenario, model_identity=identity, endpoint='udpin://127.0.0.1:14540',
                  partition=c['partition'], preflight_passed=False, final_vehicle_state='not_armed',
                  supervisor_interventions=[], stop_reason=None, error=None)
    final_reason = None;latest_row = {};fresh_indices = set()
    def publish(**fields):
        nonlocal latest_row
        latest_row = dict(latest_row, mode=LABEL, monotonic_time_s=time.monotonic(), **fields)
        feed.publish(latest_row)
    async def supervised(coro):
        async def fault():
            while True:
                reason, _ = supervisor.status()
                if reason:
                    raise RuntimeError(reason)
                await asyncio.sleep(.02)
        task, watch = asyncio.create_task(coro), asyncio.create_task(fault())
        try:
            done, _ = await asyncio.wait((task, watch), return_when=asyncio.FIRST_COMPLETED)
            if watch in done:
                task.cancel();await asyncio.gather(task, return_exceptions=True)
                await watch
            return await task
        finally:
            watch.cancel();await asyncio.gather(watch, return_exceptions=True)
    try:
        initial = await wait_ready(camera)
        if math.hypot(initial['pose']['x'], initial['pose']['y']) > .3 or abs(initial['pose']['z']) > .3:
            raise PermissionError('Fresh ground spawn at origin required')
        await guarded(adapter.connect(), emergency)
        deadline = time.monotonic()+15
        while adapter.telemetry.attitude_received is None or adapter.telemetry.mode=='UNKNOWN':
            if time.monotonic()>deadline:
                raise TimeoutError('PX4 attitude/mode not ready')
            await asyncio.sleep(.05)
        await asyncio.to_thread(supervisor.step)
        supervisor.start()
        publish(controller_state='PREFLIGHT', stop_reason='preflight', supervisor_reason=None,
                applied_velocity=plain(Velocity()))
        deadline = time.monotonic()+60
        while len(fresh_indices) < 3:
            supervisor_reason, o = supervisor.status()
            if supervisor_reason:
                raise RuntimeError(supervisor_reason)
            e = await asyncio.to_thread(read_prediction, prediction_dir/'prediction.npz')
            _, reason = arbitrate(Velocity(.15), e, time.monotonic(), None,
                                  calibration_id=rk.fingerprint, shape=(rk.height, rk.width))
            if reason is None and e is not None and 0 <= o.sim_time-e.timestamp <= cfg.max_frame_age_s:
                fresh_indices.add(e.index)
            if time.monotonic()>deadline:
                raise TimeoutError('Need three distinct actual DA3 predictions <=150 ms before arming')
            await asyncio.sleep(.02)
        # Real connected, disarmed setpoint test: operator-stop gate must send ZERO.
        test_gate = Supervisor(observe, lambda: True)
        test_gate.step()
        test_boundary = CommandBoundary(adapter, test_gate, rk.fingerprint, (rk.height, rk.width))
        zero, why = await test_boundary.dispatch(Velocity(.15), e)
        if zero != Velocity() or why != 'operator_stop':
            raise RuntimeError('Emergency-stop arbitration self-test failed')
        unsafe = health_problem(replace(o, clearance=.1, z=1.5), active=True)
        blocked, why2 = arbitrate(Velocity(.15), e, time.monotonic(), unsafe,
                                  calibration_id=rk.fingerprint, shape=(rk.height, rk.width))
        if not unsafe or blocked != Velocity() or why2 != 'safety_supervisor':
            raise RuntimeError('GT veto self-test failed')
        report.update(preflight_passed=True, distinct_fresh_predictions=len(fresh_indices),
                      emergency_stop_zero_sent=True, GT_veto_zero_verified=True,
                      supervisor_heartbeat_verified=True, contact_publisher_verified=True,
                      contact_stream_semantics='event-only; silence is not a heartbeat; publisher checked every 0.2 WALL s',
                      disarmed_pose=initial['pose'])
        if args.action == 'check':
            final_reason = 'non_flying_check_complete'
            return report
        if not args.acknowledge_unqualified:
            raise PermissionError('Explicit --acknowledge-unqualified required; no arming')
        if stopped():
            raise RuntimeError('operator stop')
        # Re-check admission immediately before takeoff; no stale preflight result can arm.
        e = await asyncio.to_thread(read_prediction, prediction_dir/'prediction.npz')
        _, admission = arbitrate(Velocity(.15), e, time.monotonic(), supervisor.status()[0],
                                 calibration_id=rk.fingerprint, shape=(rk.height, rk.width))
        if admission:
            raise RuntimeError('pre-arm admission: '+admission)
        phase = 'takeoff'
        publish(controller_state='TAKEOFF / HOVER', stop_reason=None)
        await supervised(adapter.takeoff(SCENARIOS[args.scenario]['altitude']))
        phase = 'active';last_control = time.monotonic();supervisor.active = True
        now_sim = camera.snapshot()['sim_time'];start_sim = now_sim;start_wall = time.monotonic()
        origin = camera.snapshot()['pose'];controller = ReactiveController(cfg, clock=lambda: now_sim)
        cmd = ControlCommand();requested = Velocity();last_index = -1
        moving = False;last_fresh = time.monotonic();terminal = None
        while terminal is None:
            last_control = time.monotonic()
            e = await asyncio.to_thread(read_prediction, prediction_dir/'prediction.npz')
            s = camera.snapshot();now_sim = s['sim_time'];t = adapter.telemetry
            reason, o = supervisor.status()
            if o is None:
                raise RuntimeError('supervisor observation absent')
            # No GT reaches this controller. Only a fresh, unmodified DA3 map can enter it.
            _, validation = arbitrate(Velocity(.15), e, time.monotonic(), None,
                                      calibration_id=rk.fingerprint, shape=(rk.height, rk.width))
            if validation is None and e is not None:
                if not 0 <= now_sim-e.timestamp <= cfg.max_frame_age_s:
                    requested = Velocity();validation = 'stale_depth'
                else:
                    last_fresh = time.monotonic()
                if validation is None and e.index != last_index:
                    cmd = controller.compute(e.depth, e.timestamp,
                        {'reliable': t.sim_received is not None, 'speed_mps': t.speed,
                         'timestamp': t.sim_received})
                    requested = map_command(cmd, limits);last_index = e.index
            if validation is not None:
                requested_now = Velocity()
            else:
                requested_now = requested
            travel = math.hypot(o.x-origin['x'], o.y-origin['y'])
            if stopped():
                supervisor.stop('operator stop')
            elif now_sim-start_sim >= SCENARIOS[args.scenario]['duration'] or time.monotonic()-start_wall > 180:
                terminal = 'experiment_timeout'
            elif travel >= SCENARIOS[args.scenario]['travel']:
                terminal = 'experiment_timeout'  # Planned distance limit; never counted as model detection.
            elif time.monotonic()-last_fresh > 1.0:
                terminal = validation or 'stale_depth'
            elif moving and validation is None and cmd.state in ('BRAKE', 'STOP'):
                terminal = 'DA3_controller'
            if terminal:
                requested_now = Velocity()
            applied, stop_reason = await boundary.dispatch(requested_now, e)
            reason, o = supervisor.status()
            stop_reason = stop_reason if reason else terminal or validation or stop_reason
            if reason:
                terminal = 'operator_stop' if reason == 'operator stop' else 'safety_supervisor'
                stop_reason = terminal
            moving |= applied.forward_m_s > 0 and t.speed > .05
            row = dict(simulation_time_s=now_sim, controller_state=cmd.state,
                DA3_command=plain(cmd), requested_velocity=plain(requested), applied_velocity=plain(applied),
                stop_reason=stop_reason, supervisor_reason=reason,
                supervisor_override=bool(reason), actual_speed_m_s=t.speed, position=s['pose'],
                wall_clearance_m=o.clearance, prediction_index=e.index if e else None,
                prediction_age_wall_s=time.monotonic()-e.received if e else None,
                prediction_SIM=e.timestamp if e else None, collision=s['collision'],
                prediction_sha256=hashlib.sha256(e.depth.tobytes()).hexdigest() if e else None)
            publish(**row);log.write(json.dumps(latest_row, allow_nan=False)+'\n');log.flush()
            if reason and not report['supervisor_interventions']:
                report['supervisor_interventions'].append(latest_row.copy())
            if terminal:
                final_reason = terminal
                break
            await asyncio.sleep(.04)
    except BaseException as exc:
        report['error'] = f'{type(exc).__name__}: {exc}'
        final_reason = 'operator_stop' if stopped() else 'safety_supervisor'
        supervisor.stop('operator stop' if stopped() else report['error'])
        if args.action == 'check':
            raise
    finally:
        phase = 'landing'
        try:
            await adapter.land()
        except Exception as exc:
            report['landing_error'] = str(exc)
        if supervisor.thread.ident is not None:
            supervisor.close()
        if supervisor.reason and supervisor.reason != 'operator stop' and not report['supervisor_interventions']:
            report['supervisor_interventions'].append(dict(reason=supervisor.reason,phase=phase,monotonic_time_s=time.monotonic()))
        report.update(stop_reason=final_reason, model_obstacle_stop=final_reason=='DA3_controller' and 'obstacle' in latest_row.get('DA3_command',{}).get('reason',''),
                      collision_events=camera.snapshot()['collision_events'],
                      final_vehicle_state='landing_unconfirmed' if adapter.armed else 'landed_disarmed' if args.action=='start' and report['preflight_passed'] else 'not_armed',
                      lifecycle=adapter.lifecycle, supervisor_observation=asdict(supervisor.observation) if supervisor.observation else None)
        # A supervisor intervention can NEVER be counted as a DA3 success.
        if report['supervisor_interventions'] or report['error']:
            report['model_obstacle_stop'] = False
        publish(controller_state='FINISHED', stop_reason=final_reason,
                supervisor_reason=supervisor.reason, applied_velocity=plain(Velocity()))
        (out/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False))
        feed.close();log.close();camera.close();await adapter.close()
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['check', 'start'])
    p.add_argument('--scenario', choices=SCENARIOS, default='wall')
    p.add_argument('--output', required=True)
    p.add_argument('--acknowledge-unqualified', action='store_true')
    args = p.parse_args()
    if args.action=='start' and not args.acknowledge_unqualified:
        p.error('UNQUALIFIED — SIMULATION ONLY; explicit --acknowledge-unqualified required')
    try:
        result = asyncio.run(run(args));print(json.dumps(result, indent=2))
        if result.get('error'):
            raise SystemExit(1)
    except Exception as exc:
        p.exit(1, str(exc)+'\n')

if __name__ == '__main__':
    main()
