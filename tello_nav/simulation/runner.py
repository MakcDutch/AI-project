"""Real Gazebo/PX4 experiment coordinator; no fake backend or hardware path."""
import argparse
import asyncio
from dataclasses import asdict
import json
import math
from pathlib import Path
import signal
import time
import numpy as np

from tello_nav.controller import ControllerConfig, ReactiveController, ControlCommand
from tello_nav.controller.sectors import analyze, SectorConfig
from tello_nav.replay.logging import plain, write_results
from .gazebo_camera import GazeboCamera
from .depth_provider import (GroundTruthProvider, NeuralProvider, SOURCES, model_backend,
                             model_identity, validate_navigation_report)
from .rgb_camera import GazeboRGBDCamera, rig_contract, sdf_intrinsics
from .px4_adapter import PX4Adapter
from .safety_monitor import Limits, SafetyMonitor, Velocity, map_command


async def wait_ready(camera, timeout=25):
    deadline = time.monotonic()+timeout
    while time.monotonic() < deadline:
        if camera.topic is None:
            try:
                camera.discover()
            except RuntimeError:
                pass
        s = camera.snapshot()
        if (s['frame'] and s['pose'] and s['sim_time'] is not None
                and '/wall_contacts' in camera.node.topic_list()):
            if s['error']:
                raise RuntimeError(s['error'])
            if not all(v.known for v in analyze(s['frame'].depth, SectorConfig()).values()):
                raise RuntimeError('depth stream has insufficient valid coverage before arming')
            if not 0 <= s['sim_time']-s['frame'].timestamp < .5:
                raise RuntimeError('depth and world clock do not share a fresh simulation epoch')
            return s
        await asyncio.sleep(.1)
    raise TimeoutError(f'Gazebo depth/clock/X500 pose/wall contact not ready: {camera.snapshot()["error"]}')


def summarize(records, experiment, error=None):
    flying = [r for r in records if r.get('position') and
              all(isinstance(v,(int,float)) and math.isfinite(v) for v in
                  (r.get('actual_speed_m_s'), r.get('simulation_time_s'),r.get('travel_m'),
                   r.get('wall_clearance_m'),*(r['position'].get(k) for k in ('x','y','z'))))]
    data_gaps = len(flying)!=len(records)
    moving = next((r for r in flying if r['controller_state']=='FORWARD' and r['actual_speed_m_s']>.1), None)
    detection = next((r for r in flying if moving and r['simulation_time_s']>moving['simulation_time_s']
                      and (r['controller_state']=='BRAKE'
                           or (r['safety_event'] and experiment=='stale'))), None)
    stopped = None
    if detection:
        # Require a continuous second below 8cm/s, rather than one noisy sample.
        since = None
        for r in flying:
            if r['simulation_time_s'] < detection['simulation_time_s']:
                continue
            if r['actual_speed_m_s'] < .08:
                since = r if since is None else since
                if r['simulation_time_s']-since['simulation_time_s'] >= 1:
                    stopped = since
                    break
            else:
                since = None
    collisions = any(r['collision'] for r in records)
    contact_verified = bool(records) and all(r['contact_monitor_available'] for r in records)
    movement = max((r['travel_m'] for r in flying), default=0)
    peak = max((r['actual_speed_m_s'] for r in flying), default=0)
    min_clearance = min((r['wall_clearance_m'] for r in flying), default=None)
    safety = sorted({r['safety_event'] for r in records if r['safety_event']})
    depths = [r['center_depth_m'] for r in flying if r['center_depth_m'] is not None]
    decreasing_depth = len(depths)>2 and depths[0]-min(depths)>.5
    common = error is None and not data_gaps and not collisions and contact_verified and peak>.1
    if experiment == 'clear':
        success = common and movement>.75 and not safety and any(r['controller_state']=='FORWARD' for r in flying)
    elif experiment == 'wall':
        success = (common and decreasing_depth and detection is not None and stopped is not None
                   and min_clearance>.65 and not safety)
    else:
        success = (common and stopped is not None and any(r['depth_interrupted'] for r in flying)
                   and any('timeout' in event for event in safety))
    return dict(experiment=experiment, success=success, error=error, measurement_gaps=data_gaps,
                collision=collisions if contact_verified else None,
                contact_monitor_verified=contact_verified, minimum_clearance_m=min_clearance,
                actual_stopping_distance_m=(stopping_path(flying, detection, stopped)
                                            if stopped and detection else None),
                detection_to_stop_s=(stopped['simulation_time_s']-detection['simulation_time_s']
                                     if stopped and detection else None),
                peak_velocity_m_s=peak, travel_m=movement, depth_decreased=decreasing_depth,
                safety_events=safety, final_controller_state=flying[-1]['controller_state'] if flying else None,
                final_flight_mode=flying[-1]['flight_mode'] if flying else None)


def stopping_path(rows, detection, stopped):
    segment = [r for r in rows if detection['simulation_time_s']<=r['simulation_time_s']<=stopped['simulation_time_s']]
    return sum(math.dist(tuple(a['position'][k] for k in ('x','y')),
                         tuple(b['position'][k] for k in ('x','y')))
               for a,b in zip(segment,segment[1:]))


def finite_json(value):
    if isinstance(value, dict):
        return {k:finite_json(v) for k,v in value.items()}
    if isinstance(value, (list,tuple)):
        return [finite_json(v) for v in value]
    return None if isinstance(value,float) and not math.isfinite(value) else value


async def guarded(operation, emergency):
    task = asyncio.create_task(operation)
    stop = asyncio.create_task(emergency.wait())
    try:
        done, _ = await asyncio.wait((task,stop),return_when=asyncio.FIRST_COMPLETED)
        if stop in done:
            task.cancel()
            await asyncio.gather(task,return_exceptions=True)
            raise RuntimeError('manual emergency stop during initialization')
        return await task
    finally:
        stop.cancel()
        await asyncio.gather(stop,return_exceptions=True)


async def run(args):
    if getattr(args,'shadow_feed',None) and getattr(args,'depth_source','gazebo_gt')!='gazebo_gt':
        raise ValueError('shadow demo active path must be gazebo_gt')
    config = json.loads(Path(args.config).read_text())
    cfg = ControllerConfig(**config['controller'])
    limits = Limits(**config['limits'])
    if cfg.command_limit != limits.rc_limit:
        raise ValueError('controller and mapping RC limits must match')
    from .shadow_feed import ActiveFeed,active_loop_late
    feed=ActiveFeed(args.shadow_feed) if getattr(args,'shadow_feed',None) else None
    adapter = PX4Adapter(root=args.px4_root, pid=args.px4_pid, simulation_only=args.simulation_only)
    source = getattr(args, 'depth_source', 'gazebo_gt')
    camera = GazeboCamera() if source == 'gazebo_gt' else GazeboRGBDCamera(calibration=sdf_intrinsics(getattr(args, 'camera_rig', None) or args.px4_root))
    provider = GroundTruthProvider(camera) if source == 'gazebo_gt' else None
    feeder = None
    provider_identity = None
    rig = None
    adapter.simulation_snapshot = camera.snapshot
    monitor = SafetyMonitor(limits)
    emergency = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, emergency.set)
    records, events = [], []
    startup_evidence = None
    failure_evidence = None
    error = None
    now_sim = 0.0
    controller = ReactiveController(cfg, clock=lambda: now_sim)
    command, desired = ControlCommand(), Velocity()
    command_at, last_index, interrupted = None, None, False
    contact_available = False
    graph_checked = 0.0
    start_pose = None
    injection_at = None
    terminal_at = None
    last_frame = None
    evaluation = None
    printed_state = None
    try:
        initial = await wait_ready(camera)
        # This world/pose check precedes all arm/takeoff operations.
        p = initial['pose']
        if math.hypot(p['x'], p['y'])>.3 or abs(p['z'])>.5:
            raise RuntimeError('restart simulation: X500 must be at the documented origin on the ground')
        if source != 'gazebo_gt':
            from .perception import wait_pair
            # Model construction/inference run outside the control event loop, before arming.
            rgb, gt, rgb_k, depth_k = await guarded(asyncio.to_thread(wait_pair, camera, 30), emergency)
            rig = rig_contract(getattr(args, 'camera_rig', None) or args.px4_root)
            calibration_path = Path(args.output).with_suffix('.camera.json')
            calibration_path.parent.mkdir(parents=True, exist_ok=True)
            calibration_path.write_text(json.dumps(rgb_k.calibration_json(), indent=2))
            if not args.smoke and not args.perception_report:
                raise ValueError('neural flight requires --perception-report; run stationary perception first')
            backend = await guarded(asyncio.to_thread(model_backend, source, calibration_path,
                args.device, args.allow_model_download, args.precision), emergency)
            provider_identity = await guarded(asyncio.to_thread(model_identity, source, backend), emergency)
            if not args.smoke:
                validate_navigation_report(args.perception_report, source, rgb_k.fingerprint, provider_identity, rig)
            provider = NeuralProvider(source, backend, rgb_k.fingerprint)
            provider.submit(rgb)
            async def feed_rgb():
                while True:
                    rgb_state = camera.rgb_snapshot()
                    if rgb_state['error']:
                        monitor.stop('invalid RGB stream: ' + rgb_state['error'])
                    if not interrupted:
                        provider.submit(rgb_state['frame'])
                    await asyncio.sleep(.02)
            feeder = asyncio.create_task(feed_rgb())
            ready_deadline = time.monotonic() + 30
            while (provider.latest() is None or time.monotonic()-provider.latest().received > limits.sensor_timeout_s):
                if provider.error or emergency.is_set() or time.monotonic() > ready_deadline:
                    raise RuntimeError(provider.error or 'neural prediction not ready before arming')
                await asyncio.sleep(.02)
            neural_initial = provider.latest()
            if not all(v.known for v in analyze(neural_initial.depth, SectorConfig()).values()):
                raise RuntimeError('neural output has insufficient valid controller ROI coverage')
            if (time.monotonic()-neural_initial.received > limits.sensor_timeout_s
                    or not 0 <= camera.snapshot()['sim_time']-neural_initial.timestamp <= cfg.max_frame_age_s):
                raise RuntimeError('initial neural prediction is stale; refusing to arm')
        await guarded(adapter.connect(), emergency)
        if source != 'gazebo_gt' and (provider.error or camera.rgb_snapshot()['error']):
            raise RuntimeError(provider.error or camera.rgb_snapshot()['error'])
        if args.smoke:
            telemetry_deadline=time.monotonic()+10
            while (adapter.telemetry.mode=='UNKNOWN' or adapter.telemetry.attitude_received is None) and time.monotonic()<telemetry_deadline:
                await asyncio.sleep(.05)
            if adapter.telemetry.mode=='UNKNOWN' or adapter.telemetry.attitude_received is None:
                raise RuntimeError('stationary telemetry incomplete: mode/attitude unavailable')
            events.append('actual Gazebo depth + clock + model pose + MAVSDK telemetry received; no arming')
            startup_evidence = dict(depth_shape=list(initial['frame'].depth.shape),
                frame_timestamp_s=initial['frame'].timestamp,simulation_time_s=initial['sim_time'],
                selected_depth_source=source, selected_depth_shape=list(provider.latest().depth.shape),
                selected_capture_time_s=provider.latest().timestamp,
                inference_latency_s=provider.latest().latency_s,
                gazebo_pose=initial['pose'],telemetry=finite_json(asdict(adapter.telemetry)))
        else:
            # Compare measured PX4 heading to this world's documented spawn BEFORE
            # arming, as well as the existing post-hover check. A healthy GPS/home
            # flag alone did not expose a reproduced estimator heading mismatch.
            heading_deadline = time.monotonic()+15
            while adapter.telemetry.attitude_received is None and time.monotonic()<heading_deadline:
                await asyncio.sleep(.05)
            if (adapter.telemetry.attitude_received is None
                    or not math.isfinite(adapter.telemetry.yaw_deg)
                    or not 0<=time.monotonic()-adapter.telemetry.attitude_received<=limits.telemetry_timeout_s
                    or abs((adapter.telemetry.yaw_deg-90+180)%360-180)>10):
                raise RuntimeError('pre-arm PX4 heading disagrees with +X/east spawn; inspect estimator/magnetometer, no arming')
            await guarded(asyncio.wait_for(adapter.takeoff(), 300), emergency)
            initial = await wait_ready(camera)
            start_pose = initial['pose']
            # Yaw=0 ENU means east-facing, i.e. yaw=90 degrees in PX4 NED.
            if abs((adapter.telemetry.yaw_deg-90+180)%360-180)>10:
                raise RuntimeError('vehicle does not face world +X/east; restart simulation')
            start_sim = initial['sim_time']
            deadline = time.monotonic()+120
            last_cycle_wall=time.monotonic()
            while time.monotonic()<deadline:
                s, now = camera.snapshot(), time.monotonic()
                if feed is not None and active_loop_late(now,last_cycle_wall,limits.command_timeout_s):
                    monitor.stop('active GT loop deadline exceeded under shadow load')
                last_cycle_wall=now
                now_sim = s['sim_time'] if s['sim_time'] is not None else now_sim
                elapsed = now_sim-start_sim
                t = adapter.telemetry
                if source != 'gazebo_gt':
                    rgb_state = camera.rgb_snapshot()
                    if rgb_state['error']:
                        monitor.stop('invalid RGB stream: ' + rgb_state['error'])
                    if not interrupted:
                        provider.submit(rgb_state['frame'])
                    if provider.error:
                        monitor.stop('neural inference failed: ' + provider.error)
                frame = provider.latest()
                if args.experiment == 'stale' and elapsed>=4 and t.speed>.1:
                    if not interrupted:
                        injection_at = now_sim
                        events.append('depth consumption interrupted while camera publishing continues')
                    interrupted = True
                if not interrupted:
                    last_frame = frame
                frame = last_frame
                if frame and frame.index != last_index:
                    command = controller.compute(frame.depth, frame.timestamp,
                        {'reliable': t.sim_received is not None, 'speed_mps': t.speed,
                         'timestamp': t.sim_received})
                    desired = map_command(command, limits)
                    command_at = now
                    last_index = frame.index
                    evaluation = None
                    if source != 'gazebo_gt':
                        # Independent evaluation only; never fed into the provider or controller.
                        from .perception import metrics
                        from .rgb_camera import aligned_reference
                        pair = camera.pair(at=frame.timestamp, tolerance=.004)
                        if pair is not None:
                            rgb_eval, gt_eval, rgb_k_eval, gt_k_eval = pair
                            evaluation = dict(status='timestamp_paired',
                                pair_delta_s=abs(rgb_eval.timestamp-gt_eval.timestamp),
                                **metrics(frame.depth, aligned_reference(gt_eval.depth, gt_k_eval, rgb_k_eval)))
                if s['error']:
                    monitor.stop('invalid depth stream: '+s['error'])
                sim_age = now_sim-frame.timestamp if frame else math.inf
                if not 0<=sim_age<=limits.sensor_timeout_s:
                    monitor.stop('depth simulation timestamp timeout or future frame')
                required_stamps = (s['clock_received'], s['pose_received'], t.attitude_received)
                if any(stamp is None or not 0<=now-stamp<=limits.telemetry_timeout_s for stamp in required_stamps):
                    monitor.stop('world clock, pose, attitude or mode timeout')
                if t.mode != 'OFFBOARD':
                    monitor.stop('offboard mode lost')
                if adapter.failure:
                    monitor.stop(adapter.failure)
                if not all(math.isfinite(v) for v in (t.vn,t.ve,t.vd,t.north,t.east,t.down,t.yaw_deg)):
                    monitor.stop('nonfinite vehicle telemetry')
                elif math.hypot(t.vn,t.ve)>limits.horizontal_m_s+.2:
                    monitor.stop('measured horizontal speed exceeds envelope')
                p = s['pose'] or start_pose
                travel = math.hypot(p['x']-start_pose['x'], p['y']-start_pose['y'])
                clearance = 6.0-p['x']-.5  # conservative body radius, not camera depth
                applied, event = monitor.check(desired, now=now,
                    sensor_received=frame.received if frame else None,
                    telemetry_received=t.received, command_received=command_at,
                    connected=t.connected, altitude=p['z'], travel=travel, clearance=clearance,
                    collision=s['collision'], emergency=emergency.is_set())
                if event:
                    command = controller.compute(None, now_sim)
                    desired = Velocity()
                await asyncio.wait_for(adapter.send(applied), .25)
                if now-graph_checked>1:
                    pubs, _ = camera.node.topic_info('/wall_contacts')
                    contact_available = bool(pubs) and all(p.msg_type_name=='gz.msgs.Contacts' for p in pubs)
                    graph_checked = now
                if not contact_available:
                    monitor.stop('wall contact publisher unavailable')
                    await asyncio.wait_for(adapter.send(Velocity()),.25)
                    applied, event = Velocity(), monitor.reason
                if command.state != printed_state:
                    print(f't={now_sim:.3f} source={source} state={command.state} '
                          f'applied_forward={applied.forward_m_s:.3f} measured_speed={t.speed:.3f} '
                          f'clearance={clearance:.3f} safety={event}', flush=True)
                    printed_state = command.state
                center = controller.sectors.get('center')
                records.append(finite_json(dict(simulation_time_s=now_sim, elapsed_s=elapsed,
                    monotonic_time_s=now, frame_index=frame.index if frame else None,
                    frame_timestamp_s=frame.timestamp if frame else None,
                    depth_source=source, depth_units='m', depth_convention='camera_z',
                    inference_latency_s=frame.latency_s if frame else None,
                    processing_monotonic_s=frame.processed if frame else None,
                    prediction_valid_coverage=frame.valid_coverage if frame else None,
                    dropped_inference_frames=provider.dropped,
                    dropped_native_rgb_frames=(camera.native_reader.dropped if source!='gazebo_gt' and camera.native_reader else 0),
                    depth_evaluation=evaluation,
                    supervisor_intervention=(event if source != 'gazebo_gt' and event and
                        ('clearance' in event or 'contact' in event or 'envelope' in event) else None),
                    sensor_sim_latency_s=sim_age if math.isfinite(sim_age) else None,
                    sensor_receive_age_s=now-frame.received if frame else None,
                    sector_distances=plain(controller.sectors), center_depth_m=center.distance_m if center else None,
                    controller_state=command.state, controller_reason=command.reason,
                    desired_velocity=asdict(desired), applied_velocity=asdict(applied),
                    actual_velocity_ned={'north':t.vn,'east':t.ve,'down':t.vd},
                    actual_forward_m_s=t.forward_speed, actual_speed_m_s=t.speed,
                    telemetry_receive_time_s=t.received, telemetry_receive_sim_time_s=t.sim_received,
                    safe_distance_m=controller.safe_distance_m, position=p,
                    orientation_deg={'roll':t.roll_deg,'pitch':t.pitch_deg,'yaw':t.yaw_deg},
                    flight_mode=t.mode, wall_clearance_m=clearance, travel_m=travel,
                    safety_event=event, collision=s['collision'], contact_monitor_available=contact_available,
                    depth_interrupted=interrupted, depth_interruption_time_s=injection_at)))
                if feed is not None:feed.publish(records[-1])
                if event or command.state=='BRAKE':
                    terminal_at = terminal_at if terminal_at is not None else now_sim
                if terminal_at is not None and now_sim-terminal_at>4:
                    break
                if args.experiment=='clear' and travel>=1.0:
                    break
                if elapsed>=args.duration or emergency.is_set():
                    break
                await asyncio.sleep(.05)
    except Exception as exc:
        error = f'{type(exc).__name__}: {exc}'
        failed = camera.snapshot()
        if failed['frame'] is not None:
            path = Path(args.output).with_suffix('.failed_depth.npy')
            np.save(path, failed['frame'].depth)
            failure_evidence = dict(depth_file=str(path), simulation_time_s=failed['sim_time'],
                gazebo_pose=failed['pose'], telemetry=finite_json(asdict(adapter.telemetry)),
                sectors=plain(analyze(failed['frame'].depth, SectorConfig())))
        monitor.stop(error)
    finally:
        try:
            await adapter.land()
            events.append('landing confirmed and disarmed' if not adapter.armed else 'landing not confirmed')
        except Exception as exc:
            error = (error+'; ' if error else '')+f'landing failed: {exc}'
            events.append('landing failed; operator must inspect SITL console')
        await adapter.close()
        final_camera = camera.snapshot()
        if feeder is not None:
            feeder.cancel()
            await asyncio.gather(feeder, return_exceptions=True)
        if feed is not None:feed.close()
        camera.close()
        if provider is not None:
            provider.close()
        summary = summarize(records, args.experiment, error)
        if final_camera['collision']:
            summary['collision'] = True
            summary['success'] = False
        summary['final_vehicle_state'] = ('landed_disarmed' if (records or any(t['in_air'] for t in adapter.telemetry_history)) and not adapter.armed
                                          else 'landing_unconfirmed' if adapter.armed else 'not_armed')
        unique = {r['frame_index']: r for r in records if r['frame_index'] is not None}
        latencies = [r['inference_latency_s'] for r in unique.values() if r.get('inference_latency_s') is not None]
        wall_duration = records[-1]['monotonic_time_s']-records[0]['monotonic_time_s'] if len(records)>1 else 0
        summary['perception'] = dict(
            mean_latency_s=sum(latencies)/len(latencies) if latencies else None,
            p95_latency_s=(float(np.percentile(latencies,95)) if latencies else None),
            effective_fps_wall=len(unique)/wall_duration if wall_duration>0 else None,
            maximum_frame_age_wall_s=max((r['sensor_receive_age_s'] for r in records
                if r['sensor_receive_age_s'] is not None),default=None),
            dropped_frames=provider.dropped if provider is not None else None,
            state_transitions=sum(a['controller_state']!=b['controller_state'] for a,b in zip(records,records[1:])),
            depth_evaluations=[r['depth_evaluation'] for r in unique.values() if r.get('depth_evaluation')])
        summary['depth_source'] = source
        summary['supervisor_intervention_count'] = sum(
            bool(r.get('supervisor_intervention')) and (i == 0 or
            r.get('supervisor_intervention') != records[i-1].get('supervisor_intervention'))
            for i, r in enumerate(records))
        if summary['supervisor_intervention_count']:
            summary['success'] = False
        summary['collision_event_count'] = len(final_camera['collision_events'])
        if args.smoke:
            summary = dict(smoke=True, success=error is None, error=error, armed=False)
        write_results(args.output, records, dict(source='actual Gazebo/PX4 only',
            experiment=args.experiment, depth_source=source, model_identity=provider_identity,
            camera_rig=rig, rgb_transport=getattr(camera,'transport',None),
            rgb_calibration_source=('verified_sdf_pinhole' if source!='gazebo_gt' else None),
            rgb_topic=getattr(camera, 'rgb_topic', None), depth_topic=camera.topic, controller=plain(cfg),
            limits=plain(limits), events=events, startup_evidence=startup_evidence, failure_evidence=failure_evidence, collision_events=final_camera['collision_events'],
            telemetry_history=finite_json(adapter.telemetry_history),lifecycle=adapter.lifecycle,summary=summary))
        print(json.dumps(summary, indent=2))
    return 0 if summary['success'] else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--simulation-only', action='store_true', required=True)
    parser.add_argument('--px4-root', required=True)
    parser.add_argument('--px4-pid', required=True, type=int)
    parser.add_argument('--experiment', choices=['clear','wall','stale'], default='wall')
    parser.add_argument('--depth-source', choices=SOURCES, default='gazebo_gt')
    parser.add_argument('--shadow-feed',help='one-way GT telemetry snapshot for independent read-only monitor')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--precision', choices=['native','fp16'], default='native')
    parser.add_argument('--allow-model-download', action='store_true')
    parser.add_argument('--perception-report', help='stationary model/calibration/performance verification JSON')
    parser.add_argument('--camera-rig', help='optional generated SDF overlay root used by this simulation')
    parser.add_argument('--duration', type=float, default=25)
    parser.add_argument('--config', default='simulation/configs/x500.json')
    parser.add_argument('--smoke', action='store_true', help='read actual sensor/telemetry, never arm')
    parser.add_argument('--output', required=True)
    args = parser.parse_args(argv)
    if not math.isfinite(args.duration) or not 1<=args.duration<=60:
        parser.error('duration must be in [1,60] simulation seconds')
    if Path(args.output).suffix not in {'.json','.csv'}:
        parser.error('output must end in .json or .csv')
    try:
        return asyncio.run(run(args))
    except (OSError, ValueError, ImportError) as exc:
        parser.exit(2, f'simulation startup rejected: {exc}\n')


if __name__ == '__main__':
    raise SystemExit(main())
