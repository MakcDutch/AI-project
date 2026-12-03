"""Stationary real RGB perception/evaluation and live preview. NEVER arms."""
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import resource
import time

import cv2
import numpy as np

from tello_nav.controller.sectors import analyze, SectorConfig
from tello_nav.replay.video import Frame
from .depth_provider import (SOURCES, model_backend, model_identity, validate_prediction,
                             navigation_eligible, NeuralProvider)
from tello_nav.controller import ControllerConfig, ReactiveController
from .rgb_camera import GazeboRGBDCamera, aligned_reference, rig_contract, sdf_intrinsics


def metrics(prediction, reference):
    if prediction.shape != reference.shape:
        raise ValueError('cannot evaluate unaligned shapes')
    gt = np.isfinite(reference) & (reference > 0)
    valid = gt & np.isfinite(prediction) & (prediction > 0)
    count = int(valid.sum())
    if count == 0:
        raise ValueError('no valid overlapping reference/prediction pixels')
    p, g = prediction[valid].astype('f8'), reference[valid].astype('f8')
    return dict(RMSE_m=float(np.sqrt(np.mean((p-g)**2))), AbsRel=float(np.mean(abs(p-g)/g)),
                median_scale_ratio=float(np.median(p/g)), valid_pixels=count,
                reference_coverage=float(gt.mean()), valid_coverage=float(valid.mean()),
                paired_coverage=float(count / max(1, gt.sum())))


def color_depth(depth, maximum=10.):
    good = np.isfinite(depth) & (depth > 0)
    scaled = np.clip(np.nan_to_num(depth, nan=0., posinf=0.) / maximum * 255, 0, 255).astype('u1')
    color = cv2.applyColorMap(scaled, cv2.COLORMAP_TURBO)
    color[~good] = 0
    return color


def comparison(rgb, reference, outputs):
    # A common fixed meter range prevents independent color normalization hiding scale errors.
    h, w = rgb.shape[:2]
    tiles = []
    def tile(image, title):
        image = cv2.resize(image, (640, max(1, int(h*640/w))))
        cv2.rectangle(image, (0, 0), (640, 30), (0, 0, 0), -1)
        cv2.putText(image, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, .5, (255,255,255), 1)
        return image
    tiles.append(tile(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), 'Actual Gazebo RGB'))
    tiles.append(tile(color_depth(reference), 'GT registered to RGB: 0..10 m Z'))
    for source in ('da3', 'metric3d'):
        depth = outputs.get(source)
        if depth is None:
            blank = np.zeros_like(rgb)
            tiles.extend([tile(blank, source+': NOT RUN / unavailable'), tile(blank, 'Error: NOT EVALUATED')])
        else:
            error = np.abs(depth-reference)
            tiles.extend([tile(color_depth(depth), source+': 0..10 m Z (no GT rescale)'),
                          tile(color_depth(error, 2.), source+' absolute error: 0..2 m')])
    return np.vstack([np.hstack(tiles[i:i+2]) for i in range(0, len(tiles), 2)])


def wait_pair(camera, timeout, after=-1):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if camera.rgb_topic is None:
            try:
                camera.discover_rgb()
            except RuntimeError:
                pass
        pair = camera.pair()
        if pair and pair[0].index > after:
            return pair
        if camera.snapshot()['error']:
            raise RuntimeError(camera.snapshot()['error'])
        time.sleep(.02)
    raise TimeoutError(f'no paired RGB/depth/CameraInfo: RGB={camera.rgb_count}, GT={camera.count}, '
                       f'RGB info={camera.rgb_info is not None}, GT info={camera.depth_info is not None}; '
                       f'RGB stamps={[f.timestamp for f in camera.rgb_frames]}, '
                       f'GT stamps={[f.timestamp for f in camera.depth_frames]}')


def observe(args):
    if args.demo:
        from .demo import require_prepared, environment
        config = require_prepared()
        os.environ.update(environment(config))
        root = config['root']
        overlay = config.get('camera_overlay')
    else:
        root, overlay = args.px4_root, None
    rig = rig_contract(overlay or root)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    report = dict(schema='gazebo_rgb_perception_v2', rig=rig, sources={},
                  gt_used_for='evaluation only; NEVER prediction scaling', requested_samples=args.samples)
    report['platform_model'] = args.model
    camera = GazeboRGBDCamera(model=args.model, calibration=sdf_intrinsics(overlay or root))
    outputs = {}
    preview_backend = preview_source = None
    try:
        pair = wait_pair(camera, args.timeout)
        rgb, gt, rgb_k, depth_k = pair
        if args.model == 'x500_depth_0' and camera.snapshot()['pose'] and camera.snapshot()['pose']['z'] > .5:
            raise RuntimeError('stationary milestone requires the X500 on the ground')
        initial_pose = camera.snapshot()['pose']
        reference = aligned_reference(gt.depth, depth_k, rgb_k)
        calibration = output / 'camera.json'
        calibration.write_text(json.dumps(rgb_k.calibration_json(), indent=2))
        report.update(calibration_source=camera.rgb_snapshot()['calibration_source'],
                      calibration_id=rgb_k.fingerprint, rgb_camera=asdict(rgb_k),
                      depth_camera=asdict(depth_k), rgb_topic=camera.rgb_topic,
                      depth_topic=camera.topic, simulation_time_s=camera.snapshot()['sim_time'],
                      rgb_stamp_s=rgb.timestamp, gt_stamp_s=gt.timestamp,
                      pair_delta_s=abs(rgb.timestamp-gt.timestamp))
        cv2.imwrite(str(output / 'rgb.png'), cv2.cvtColor(rgb.rgb, cv2.COLOR_RGB2BGR))
        np.save(output / 'gt_registered.npy', reference)
        for source in args.sources:
            rows = []
            result = dict(status='blocked', measurements=rows, eligible_for_navigation=False)
            report['sources'][source] = result
            backend = None
            controller_now = 0.
            cfg = ControllerConfig(**json.loads((Path(__file__).resolve().parents[2]/'simulation/configs/x500.json').read_text())['controller'])
            dry_controller = ReactiveController(cfg, clock=lambda: controller_now)
            try:
                if source != 'gazebo_gt':
                    backend = model_backend(source, calibration, args.device, args.allow_model_download, args.precision,args.da3_config)
                    result['identity'] = model_identity(source, backend)
                    import torch
                    if torch.cuda.is_available():
                        torch.cuda.reset_peak_memory_stats()
                last_index = -1
                for index in range(args.samples + (args.warmup if backend is not None else 0)):
                    rgb, gt, rgb_k_now, depth_k_now = wait_pair(camera, args.timeout, last_index)
                    if rgb_k_now != rgb_k or depth_k_now != depth_k:
                        raise ValueError('calibration changed')
                    last_index = rgb.index
                    pose_now = camera.snapshot()['pose']
                    if args.model == 'x500_depth_0' and (initial_pose is None or pose_now is None or
                            any(abs(pose_now[k]-initial_pose[k])>.05 for k in ('x','y','z'))):
                        raise RuntimeError('X500 moved during stationary benchmark; navigation qualification invalid')
                    reference = aligned_reference(gt.depth, depth_k, rgb_k)
                    start = time.monotonic()
                    cpu_start = time.process_time()
                    depth = (reference.copy() if backend is None else
                             validate_prediction(backend.predict(Frame(rgb.index, rgb.timestamp, rgb.rgb,
                                 'gazebo_simulation_capture')), rgb.rgb.shape[:2]))
                    end = time.monotonic()
                    controller_now = camera.snapshot()['sim_time']
                    dry_command = dry_controller.compute(depth, rgb.timestamp)
                    row = dict(artifact_index=index,
                        depth_path=f'{source}_{index:03d}.npy', rgb_path=f'{source}_{index:03d}_rgb.png',
                        reference_path=f'{source}_{index:03d}_reference.npy',
                        comparison_path=f'{source}_{index:03d}_comparison.png', frame_index=rgb.index, rgb_timestamp_s=rgb.timestamp,
                        gt_timestamp_s=gt.timestamp, pair_delta_s=abs(rgb.timestamp-gt.timestamp),
                        started_monotonic_s=start, completed_monotonic_s=end,
                        inference_latency_s=end-start, receipt_to_completion_wall_s=end-rgb.received,
                        input_received_monotonic_s=rgb.received, observed_capture_age_sim_s=controller_now-rgb.timestamp,
                        non_executed_controller_command=asdict(dry_command),
                        controller_telemetry='not supplied; stationary depth-only dry-run; NO adapter calls',
                        cpu_process_s=time.process_time()-cpu_start,
                        process_peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                        metrics=metrics(depth, reference),
                        sector_coverage_ok=all(s.known for s in analyze(depth, SectorConfig()).values()))
                    if backend is not None:
                        import torch
                        row['torch_cuda_peak_allocated_mib'] = (torch.cuda.max_memory_allocated()/1024**2
                                                                 if torch.cuda.is_available() else None)
                        row['torch_cuda_peak_reserved_mib'] = (torch.cuda.max_memory_reserved()/1024**2
                                                                if torch.cuda.is_available() else None)
                    if backend is not None and index < args.warmup:
                        result.setdefault('warmup_measurements', []).append(row)
                    else:
                        rows.append(row)
                    np.save(output / f'{source}_{index:03d}.npy', depth)
                    cv2.imwrite(str(output / f'{source}_{index:03d}_rgb.png'), cv2.cvtColor(rgb.rgb, cv2.COLOR_RGB2BGR))
                    np.save(output / f'{source}_{index:03d}_reference.npy', reference)
                    if source != 'gazebo_gt':
                        outputs[source] = depth
                    cv2.imwrite(str(output / f'{source}_{index:03d}_comparison.png'), comparison(rgb.rgb, reference,
                        {source: depth} if source != 'gazebo_gt' else {}))
                duration = rows[-1]['completed_monotonic_s']-rows[0]['started_monotonic_s']
                result.update(status='measured', mean_latency_s=float(np.mean([r['inference_latency_s'] for r in rows])),
                    p95_latency_s=float(np.percentile([r['inference_latency_s'] for r in rows],95)),
                    effective_fps_wall=len(rows)/duration, eligible_for_navigation=(args.model == 'x500_depth_0' and navigation_eligible(rows)))
            except Exception as exc:
                result['error'] = f'{type(exc).__name__}: {exc}'
            finally:
                if args.preview and backend is not None:
                    preview_backend, preview_source = backend, source
                del backend
            # Each per-model image uses its own paired GT. Never combine different frames into false aligned metrics.
            report['sources'][source] = result
            (output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False))
        if args.preview:
            worker = (NeuralProvider(preview_source, preview_backend, rgb_k.fingerprint)
                      if preview_backend is not None else None)
            deadline = time.monotonic()+args.preview_seconds
            try:
                while time.monotonic() < deadline:
                    live = camera.rgb_snapshot()['frame']
                    clock_received = camera.snapshot()['clock_received']
                    if (clock_received is None or time.monotonic()-clock_received>2
                            or (live is not None and time.monotonic()-live.received>2)):
                        raise RuntimeError('simulation/camera stopped; closing owned preview')
                    if worker is None:
                        rgb, gt, rk, dk = wait_pair(camera, args.timeout)
                        view = np.hstack([cv2.resize(cv2.cvtColor(rgb.rgb,cv2.COLOR_RGB2BGR),(640,360)),
                            cv2.resize(color_depth(aligned_reference(gt.depth,dk,rk)),(640,360))])
                        label = 'LIVE RGB | registered GT; preview only, NO flight commands'
                    else:
                        worker.submit(live)
                        if worker.error:
                            raise RuntimeError(worker.error)
                        estimate = worker.latest()
                        pair = camera.pair(at=estimate.timestamp) if estimate is not None else None
                        fresh = estimate is not None and time.monotonic()-estimate.received <= .5
                        if pair is not None and fresh:
                            rgb, gt, rk, dk = pair
                            images = [cv2.cvtColor(rgb.rgb,cv2.COLOR_RGB2BGR),color_depth(estimate.depth),
                                      color_depth(aligned_reference(gt.depth,dk,rk))]
                            label = (f'{preview_source}: RGB/prediction/GT at t={estimate.timestamp:.3f}; '
                                     f'receipt age={time.monotonic()-estimate.received:.3f}s; NO flight commands')
                        else:
                            if live is None:
                                time.sleep(.02)
                                continue
                            blank = np.zeros_like(live.rgb)
                            images = [cv2.cvtColor(live.rgb,cv2.COLOR_RGB2BGR),blank,blank]
                            label = preview_source+': waiting / stale / unmatched prediction OMITTED; NO flight commands'
                        view = np.hstack([cv2.resize(image,(480,270)) for image in images])
                    view = cv2.copyMakeBorder(view,32,0,0,0,cv2.BORDER_CONSTANT,value=(0,0,0))
                    cv2.putText(view,label,(8,22),cv2.FONT_HERSHEY_SIMPLEX,.45,(255,255,255),1)
                    cv2.imshow('Gazebo perception preview (q/Esc closes)',view)
                    if cv2.waitKey(20) & 255 in (27,ord('q')):
                        break
            finally:
                if worker is not None:
                    worker.close()
                cv2.destroyAllWindows()
    finally:
        report['rgb_transport'] = camera.rgb_snapshot()['transport']
        report['transport_dropped_frames'] = camera.rgb_snapshot()['transport_dropped']
        report['camera_info_received'] = {k:camera.rgb_snapshot()[k] for k in ('rgb_info_received','depth_info_received')}
        if report.get('sources'):
            (output / 'report.json').write_text(json.dumps(report,indent=2,allow_nan=False))
        camera.close()
    print(json.dumps(report,indent=2))
    return 0 if all(s['status']=='measured' for s in report['sources'].values()) else 2


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--demo',action='store_true')
    group.add_argument('--px4-root',help='existing source for verified SDF extrinsics; transport environment must be set')
    parser.add_argument('--sources',nargs='+',choices=SOURCES,default=list(SOURCES))
    parser.add_argument('--model', default='x500_depth_0', help='Gazebo model name; non-X500 probes cannot qualify for flight')
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--precision', choices=['native','fp16'], default='native')
    parser.add_argument('--warmup',type=int,default=1)
    parser.add_argument('--allow-model-download',action='store_true')
    parser.add_argument('--samples',type=int,default=5)
    parser.add_argument('--timeout',type=float,default=30)
    parser.add_argument('--output',default='outputs/simulation/perception')
    parser.add_argument('--preview',action='store_true')
    parser.add_argument('--preview-seconds',type=float,default=300)
    from tello_nav.replay.da3_optimized import DA3_CONFIGS
    parser.add_argument('--da3-config',choices=DA3_CONFIGS,help='opt-in stationary DA3 optimization; flight runner remains unchanged')
    args=parser.parse_args(argv)
    if args.da3_config and (args.sources!=['da3'] or args.precision!='native'):
        parser.error('--da3-config requires only --sources da3 and native outer precision')
    if args.preview and len(args.sources)!=1:
        parser.error('live preview requires exactly one --sources choice; avoid loading both networks concurrently')
    if not 0<=args.warmup<=20 or not 1<=args.samples<=1000 or not 0<args.timeout<=120 or not 0<args.preview_seconds<=3600:
        parser.error('invalid sample count or timeout')
    try:
        return observe(args)
    except (ValueError,RuntimeError,TimeoutError,OSError,ImportError) as exc:
        parser.exit(2,f'Perception unavailable: {exc}\n')


if __name__=='__main__':
    raise SystemExit(main())
