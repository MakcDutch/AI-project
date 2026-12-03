"""Frozen split capture and real DA3 configuration experiments. Never arms/flys."""
import argparse
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

import cv2
import numpy as np

from tello_nav.replay.da3_optimized import DA3_CONFIGS,optimized_provider
from tello_nav.replay.video import Frame
from .accuracy import evaluate
from .depth_provider import model_backend,model_identity
from .realism_capture import session,settle
from .rgb_camera import aligned_reference

ROOT=Path('outputs/simulation/da3_improvement')
CONFIGS=DA3_CONFIGS


def dump(path,data):
    Path(path).write_text(json.dumps(data,indent=2,allow_nan=False))


def capture(args):
    design=json.loads(Path('simulation/worlds/da3_protocol/frozen_scenes.json').read_text())
    if args.split=='test' and not (ROOT/'selection.json').exists():
        raise PermissionError('test remains sealed until selection.json is locked')
    if args.split=='test':
        selected=json.loads((ROOT/'selection.json').read_text())
        current=hashlib.sha256(Path('tello_nav/replay/da3_optimized.py').read_bytes()).hexdigest()
        if current!=selected['optimized_implementation_sha256']:raise PermissionError('selected inference implementation changed before test')
    output=ROOT/args.split;output.mkdir(parents=True,exist_ok=args.scene is not None)
    if args.scene is None:
        merged=None
        for scene in design[args.split]:
            subprocess.run([sys.executable,'-B','-m',__spec__.name,'capture','--split',args.split,
                '--scene',scene,'--px4-root',args.px4_root],check=True)
            d=json.loads((output/scene/'manifest.json').read_text())
            if merged is None:merged=dict(d,frames=[])
            for f in d['frames']:
                for k in ('rgb_path','reference_path','native_reference_path'):f[k]=scene+'/'+f[k]
                merged['frames'].append(f)
            dump(output/'manifest.json',merged)
            (output/'camera.json').write_text((output/scene/'camera.json').read_text())
        return
    if args.scene not in design[args.split]:raise ValueError('scene belongs to a different split')
    source=Path('simulation/worlds/da3_protocol')/(args.scene+'.sdf')
    if hashlib.sha256(source.read_bytes()).hexdigest()!=design['scene_sha256'][args.scene]:raise ValueError('frozen scene changed')
    poses=design[args.split+'_poses'];out=output/args.scene
    manifest=dict(schema='da3_strict_split_corpus_v1',qualification_report=False,split=args.split,frames=[],design=design)
    with session(args.px4_root,out,ET.parse(source)) as (camera,overlay,server):
        for h in poses['heights']:
            for distance in poses['distances']:
                for view,yaw in enumerate(poses['yaws']):
                    rgb,gt,rk,dk=settle(camera,(6-distance,0,h),yaw)
                    name=f'{args.scene}_h{h:g}_d{distance:g}_v{view}'
                    cv2.imwrite(str(out/(name+'.png')),cv2.cvtColor(rgb.rgb,cv2.COLOR_RGB2BGR))
                    np.save(out/(name+'_gt.npy'),aligned_reference(gt.depth,dk,rk));np.save(out/(name+'_native.npy'),gt.depth)
                    manifest['frames'].append(dict(id=name,scene=args.scene,height_m=h,wall_axial_distance_m=distance,
                        yaw_rad=yaw,view=view,split=args.split,lighting='normal',rgb_path=name+'.png',reference_path=name+'_gt.npy',
                        native_reference_path=name+'_native.npy',rgb_timestamp_s=rgb.timestamp,gt_timestamp_s=gt.timestamp,
                        pair_delta_s=abs(rgb.timestamp-gt.timestamp)))
                    (out/'camera.json').write_text(json.dumps(rk.calibration_json(),indent=2));dump(out/'manifest.json',manifest)
                    print('Captured',name,flush=True)


def selected_frames(corpus,subset):
    d=json.loads((corpus/'manifest.json').read_text());frames=d['frames']
    if subset=='development':
        frames=[f for f in frames if f['height_m'] in (.6,1.5) and f['wall_axial_distance_m'] in (.5,1.8,3,8)]
    return frames


def summarize(rows):
    n=sum(r['metrics']['all']['valid_pixels'] for r in rows)
    near=sum(r['metrics']['near_controller_roi']['valid_pixels'] for r in rows)
    weights=lambda key:sum(r['metrics']['all'].get(key,0)*r['metrics']['all']['valid_pixels'] for r in rows)/max(n,1)
    return dict(frames=len(rows),AbsRel=weights('AbsRel') if n else None,RMSE_m=float(math.sqrt(sum(r['metrics']['all'].get('RMSE_m',0)**2*r['metrics']['all']['valid_pixels'] for r in rows)/max(n,1))) if n else None,
        paired_coverage=n/sum(r['metrics']['all']['reference_pixels'] for r in rows),
        near_paired_coverage=near/max(1,sum(r['metrics']['near_controller_roi']['reference_pixels'] for r in rows)),
        signed_bias_m=weights('signed_bias_m'),near_ROI_over_050m=(sum(r['metrics']['near_controller_roi'].get('overestimate_gt_050m_fraction',0)*r['metrics']['near_controller_roi']['valid_pixels'] for r in rows)/near if near else None),
        static_false_safe_215=sum(r['metrics']['static_sector_diagnostic']['2.15m']['false_free_frame'] for r in rows),
        static_false_stop_215=sum(r['metrics']['static_sector_diagnostic']['2.15m']['false_stop_frame'] for r in rows),
        unknown_inhibited_GT_clear=sum(bool(r['metrics']['static_sector_diagnostic']['2.15m']['unknown_prediction_sectors']) and
            all(s['known'] and s['minimum_m']>2.15 and s['distance_m']>2.15 for s in r['metrics']['sector_statistics']['reference'].values()) for r in rows),
        latency_percentiles_s={f'p{p}':float(np.percentile([r['inference_s'] for r in rows],p)) for p in (50,95,99)},
        mean_latency_s=float(np.mean([r['inference_s'] for r in rows])))


def evaluate_configs(args):
    import torch
    corpus=Path(args.corpus);output=Path(args.output);output.mkdir(parents=True,exist_ok=False)
    if args.subset=='test':
        selection=json.loads((ROOT/'selection.json').read_text())
        if args.configs!=['baseline',selection['config'],'metric3d']:raise PermissionError('test configs must be exactly baseline/locked selection/Metric3D')
        if hashlib.sha256(Path('tello_nav/replay/da3_optimized.py').read_bytes()).hexdigest()!=selection['optimized_implementation_sha256']:
            raise PermissionError('selected implementation changed; test remains sealed')
        with (ROOT/'test_evaluation_started.json').open('x') as marker:
            json.dump(dict(selection_sha256=hashlib.sha256((ROOT/'selection.json').read_bytes()).hexdigest(),
                configs=args.configs,policy='single final evaluation; no reselection'),marker,indent=2)
    frames=selected_frames(corpus,args.subset)
    original=model_backend('da3',corpus/'camera.json','cuda',True)
    result=dict(schema='da3_configuration_study_v1',subset=args.subset,corpus=str(corpus),qualification_report=False,
        identity=model_identity('da3',original),parameter_count=sum(p.numel() for p in original.model.model.parameters()),configs={})
    cached_rgb={f['id']:cv2.cvtColor(cv2.imread(str(corpus/f['rgb_path'])),cv2.COLOR_BGR2RGB) for f in frames}
    # Cache only RGB (not GT) for prediction. Evaluation loads references after
    # each prediction; neither the backend nor model receives reference values.
    for name in args.configs:
        print('CONFIG',name,flush=True)
        directory=output/name;directory.mkdir()
        cfg=None if name in ('baseline','metric3d') else CONFIGS[name]
        backend=(original if name=='baseline' else model_backend('metric3d',corpus/'camera.json','cuda',True)
                 if name=='metric3d' else optimized_provider(original,cfg))
        rows=[];record=dict(config=None if cfg is None else asdict(cfg),rows=rows,status='running')
        result['configs'][name]=record
        try:
            for i in range(2):backend.predict(Frame(i,0.,cached_rgb[frames[0]['id']],'warmup'))
            torch.cuda.reset_peak_memory_stats()
            order=np.random.default_rng(20261203).permutation(len(frames))
            for idx in order:
                f=frames[int(idx)];rgb=cached_rgb[f['id']]
                # Offline experimental control only: match the official random
                # sky-quantile sampler across repeated configurations/frames.
                torch.manual_seed(20261203+int(idx))
                start=time.monotonic()
                prediction=backend.predict(Frame(int(idx),f['rgb_timestamp_s'],rgb,'original_gazebo_capture'))
                elapsed=time.monotonic()-start
                np.save(directory/(f['id']+'.npy'),prediction)
                timing=getattr(backend.model,'last_timing',{})
                row=dict(f,inference_s=elapsed,metrics=evaluate(prediction,np.load(corpus/f['reference_path'])),stages=timing.copy())
                if name=='baseline' and args.historical:
                    previous=np.load(Path(args.historical)/(f['id']+'.npy'))
                    row['historical_max_abs_difference_m']=float(np.nanmax(abs(prediction-previous)))
                rows.append(row)
                if len(rows)%8==0:dump(output/'report.json',result)
                score=row['metrics']['all'].get('AbsRel');print(name,f['id'],None if score is None else round(score,4),flush=True)
            record.update(status='measured',summary=summarize(rows),
                torch_peak_allocated_mib=torch.cuda.max_memory_allocated()/1024**2,
                torch_peak_reserved_mib=torch.cuda.max_memory_reserved()/1024**2,
                process_peak_RSS_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
            if name=='metric3d':record['identity']=model_identity('metric3d',backend)
        except Exception as exc:
            record.update(status='failed',error=f'{type(exc).__name__}: {exc}')
        dump(output/'report.json',result)
        del backend;torch.cuda.empty_cache()
    if args.subset=='test':dump(ROOT/'test_evaluation_completed.json',dict(output=str(output),
        statuses={k:v['status'] for k,v in result['configs'].items()},selection_sha256=hashlib.sha256((ROOT/'selection.json').read_bytes()).hexdigest()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    c=sub.add_parser('capture');c.add_argument('--split',choices=['validation','test'],required=True);c.add_argument('--scene');c.add_argument('--px4-root',required=True)
    e=sub.add_parser('evaluate');e.add_argument('--corpus',required=True);e.add_argument('--output',required=True)
    e.add_argument('--subset',choices=['historical','development','validation','test','sequence'],required=True)
    e.add_argument('--configs',nargs='+',required=True);e.add_argument('--historical')
    a=p.parse_args()
    if a.command=='capture':capture(a)
    else:evaluate_configs(a)
