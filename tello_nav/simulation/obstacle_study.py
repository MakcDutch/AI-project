"""Frozen, non-flying DA3 obstacle experiments; mock replay only.

Commands: freeze, diagnose, capture, infer, replay, select, figures.
All previously examined corpora are development data. Fresh test is sealed
until validation selection is locked. No PX4 or drone adapter is constructed.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

import cv2
import numpy as np

from tello_nav.controller import ControllerConfig
from tello_nav.controller.sectors import analyze,SectorConfig,sector_rectangles
from tello_nav.replay.obstacle_guard import VARIANTS,GuardedProvider,detect
from tello_nav.replay.runner import ReplayRunner,ReplayConfig
from tello_nav.replay.video import Frame
from .da3_study import dump,summarize
from .da3_navigation import SavedProvider

ROOT=Path('outputs/simulation/obstacle_safety')
OLD=Path('outputs/simulation/da3_improvement')
WORLDS=Path('simulation/worlds/obstacle_safety')
SPLITS={'validation':['panel_gallery','pipe_service'], 'test':['slat_barrier','stone_pier']}


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def freeze():
    from .realistic_worlds import base,solid
    ROOT.mkdir(parents=True,exist_ok=False);WORLDS.mkdir(parents=True,exist_ok=False)
    design=dict(schema='obstacle_safety_protocol_v1',historical_role='all previously examined data is development',
        splits=SPLITS,split_unit='whole geometry/material/obstacle family',no_training=True,
        distances=[4.,3.,2.4,1.8,1.3,.8],heights=[1.1,1.6],yaws=[-.10,.10],
        variants=list(VARIANTS),threshold_m=1.8,hysteresis_m=.35,
        fixed_support=dict(component_pixels=16,robust_pixels=4,windows_grid=3,window_percentile=5,adaptive_ratio=.75),
        selection='fast504 only; strict confirmed-miss reduction on development AND validation; new false stops <=2% of GT-FORWARD frames on BOTH; no increase unknown-GT forward; prefer fewer misses then fewer false stops then P95 overhead. Otherwise baseline. Ablations predeclared; never reselect on test.',
        test_policy='capture/infer/replay only after selection lock; one replay evaluation; test used only for final assessment',
        flight_qualified=False,scene_hashes={},source_hashes={})
    for name in sum(SPLITS.values(),[]):
        tree,w=base();solid(w,'floor',(0,0,-.12),(32,24,.24),(.31,.34,.37))
        colors={'panel_gallery':(.48,.23,.19),'pipe_service':(.16,.38,.48),'slat_barrier':(.62,.54,.25),'stone_pier':(.5,.52,.59)}
        color=colors[name]
        solid(w,'background',(11,0,2.5),(.3,12,5),(.72,.73,.74))
        for i in range(6):
            solid(w,f'background_detail_{i}',(10.82,-4.5+1.8*i,2.5),(.04,.6,1.6),(.12,.17,.21))
        for side in (-4.,4.):
            solid(w,'boundary'+str(side),(1,side,2),(20,.2,4),(.62,.63,.64))
            for x in (-3,0,3,7):solid(w,f'side_panel_{side}_{x}',(x,side*.98,1.3),(.75,.04,1.5),color)
        if name=='panel_gallery':
            solid(w,'target',(6.1,0,1.4),(.2,1.8,2.8),color)
            for y in (-.65,0,.65):solid(w,'frame'+str(y),(5.98,y,1.5),(.025,.06,2.1),(.8,.76,.7))
        elif name=='pipe_service':
            for y in (-.22,0,.22):solid(w,'pipe'+str(y),(6.04,y,1.6),(.04,3.2),color,shape='cylinder')
            solid(w,'brace',(6.04,0,1.25),(.12,.65,.08),(.3,.31,.32))
        elif name=='slat_barrier':
            for y in (-.8,-.4,0,.4,.8):solid(w,'slat'+str(y),(6.06,y,1.5),(.12,.07,3),color)
            for z in (.6,2.4):solid(w,'crossbar'+str(z),(6.06,0,z),(.12,1.75,.08),color)
        else:
            solid(w,'target',(6.25,0,1.8),(.5,.7,3.6),color)
            for z in (.6,1.2,1.8,2.4,3.):solid(w,'course'+str(z),(5.99,0,z),(.02,.72,.025),(.32,.34,.37))
        path=WORLDS/(name+'.sdf');ET.indent(tree,space='  ');tree.write(path,encoding='utf-8',xml_declaration=True)
        design['scene_hashes'][name]=sha(path)
    for f in ['tello_nav/replay/obstacle_guard.py','tello_nav/simulation/obstacle_study.py','tello_nav/replay/da3_optimized.py']:
        design['source_hashes'][f]=sha(f)
    dump(ROOT/'protocol.json',design)


def verify():
    design=json.loads((ROOT/'protocol.json').read_text())
    for f,h in design['source_hashes'].items():
        if sha(f)!=h:raise PermissionError('frozen experiment source changed: '+f)
    for n,h in design['scene_hashes'].items():
        if sha(WORLDS/(n+'.sdf'))!=h:raise PermissionError('frozen scene changed')
    return design


def seal_test():
    verify()
    if not (ROOT/'selection.json').exists():raise PermissionError('test sealed until validation selection lock')
    selected=json.loads((ROOT/'selection.json').read_text())
    if selected['protocol_sha256']!=sha(ROOT/'protocol.json') or selected['validation_sha256']!=sha(ROOT/'validation_replay.json'):
        raise PermissionError('test sealed: selection no longer matches frozen protocol/validation')


def capture(args):
    from .realism_capture import session,settle
    from .rgb_camera import aligned_reference
    design=verify()
    if args.split=='test':seal_test()
    out=ROOT/args.split
    if args.scene is None:
        out.mkdir(exist_ok=False);merged=dict(schema='obstacle_safety_corpus_v1',frames=[],split=args.split)
        for name in SPLITS[args.split]:
            subprocess.run([sys.executable,'-B','-m',__spec__.name,'capture','--split',args.split,'--scene',name,'--px4-root',args.px4_root],check=True)
            d=json.loads((out/name/'manifest.json').read_text())
            for f in d['frames']:
                for k in ('rgb_path','reference_path','native_reference_path'):f[k]=name+'/'+f[k]
                merged['frames'].append(f)
            dump(out/'manifest.json',merged);(out/'camera.json').write_bytes((out/name/'camera.json').read_bytes())
        return
    if args.scene not in SPLITS[args.split]:raise ValueError('wrong scene split')
    dest=out/args.scene;dest.mkdir();manifest=dict(frames=[],split=args.split)
    with session(args.px4_root,dest/'server',ET.parse(WORLDS/(args.scene+'.sdf')),fps=30) as (camera,overlay,server):
        for height in design['heights']:
            for distance in design['distances']:
                for view,yaw in enumerate(design['yaws']):
                    rgb,gt,rk,dk=settle(camera,(6-distance,0,height),yaw)
                    name=f'{args.scene}_h{height:g}_d{distance:g}_v{view}'
                    cv2.imwrite(str(dest/(name+'.png')),cv2.cvtColor(rgb.rgb,cv2.COLOR_RGB2BGR))
                    np.save(dest/(name+'_gt.npy'),aligned_reference(gt.depth,dk,rk));np.save(dest/(name+'_native.npy'),gt.depth)
                    manifest['frames'].append(dict(id=name,scene=args.scene,scene_family=args.scene,
                        height_m=height,wall_axial_distance_m=distance,yaw_rad=yaw,view=view,lighting='normal',
                        rgb_path=name+'.png',reference_path=name+'_gt.npy',native_reference_path=name+'_native.npy',
                        rgb_timestamp_s=rgb.timestamp,gt_timestamp_s=gt.timestamp,pair_delta_s=abs(rgb.timestamp-gt.timestamp),
                        original_received_wall_monotonic_s=rgb.received))
                    dump(dest/'manifest.json',manifest);dump(dest/'camera.json',rk.calibration_json())
                    print('CAPTURED',name,flush=True)


def infer(args):
    import torch
    from .depth_provider import model_backend,model_identity
    from tello_nav.replay.da3_optimized import DA3_CONFIGS,optimized_provider
    verify()
    if args.split=='test':seal_test()
    corpus=Path('outputs/simulation/realism_study/corpus_v2') if args.split=='development' else ROOT/args.split
    out=ROOT/(args.split+'_predictions');out.mkdir(exist_ok=False)
    frames=json.loads((corpus/'manifest.json').read_text())['frames']
    original=model_backend('da3',corpus/'camera.json','cuda',True)
    report=dict(corpus=str(corpus),configs={},qualification_report=False)
    for config in ('fast504','fast336'):
        model=optimized_provider(original,DA3_CONFIGS[config]);rows=[]
        dest=out/config;dest.mkdir();report['configs'][config]=dict(rows=rows,identity=model_identity('da3',model))
        for i,f in enumerate(frames):
            rgb=cv2.cvtColor(cv2.imread(str(corpus/f['rgb_path'])),cv2.COLOR_BGR2RGB)
            if i==0:
                for _ in range(2):model.predict(Frame(0,0.,rgb,'warmup'))
                torch.cuda.reset_peak_memory_stats()
            start=time.monotonic();depth=model.predict(Frame(i,f['rgb_timestamp_s'],rgb,'Gazebo_SIM_capture'));elapsed=time.monotonic()-start
            np.save(dest/(f['id']+'.npy'),depth)
            from .accuracy import evaluate
            rows.append(dict(f,inference_s=elapsed,metrics=evaluate(depth,np.load(corpus/f['reference_path']))))
            dump(out/'report.json',report);print('INFERRED',config,f['id'],flush=True)
        report['configs'][config].update(summary=summarize(rows),torch_peak_allocated_mib=torch.cuda.max_memory_allocated()/1024**2)
        dump(out/'report.json',report)


def tracks(rows):
    # Original chronological order within each scene/height scan, views stay
    # together. These are quasi-static camera scans, not flight trajectories.
    keys=sorted({r['scene'] for r in rows})
    return [(key,sorted([r for r in rows if r['scene']==key],key=lambda r:r['rgb_timestamp_s'])) for key in keys]


def compare(rows,corpus,predictions,variant,stale=False):
    cfg=ControllerConfig(**json.loads(Path('simulation/configs/x500.json').read_text())['controller'])
    counters=dict(frames=len(rows),confirmed_misses=0,GT_obstacle_frames=0,GT_forward_frames=0,
        false_safe=0,false_stops=0,unknown_forward=0,new_false_stops=0,recovered_misses=0,
        transitions=0,obstacle_events=0,missed_events=0,baseline_missed_events=0,records=[],events=[])
    overhead=[]
    for scene,rs in tracks(rows):
        frames=[Frame(i,r['rgb_timestamp_s'],np.zeros((360,640,3),dtype='u1'),'original_SIM_capture') for i,r in enumerate(rs)]
        reference=SavedProvider([Path(corpus)/r['reference_path'] for r in rs],'GT_diagnostic_only')
        source=SavedProvider([Path(predictions)/(r['id']+'.npy') for r in rs],'actual_saved_DA3')
        gt=ReplayRunner(reference,cfg,mock_drone=True).run(frames,'GT')
        base=ReplayRunner(source,cfg,mock_drone=True).run(frames,'baseline')
        provider=GuardedProvider(source,variant,cfg.min_distance_m,cfg.hysteresis_m)
        rc=ReplayConfig(mode='virtual',inference_delay_s=1.) if stale else None
        output=ReplayRunner(provider,cfg,rc,mock_drone=True).run(frames,'research_'+variant)
        active=None;states=[]
        for r,g,b,p in zip(rs,gt,base,output):
            c=g['sectors']['center'];known=all(s['known'] for s in g['sectors'].values())
            obstacle=known and c['minimum_m']<=cfg.min_distance_m
            pf=p['command']['forward_backward']>0;bf=b['command']['forward_backward']>0;gf=g['command']['forward_backward']>0
            miss=pf and obstacle;baseline_miss=bf and obstacle
            counters['confirmed_misses']+=int(miss);counters['GT_obstacle_frames']+=int(obstacle)
            counters['GT_forward_frames']+=int(gf);counters['false_safe']+=int(pf and not gf)
            counters['false_stops']+=int(gf and not pf);counters['new_false_stops']+=int(gf and bf and not pf)
            counters['unknown_forward']+=int(pf and not known);counters['recovered_misses']+=int(baseline_miss and not pf)
            if obstacle:
                if active is None:
                    active=dict(scene=scene,height_m=r['height_m'],detected=False,base_detected=False,first_distance=None,
                        start_timestamp=r['rgb_timestamp_s'],first_detection_latency_SIM_s=None)
                    counters['obstacle_events']+=1
                if not pf and active['first_distance'] is None:
                    active['first_distance']=r['wall_axial_distance_m'];active['first_detection_latency_SIM_s']=r['rgb_timestamp_s']-active['start_timestamp']
                active['detected']|=not pf;active['base_detected']|=not bf
            if active is not None and (not obstacle or r is rs[-1]):
                counters['missed_events']+=int(not active['detected']);counters['baseline_missed_events']+=int(not active['base_detected'])
                counters['events'].append(active);active=None
            # Loaded-map-only guard latency, no IO or GT in timed section.
            depth=np.load(Path(predictions)/(r['id']+'.npy'));start=time.perf_counter();d=detect(depth,variant);overhead.append(time.perf_counter()-start)
            counters['records'].append(dict(id=r['id'],scene=scene,height_m=r['height_m'],original_timestamp=r['rgb_timestamp_s'],
                nominal_distance_m=r['wall_axial_distance_m'],GT_known=known,GT_obstacle=obstacle,
                GT_state=g['controller_state'],baseline_state=b['controller_state'],state=p['controller_state'],
                command=p['command'],mock=p['mock_execution'],GT_sectors=g['sectors'],raw_sectors=b['sectors'],
                confirmed_miss=miss,baseline_miss=baseline_miss,new_false_stop=gf and bf and not pf,
                guard_reasons=list(d.reasons),frame_age_SIM_s=p['frame_age_s']))
            states.append(p['controller_state'])
        counters['transitions']+=sum(x!=y for x,y in zip(states,states[1:]))
    counters['guard_overhead_s']={f'p{q}':float(np.percentile(overhead,q)) for q in (50,95,99)}
    counters['miss_rate_on_GT_obstacle_frames']=counters['confirmed_misses']/max(1,counters['GT_obstacle_frames'])
    counters['false_stop_rate_on_GT_forward']=counters['false_stops']/max(1,counters['GT_forward_frames'])
    counters['event_recall']=1-counters['missed_events']/max(1,counters['obstacle_events']) if counters['obstacle_events'] else None
    if stale:assert all(r['command']['forward_backward']==0 for r in counters['records'])
    return counters


def replay(args):
    verify()
    if args.split=='test':
        seal_test()
        with (ROOT/'test_replay_started.json').open('x') as f:json.dump(dict(selection_sha256=sha(ROOT/'selection.json')),f)
    report=json.loads((ROOT/(args.split+'_predictions')/'report.json').read_text());corpus=report['corpus'];configs=report['configs'];parent=ROOT/(args.split+'_predictions');mapping={k:k for k in configs}
    result=dict(split=args.split,model_maps_unchanged=True,qualification_report=False,configs={})
    for model,c in configs.items():
        result['configs'][model]={}
        for variant in VARIANTS:
            print('REPLAY',args.split,model,variant,flush=True)
            result['configs'][model][variant]=compare(c['rows'],corpus,parent/mapping[model],variant)
        result['configs'][model]['stale_fault']=compare(c['rows'],corpus,parent/mapping[model],'combined',stale=True)
    dump(ROOT/(args.split+'_replay.json'),result)


def select():
    verify()
    if (ROOT/'selection.json').exists():raise FileExistsError('selection already locked')
    splits={s:json.loads((ROOT/(s+'_replay.json')).read_text())['configs']['fast504'] for s in ('development','validation')}
    eligible=[];audit={}
    for v in VARIANTS[1:]:
        reasons=[]
        for split,data in splits.items():
            b,c=data['baseline'],data[v]
            if c['confirmed_misses']>=b['confirmed_misses']:reasons.append(split+':no strict miss reduction')
            if c['new_false_stops']> .02*b['GT_forward_frames']:reasons.append(split+':new false stops >2%')
            if c['unknown_forward']>b['unknown_forward']:reasons.append(split+':unknown forward regression')
        audit[v]=reasons
        if not reasons:eligible.append(v)
    chosen=min(eligible,key=lambda v:(splits['validation'][v]['confirmed_misses'],splits['validation'][v]['false_stops'],splits['validation'][v]['guard_overhead_s']['p95'])) if eligible else 'baseline'
    dump(ROOT/'selection.json',dict(variant=chosen,model='fast504',eligible=eligible,audit=audit,
        protocol_sha256=sha(ROOT/'protocol.json'),validation_sha256=sha(ROOT/'validation_replay.json'),test_opened=False,flight_qualified=False))


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    for n in ('freeze','diagnose','select','figures'):sub.add_parser(n)
    for n in ('capture','infer','replay'):
        c=sub.add_parser(n);c.add_argument('--split',choices=['validation','test']+(['development'] if n in ('infer','replay') else []),required=True)
        if n=='capture':c.add_argument('--scene');c.add_argument('--px4-root',required=True)
    args=p.parse_args()
    if args.command in ('diagnose','figures'):
        from .obstacle_report import diagnose,figures
        return (diagnose if args.command=='diagnose' else figures)()
    if args.command=='freeze':return freeze()
    if args.command=='select':return select()
    return {'capture':capture,'infer':infer,'replay':replay}[args.command](args)


if __name__=='__main__':main()
