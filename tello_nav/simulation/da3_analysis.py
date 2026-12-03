"""Read-only evaluation, replay, uncertainty and safety reports for locked DA3."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from tello_nav.controller import ControllerConfig,ReactiveController
from tello_nav.replay.conservative_depth import RecentMinimum
from .accuracy import error_statistics
from .accuracy_report import write_csv
from .da3_navigation import navigation
from .da3_study import ROOT,summarize,dump


def paired_bootstrap(base,chosen):
    """Two-level descriptive bootstrap; keep the two views of a pose together."""
    byid={r['id']:r for r in chosen};environments=sorted({r['scene'] for r in base});groups={}
    for scene in environments:
        poses={}
        for r in base:
            if r['scene']==scene:poses.setdefault((r['height_m'],r['wall_axial_distance_m']),[]).append((r,byid[r['id']]))
        groups[scene]=list(poses.values())
    rng=np.random.default_rng(20261203);values=[]
    for _ in range(2000):
        sampled=[]
        for scene in rng.choice(environments,size=len(environments),replace=True):
            possible=groups[scene]
            for index in rng.integers(0,len(possible),size=len(possible)):sampled.extend(possible[index])
        delta=np.mean([b['metrics']['all']['AbsRel']-a['metrics']['all']['AbsRel'] for a,b in sampled])
        n=sum(a['metrics']['near_controller_roi']['valid_pixels'] for a,b in sampled)
        near=(sum((b['metrics']['near_controller_roi'].get('overestimate_gt_050m_fraction',0)-a['metrics']['near_controller_roi'].get('overestimate_gt_050m_fraction',0))*a['metrics']['near_controller_roi']['valid_pixels'] for a,b in sampled)/n if n else np.nan)
        values.append([delta,near])
    values=np.array(values)
    return dict(seed=20261203,replicates=2000,environment_clusters=len(environments),
        paired_mean_frame_AbsRel_delta_CI95=np.percentile(values[:,0],[2.5,97.5]).tolist(),
        near_ROI_over_050m_delta_CI95=np.nanpercentile(values[:,1],[2.5,97.5]).tolist(),
        limitation='Only two test environments. Descriptive hierarchical intervals, not independent-pixel confidence or a safety guarantee.')


def temporal_diagnostic(report):
    data=report['configs']['fast336'];rows=data['rows'];directory=ROOT/'approach_predictions/fast336'
    cfg=ControllerConfig(**json.loads(Path('simulation/configs/x500.json').read_text())['controller'])
    result=dict(policy='research recent minimum of at most 2 frames / 0.5 SIM seconds; NOT enabled',scenarios={})
    for scene in sorted({r['scene'] for r in rows}):
        ordered=sorted([r for r in rows if r['scene']==scene],key=lambda r:r['rgb_timestamp_s'])
        filt=RecentMinimum(.5,2);clock=0.;controller=ReactiveController(cfg,clock=lambda:clock)
        records=[]
        for r in ordered:
            p=np.load(directory/(r['id']+'.npy'));depth,oldest=filt.update(p,r['rgb_timestamp_s'])
            # Age is conservatively tied to the oldest contributing capture;
            # never stamp a historical minimum as the current observation.
            oldrow=min(ordered,key=lambda x:abs(x['rgb_timestamp_s']-oldest))
            counterfactual_wall_age=r['original_received_wall_monotonic_s']-oldrow['original_received_wall_monotonic_s']+r['inference_s']
            clock=r['rgb_timestamp_s']+r['inference_s']*.25
            command=controller.compute(depth,oldest)
            assert np.all(depth[np.isfinite(p)]<=p[np.isfinite(p)]+1e-6)
            records.append(dict(id=r['id'],current_capture=r['rgb_timestamp_s'],oldest_capture=oldest,
                counterfactual_receipt_age_wall_s=counterfactual_wall_age,
                admission_150ms_violated=counterfactual_wall_age>.15,controller_state=command.state,
                note='relative historical native receipts + measured inference; counterfactual age, not a live measurement'))
        result['scenarios'][scene]=records
    return result


def run():
    out=ROOT/'analysis';out.mkdir(exist_ok=True)
    selection=json.loads((ROOT/'selection.json').read_text());chosen=selection['config']
    assert hashlib.sha256(Path('tello_nav/replay/da3_optimized.py').read_bytes()).hexdigest()==selection['optimized_implementation_sha256']
    test=json.loads((ROOT/'final_test/report.json').read_text())
    result=dict(selection=selection,qualification_report=False,no_flight=True,test={},
        baseline=json.loads((ROOT/'frozen_baseline.json').read_text()),
        raw_sky_audit=json.loads((ROOT/'raw_sky_audit.json').read_text()),
        confidence_intervals=paired_bootstrap(test['configs']['baseline']['rows'],test['configs'][chosen]['rows']))
    tables=[];scene_tables=[];conditional=[]
    for name,record in test['configs'].items():
        nav=navigation(record['rows'],test['corpus'],ROOT/'final_test'/name,record['summary']['latency_percentiles_s']['p95'])
        dump(out/('test_navigation_'+name+'.json'),nav)
        summary=summarize(record['rows']);result['test'][name]=dict(summary=summary,navigation=nav,
            torch_peak_allocated_mib=record['torch_peak_allocated_mib'])
        tables.append(dict(config=name,**summary,actual_false_safe=nav['false_safe_disagreement'],
            actual_GT_blocked_forward=nav['forward_when_GT_sector_blocked'],actual_false_stop=nav['false_stop_disagreement']))
        for scene in sorted({r['scene'] for r in record['rows']}):
            rs=[r for r in record['rows'] if r['scene']==scene]
            scene_tables.append(dict(config=name,scene=scene,**summarize(rs)))
        for axis in ('wall_axial_distance_m','height_m','yaw_rad'):
            for value in sorted({r[axis] for r in record['rows']}):
                rs=[r for r in record['rows'] if r[axis]==value]
                conditional.append(dict(config=name,axis=axis,value=value,**summarize(rs)))
        # Exact conditional error summaries on true GT-gradient bands.
        edge_p=[];edge_g=[];inside_p=[];inside_g=[];all_p=[];all_g=[];roi_p=[];roi_g=[]
        for row in record['rows']:
            g=np.load(Path(test['corpus'])/row['reference_path']);p=np.load(ROOT/'final_test'/name/(row['id']+'.npy'))
            all_p.append(p.ravel());all_g.append(g.ravel());roi_p.append(p[72:306].ravel());roi_g.append(g[72:306].ravel())
            edge=np.zeros(g.shape,'u1')
            for axis in (0,1):
                diff=np.abs(np.diff(g,axis=axis));lo=np.minimum(np.take(g,range(g.shape[axis]-1),axis=axis),np.take(g,range(1,g.shape[axis]),axis=axis))
                high=np.isfinite(diff)&(diff>np.maximum(.1,.1*lo))
                if axis==0:edge[:-1]|=high;edge[1:]|=high
                else:edge[:,:-1]|=high;edge[:,1:]|=high
            edge=cv2.dilate(edge,np.ones((3,3),'u1'))>0
            edge_p.append(p[edge]);edge_g.append(g[edge]);inside_p.append(p[~edge]);inside_g.append(g[~edge])
        def stats(a,b):return error_statistics(np.concatenate(a)[None],np.concatenate(b)[None])
        result['test'][name]['GT_gradient_bands']=dict(edge=stats(edge_p,edge_g),interior=stats(inside_p,inside_g),
            definition='GT neighbor jump >max(0.1m,10% nearer depth), dilated 1px; evaluation mask only, not semantic ground truth')
        result['test'][name]['full_pixel_statistics']=stats(all_p,all_g)
        rp,rg=np.concatenate(roi_p)[None],np.concatenate(roi_g)[None]
        result['test'][name]['near_ROI_statistics']=error_statistics(rp,rg,rg<=1.8)
        result['test'][name]['per_frame_accuracy_gate_passes']=sum(
            r['metrics']['all'].get('AbsRel',float('inf'))<=.25 and
            .75<=r['metrics']['all'].get('median_scale_ratio',0)<=1.25 and
            r['metrics']['all'].get('paired_coverage',0)>=.9 and
            all(s['known'] for s in r['metrics']['sector_statistics']['prediction'].values()) for r in record['rows'])
    write_csv(out/'test_summary.csv',tables);write_csv(out/'test_by_scene.csv',scene_tables)
    write_csv(out/'test_conditions.csv',conditional)
    hist=json.loads((ROOT/'baseline_reproduction/report.json').read_text());histrow=hist['configs']['baseline']
    write_csv(out/'historical_by_scene.csv',[
        dict(scene=scene,**summarize([r for r in histrow['rows'] if r['scene']==scene]))
        for scene in sorted({r['scene'] for r in histrow['rows']})])
    nav=navigation(histrow['rows'],hist['corpus'],ROOT/'baseline_reproduction/baseline',histrow['summary']['latency_percentiles_s']['p95'])
    dump(out/'historical_navigation.json',nav)
    records={r['id']:r for scene in nav['scenarios'].values() for r in scene['records']}
    failures=[]
    for r in histrow['rows']:
        if not r['metrics']['static_sector_diagnostic']['2.15m']['false_free_frame']:continue
        actual=records[r['id']]
        cause=('textureless scale ambiguity' if r['scene'] in ('wall_plain','corridor_empty') else
            'repetitive object/material scale prior' if r['scene']=='warehouse' else 'appearance/partial-context scale error')
        failures.append(dict(id=r['id'],scene=r['scene'],RGB=str(Path(hist['corpus'])/r['rgb_path']),
            reference=str(Path(hist['corpus'])/r['reference_path']),prediction=str(ROOT/'baseline_reproduction/baseline'/(r['id']+'.npy')),
            actual_controller_record=actual,likely_cause_hypothesis=cause,
            qualification='hypothesis; preprocessing/calibration were independently audited, not a proved internal neural mechanism'))
    result['historical_static_false_safe_cases']=failures
    dump(out/'historical_false_safe_cases.json',failures)
    # Static hysteresis diagnostics and actual stateful decisions differ.
    # Preserve every actual forward/GT-not-forward case, including cases not
    # selected by the generic 2.15m static rule.
    actual_failures=[]
    for r in histrow['rows']:
        actual=records[r['id']]
        if not actual['false_safe_disagreement']:continue
        actual_failures.append(dict(id=r['id'],scene=r['scene'],
            RGB=str(Path(hist['corpus'])/r['rgb_path']),
            reference=str(Path(hist['corpus'])/r['reference_path']),
            prediction=str(ROOT/'baseline_reproduction/baseline'/(r['id']+'.npy')),
            actual_controller_record=actual,
            likely_cause_hypothesis=('appearance/scale error' if actual['forward_when_GT_center_obstacle'] else 'different state history / hysteresis'),
            qualification='Measured decision mismatch; causal interpretation is a hypothesis, not a proved internal mechanism.'))
    result['historical_actual_false_safe_cases']=actual_failures
    result['historical_navigation_counts']={k:v for k,v in nav.items() if k!='scenarios'}
    dump(out/'historical_actual_false_safe_cases.json',actual_failures)
    sequence=json.loads((ROOT/'approach_predictions/report.json').read_text());result['approaches']={}
    for name,record in sequence['configs'].items():
        result['approaches'][name]=navigation(record['rows'],sequence['corpus'],ROOT/'approach_predictions'/name,record['summary']['latency_percentiles_s']['p95'])
    result['temporal_minimum']=temporal_diagnostic(sequence)
    result['live']=json.loads((ROOT/'live_comparison/report.json').read_text())
    parity=ROOT/'live_parity504/report.json'
    if parity.exists():result['live_parity_control']=json.loads(parity.read_text())
    dump(out/'summary.json',result)
    print('Final locked test, actual-controller replay, all historical false-safe cases and timing summarized.',flush=True)


if __name__=='__main__':run()
