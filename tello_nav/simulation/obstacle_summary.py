"""Derived tables / clustered intervals from frozen obstacle-study outputs."""
import csv
import json
from pathlib import Path

import numpy as np

from .obstacle_study import ROOT,OLD
from .da3_study import dump


def episodes(records):
    result=[];active=[]
    for r in records+[dict(GT_obstacle=False)]:
        if active and (not r['GT_obstacle'] or r.get('scene')!=active[-1]['scene'] or r.get('height_m')!=active[-1]['height_m']):
            detections=[a for a in active if a['command']['forward_backward']==0]
            result.append(dict(scene=active[0]['scene'],height_m=active[0]['height_m'],frames=len(active),
                any_unsafe_forward=any(a['confirmed_miss'] for a in active),
                never_detected=not detections,
                first_detection_latency_SIM_s=detections[0]['original_timestamp']-active[0]['original_timestamp'] if detections else None,
                nominal_distance_first_detection_m=detections[0]['nominal_distance_m'] if detections else None,
                note='contiguous GT-near scan episode, not an independent physical encounter'))
            active=[]
        if r['GT_obstacle']:active.append(r)
    return result


def interval(base,chosen):
    scenes=sorted({r['scene'] for r in base});rng=np.random.default_rng(20261204);values=[]
    bs={r['id']:r for r in base};cs={r['id']:r for r in chosen}
    for _ in range(2000):
        ids=[r['id'] for s in rng.choice(scenes,len(scenes),replace=True) for r in base if r['scene']==s]
        denom=sum(bs[k]['GT_obstacle'] for k in ids)
        values.append(sum(int(cs[k]['confirmed_miss'])-int(bs[k]['confirmed_miss']) for k in ids)/max(1,denom))
    return dict(environment_clusters=len(scenes),replicates=2000,
        paired_confirmed_miss_rate_delta_CI95=np.percentile(values,[2.5,97.5]).tolist(),
        limitation='Only two held-out fixture families and shared renderer/background. Descriptive, not a safety confidence bound.')


def run():
    out=ROOT/'analysis';out.mkdir(exist_ok=True);result=dict(qualification_report=False,flight=False,splits={},live={})
    table=[];event_table=[]
    for split in ('development','validation','test'):
        path=ROOT/(split+'_replay.json')
        if not path.exists():continue
        data=json.loads(path.read_text());result['splits'][split]={}
        for model,variants in data['configs'].items():
            result['splits'][split][model]={}
            if model=='fast504':
                rs=variants['baseline']['records']
                result.setdefault('GT_upper_bound_diagnostic',{})[split]=dict(frames=len(rs),
                    GT_forward_frames=sum(r['GT_state']=='FORWARD' for r in rs),
                    GT_known_frames=sum(r['GT_known'] for r in rs),
                    GT_obstacle_frames=sum(r['GT_obstacle'] for r in rs),
                    unsafe_GT_forward=sum(r['GT_state']=='FORWARD' and r['GT_obstacle'] for r in rs),
                    note='Separate actual GT ReplayRunner run; not neural model performance.')
            for name,d in variants.items():
                events=episodes(d['records']);s={k:v for k,v in d.items() if k not in ('records','events')}
                s['scan_episodes']=len(events);s['episodes_with_unsafe_forward']=sum(e['any_unsafe_forward'] for e in events)
                s['episodes_never_detected']=sum(e['never_detected'] for e in events)
                s['new_confirmed_misses']=sum(r['confirmed_miss'] and not r['baseline_miss'] for r in d['records'])
                result['splits'][split][model][name]=s
                table.append(dict(split=split,model=model,variant=name,**{k:v for k,v in s.items() if not isinstance(v,dict)}))
                event_table.extend(dict(split=split,model=model,variant=name,**e) for e in events)
    selected=json.loads((ROOT/'selection.json').read_text());result['selection']=selected
    if 'test' in result['splits']:
        raw=json.loads((ROOT/'test_replay.json').read_text())['configs']['fast504']
        result['intervals']={v:interval(raw['baseline']['records'],d['records']) for v,d in raw.items() if v!='stale_fault'}
    for split in ('development','validation','test'):
        p=ROOT/(split+'_predictions')/'report.json'
        if p.exists():result.setdefault('accuracy',{})[split]={k:v['summary'] for k,v in json.loads(p.read_text())['configs'].items()}
    for name in ('live_headless','live_gui_record','live_gui_record_owned'):
        p=ROOT/name/'report.json'
        if not p.exists():continue
        raw=json.loads(p.read_text());live={k:v for k,v in raw.items() if k!='runs'};live['pooled_warm']={}
        for variant in {r['variant'] for r in raw['runs']}:
            runs=[r for r in raw['runs'] if r['variant']==variant];rows=[r for d in runs for r in d['rows'][2:]]
            live['pooled_warm'][variant]=dict(runs=len(runs),effective_FPS_wall=[r['effective_FPS_wall'] for r in runs],
                passes=[r['passes_receipt_150ms_P95'] for r in runs],
                percentiles_s={k:{f'p{q}':float(np.percentile([r[k] for r in rows],q)) for q in (50,95,99)} for k in
                    ('receipt_to_completion_wall_s','receipt_to_decision_wall_s','guard_wall_s','controller_wall_s','queue_wait_s','inference_wall_s')})
        result['live'][name]=live
    dump(out/'summary.json',result)
    for name,rows in [('replay_comparison.csv',table),('scan_episodes.csv',event_table)]:
        fields=list(dict.fromkeys(k for r in rows for k in r))
        with (out/name).open('w',newline='') as f:
            writer=csv.DictWriter(f,fields);writer.writeheader();writer.writerows(rows)
    print('Saved paired replay/accuracy/timing tables, scan episodes and clustered intervals.')


if __name__=='__main__':run()
