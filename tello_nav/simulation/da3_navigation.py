"""Actual controller/Mock ReplayRunner analysis of saved neural predictions.

Stationary scan order is not a flight trajectory. Original timestamps are kept.
No PX4 or physical adapter can be constructed by this module.
"""
import json
from pathlib import Path
import time

import cv2
import numpy as np

from tello_nav.controller import ControllerConfig,ReactiveController
from tello_nav.replay.runner import ReplayRunner,ReplayConfig
from tello_nav.replay.video import Frame


class SavedProvider:
    def __init__(self,paths,name):self.paths,self.name=paths,name
    def predict(self,frame):return np.load(self.paths[frame.index])


def navigation(rows,corpus,prediction_dir,delay_wall_s=0.):
    corpus,prediction_dir=Path(corpus),Path(prediction_dir)
    cfg=ControllerConfig(**json.loads(Path('simulation/configs/x500.json').read_text())['controller'])
    scenes=sorted({r['scene'] for r in rows});result=dict(scenarios={},false_safe_disagreement=0,
        forward_when_GT_sector_blocked=0,forward_when_GT_center_obstacle=0,forward_when_GT_unknown=0,
        false_stop_disagreement=0,state_transitions=0,CPU_decision_s=[])
    for scene in scenes:
        ordered=sorted([r for r in rows if r['scene']==scene],key=lambda r:r['rgb_timestamp_s'])
        frames=[Frame(i,r['rgb_timestamp_s'],cv2.cvtColor(cv2.imread(str(corpus/r['rgb_path'])),cv2.COLOR_BGR2RGB),
            'original_Gazebo_SIM_capture') for i,r in enumerate(ordered)]
        gt=SavedProvider([corpus/r['reference_path'] for r in ordered],'registered_GT')
        pred=SavedProvider([prediction_dir/(r['id']+'.npy') for r in ordered],'real_DA3_saved_predictions')
        # Primary offline comparison is exact original capture order without
        # timing perturbation; secondary virtual run uses measured delay.
        reference=ReplayRunner(gt,cfg,mock_drone=True).run(frames,scene+'_GT')
        decisions=ReplayRunner(pred,cfg,mock_drone=True).run(frames,scene+'_DA3')
        delayed=ReplayRunner(pred,cfg,ReplayConfig(mode='virtual',inference_delay_s=delay_wall_s*.25,
            communication_delay_s=.05*.25),mock_drone=True).run(frames,scene+'_measured_delay_counterfactual')
        stale=ReplayRunner(pred,cfg,ReplayConfig(mode='virtual',inference_delay_s=1.),mock_drone=True).run(frames,scene+'_stale_SIM_fault')
        assert all(r['command']['forward_backward']==0 for r in stale)
        n_false=n_blocked=n_stop=n_center=n_unknown=0;states=[r['controller_state'] for r in decisions]
        case_rows=[]
        clock=0.;profiler=ReactiveController(cfg,clock=lambda:clock)
        for i,(r,p,g,t) in enumerate(zip(ordered,decisions,reference,delayed)):
            pf=p['command']['forward_backward']>0;gf=g['command']['forward_backward']>0
            blocked=any(not s['known'] or s['minimum_m']<=g['safe_distance_m'] or s['distance_m']<=g['safe_distance_m'] for s in g['sectors'].values())
            center=g['sectors']['center'];center_obstacle=center['known'] and (center['minimum_m']<=g['safe_distance_m'] or center['distance_m']<=g['safe_distance_m'])
            unknown=any(not s['known'] for s in g['sectors'].values())
            n_false+=int(pf and not gf);n_blocked+=int(pf and blocked);n_stop+=int(gf and not pf)
            n_center+=int(pf and center_obstacle);n_unknown+=int(pf and unknown)
            clock=r['rgb_timestamp_s'];depth=pred.predict(frames[i]);before=time.perf_counter();profiler.compute(depth,clock);cpu=time.perf_counter()-before
            result['CPU_decision_s'].append(cpu)
            case_rows.append(dict(id=r['id'],original_timestamp=r['rgb_timestamp_s'],GT_state=g['controller_state'],
                predicted_state=p['controller_state'],command=p['command'],mock_execution=p['mock_execution'],
                sectors=p['sectors'],GT_sectors=g['sectors'],safe_distance_m=p['safe_distance_m'],
                false_safe_disagreement=pf and not gf,forward_when_GT_sector_blocked=pf and blocked,
                forward_when_GT_center_obstacle=pf and center_obstacle,forward_when_GT_unknown=pf and unknown,
                false_stop_disagreement=gf and not pf,delayed_state=t['controller_state'],
                static_false_clear=r['metrics']['static_sector_diagnostic']['2.15m']['false_free_frame']))
        transitions=sum(a!=b for a,b in zip(states,states[1:]));result['false_safe_disagreement']+=n_false
        result['forward_when_GT_sector_blocked']+=n_blocked;result['false_stop_disagreement']+=n_stop;result['state_transitions']+=transitions
        result['forward_when_GT_center_obstacle']+=n_center;result['forward_when_GT_unknown']+=n_unknown
        result['scenarios'][scene]=dict(records=case_rows,transitions=transitions,stale_fault_all_zero=True,
            mode='original stationary scan order; not a continuous flight',telemetry='not supplied; primary thresholds unchanged',
            timing_counterfactual='measured WALL inference P95 times 0.25 RTF plus assumed 50ms WALL communication; not measured MAVLink flight latency')
    values=result.pop('CPU_decision_s');result['CPU_decision_percentiles_s']={f'p{p}':float(np.percentile(values,p)) for p in (50,95,99)}
    return result
