"""Stationary technical freshness benchmark, never flight or qualification."""
import argparse,time,json,xml.etree.ElementTree as ET
from collections import OrderedDict
from pathlib import Path
import numpy as np
from tello_nav.controller import ReactiveController,ControllerConfig
from tello_nav.simulation.realism_capture import session,settle
from tello_nav.simulation.depth_provider import model_backend,NeuralProvider
from tello_nav.simulation.da3_live import ObservedBackend
from tello_nav.simulation.da3_study import dump
from .flow import TemporalEstimator
from .study import ROOT

def run(args):
 out=Path(args.output);out.mkdir(parents=True,exist_ok=False);report=dict(qualification_report=False,stationary_camera=True,flight=False,no_dispatch=True,runs=[])
 with session(args.px4_root,out/'server',ET.parse('simulation/worlds/realistic/wall_textured.sdf'),fps=30) as (camera,overlay,server):
  rgb,gt,rk,dk=settle(camera,(3.5,0,1.3));dump(out/'camera.json',rk.calibration_json());backend=model_backend('da3',out/'camera.json','cuda',True,da3_config='fast504')
  for method in ('lk','farneback'):
   flow=TemporalEstimator(method);observed=ObservedBackend(backend);worker=NeuralProvider('da3',observed,rk.fingerprint)
   cached=OrderedDict();last=done=-1;previous_receipt=None;rows=[];start=time.monotonic();clock=0.
   cfg=ControllerConfig(**json.loads(Path('simulation/configs/x500.json').read_text())['controller']);controller=ReactiveController(cfg,clock=lambda:clock)
   try:
    while time.monotonic()-start<12:
     f=camera.rgb_snapshot()['frame']
     if f.index!=last:
      last=f.index;r=flow.update(f.rgb,f.timestamp);cached[f.index]=(r,previous_receipt if previous_receipt is not None else f.received);previous_receipt=f.received
      while len(cached)>128:cached.popitem(last=False)
      observed.submit_observation(f,camera.snapshot()['sim_time']);worker.submit(f)
     if worker.error:raise RuntimeError(worker.error)
     e=worker.latest()
     if e is not None and e.index!=done:
      done=e.index;r,oldest=cached[e.index];clock=camera.snapshot()['sim_time'];veto=r['valid'] and r['ttc_s']<2.
      cmd=controller.compute(None if veto else e.depth,e.timestamp);end=time.monotonic();details=observed.completed.pop(e.index)
      rows.append(dict(index=e.index,received=e.received,oldest_receipt=oldest,capture_SIM=e.timestamp,
       receipt_to_completion_s=e.processed-e.received,current_receipt_to_decision_s=end-e.received,oldest_receipt_to_decision_s=end-oldest,
       flow_runtime_s=r['runtime_s'],inference_s=e.latency_s,queue_s=details['queue_wait_s'],state=cmd.state,dispatched=False))
     time.sleep(.002)
   finally:worker.close()
   warm=rows[2:];metrics={k:{f'p{q}':float(np.percentile([r[k] for r in warm],q)) for q in (50,95,99)} for k in ('receipt_to_completion_s','current_receipt_to_decision_s','oldest_receipt_to_decision_s','flow_runtime_s','inference_s','queue_s')}
   report['runs'].append(dict(method=method,rows=rows,percentiles_s=metrics,effective_FPS_wall=len(rows)/(time.monotonic()-start),passes_current_receipt_150ms_P95=metrics['receipt_to_completion_s']['p95']<=.15))
   dump(out/'report.json',report);print(method,metrics,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--px4-root',required=True);p.add_argument('--output',required=True);run(p.parse_args())
