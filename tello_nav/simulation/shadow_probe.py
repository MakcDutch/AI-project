"""Stationary native GT timing under shadow load; no command adapter exists."""
import argparse,json,os,time
from pathlib import Path
import numpy as np
from tello_nav.controller import ControllerConfig,ReactiveController
from tello_nav.replay.logging import plain
from .demo import require_prepared,environment
from .gazebo_camera import GazeboCamera

def run(args):
 config=require_prepared();os.environ.update(environment(config));out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
 cfg=ControllerConfig(**json.loads(Path('simulation/configs/x500.json').read_text())['controller']);clock=0.;controller=ReactiveController(cfg,clock=lambda:clock)
 camera=GazeboCamera();rows=[];last=-1;start=time.monotonic();previous=start;intervals=[];startup=None
 try:
  while time.monotonic()-start<args.seconds:
   if camera.topic is None:
    try:camera.discover()
    except RuntimeError:time.sleep(.05);continue
   s=camera.snapshot();now=time.monotonic()
   if last!=-1:intervals.append(now-previous)
   previous=now
   if s['pose'] and s['pose']['z']>.5:raise RuntimeError('stationary probe requires vehicle on ground')
   f=s['frame']
   if f is not None and f.index!=last:
    last=f.index
    if startup is None:startup=now-start
    clock=s['sim_time'];before=time.monotonic();cmd=controller.compute(f.depth,f.timestamp);end=time.monotonic()
    rows.append(dict(capture_SIM_s=f.timestamp,received_wall=f.received,decision_wall=end,age_wall_s=end-f.received,
     controller_CPU_s=end-before,state=cmd.state,sectors=plain(controller.sectors),pose=s['pose'],never_dispatched=True))
   time.sleep(.02)
 finally:camera.close()
 if not rows:raise RuntimeError('no real GT frames captured')
 report=dict(stationary=True,no_PX4_adapter=True,never_dispatched=True,rows=rows,effective_FPS_wall=len(rows)/(time.monotonic()-start),
  percentiles_s={k:{f'p{q}':float(np.percentile([r[k] for r in rows],q)) for q in (50,95,99)} for k in ('age_wall_s','controller_CPU_s')},
  startup_wall_s=startup,max_poll_gap_wall_s=max(intervals),command_timeout_s=.3,sensor_timeout_s=.5,
  command_loop_budget_met=max(intervals)<=.3,sensor_budget_met=max(r['age_wall_s'] for r in rows)<=.5)
 (out/'probe.json').write_text(json.dumps(report,indent=2));print({k:v for k,v in report.items() if k!='rows'})
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seconds',type=float,default=12);p.add_argument('--output',required=True);a=p.parse_args()
 if not 1<=a.seconds<=60:p.error('seconds must be 1..60')
 run(a)
