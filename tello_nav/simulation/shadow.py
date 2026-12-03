"""Read-only DA3 observer and OpenCV monitor. No command adapter capability.

Only RGB enters the neural backend. Registered GT is evaluated separately.
The two controllers are independent; both outputs are hypothetical here.
"""
import argparse,json,signal,time,hashlib
from collections import deque
from dataclasses import asdict
from pathlib import Path
import cv2
import numpy as np
from tello_nav.controller import ControllerConfig,ReactiveController
from tello_nav.replay.logging import plain
from .rgb_camera import GazeboRGBDCamera,aligned_reference,sdf_intrinsics
from .depth_provider import model_backend,model_identity,NeuralProvider
from .perception import wait_pair,color_depth

class ShadowObserver:
 def __init__(self,cfg=None,max_age=.15):
  self.clock=0.;self.max_age=max_age;self.controller=ReactiveController(cfg,clock=lambda:self.clock)
  self.last_reference_depth=None;self.reference=ReactiveController(cfg,clock=lambda:self.clock);self.last=-1
 def consume(self,estimate,pair,now,sim_time):
  if sim_time is None or not np.isfinite(sim_time):return dict(status='unavailable',reason='invalid simulation clock')
  if estimate is None:return dict(status='unavailable',reason='no prediction')
  if estimate.valid_coverage<=0:return dict(status='unavailable',reason='invalid model depth: no finite positive output')
  age=now-estimate.received
  if not 0<=age<=self.max_age:return dict(status='unavailable',reason='stale prediction',age_wall_s=age)
  if estimate.index<=self.last:return dict(status='unavailable',reason='duplicate prediction')
  self.last=estimate.index;self.clock=sim_time
  cmd=self.controller.compute(estimate.depth,estimate.timestamp)
  row=dict(status='fresh',index=estimate.index,RGB_timestamp_SIM=estimate.timestamp,
   received_wall=estimate.received,age_wall_s=age,inference_s=estimate.latency_s,
   shadow_state=cmd.state,hypothetical_command=plain(cmd),sectors=plain(self.controller.sectors),
   never_dispatched=True,comparison='unpaired',reference_state=None)
  if pair is not None:
   rgb,gt,rk,dk=pair
   if abs(rgb.timestamp-estimate.timestamp)<=.004 and abs(gt.timestamp-estimate.timestamp)<=.004:
    reference=aligned_reference(gt.depth,dk,rk)
    self.last_reference_depth=reference
    rc=self.reference.compute(reference,gt.timestamp)
    pf=cmd.forward_backward>0;gf=rc.forward_backward>0
    row.update(comparison='timestamp_paired_RGB_FOV_reference; independent history; NOT active commands',
     GT_timestamp_SIM=gt.timestamp,pair_delta_SIM_s=abs(gt.timestamp-estimate.timestamp),
     confirmed_center_obstacle_miss=bool(pf and self.reference.sectors['center'].known and not self.reference.sectors['center'].clear(self.reference.safe_distance_m)),
     reference_state=rc.state,reference_sectors=plain(self.reference.sectors),
     forward_vs_reference_stop=pf and not gf,false_stop_disagreement=gf and not pf)
  return row

def read_active(path):
 try:return json.loads(Path(path).read_text())
 except (OSError,ValueError):return None

def milliseconds(value):
 return 'N/A' if value is None or not np.isfinite(value) else f'{value*1000:.1f}'

def panel(rgb,gt,pred,row,active,active_fresh):
 def tile(im,title):
  im=cv2.resize(im,(640,360));cv2.rectangle(im,(0,0),(640,32),(12,12,12),-1);cv2.putText(im,title,(8,21),0,.48,(255,255,255),1);return im
 blank=np.zeros((360,640,3),dtype='u1')
 a=tile(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),'LIVE RGB SIM '+str(row.get('live_RGB_timestamp_SIM','N/A')))
 b=tile(color_depth(gt) if gt is not None else blank,'LIVE GT SIM '+str(row.get('live_GT_timestamp_SIM','N/A'))+' / 0..10m')
 c=tile(color_depth(pred) if pred is not None else blank,'DA3 REAL / SUPERVISED RESEARCH' if active.get('mode')=='UNQUALIFIED — SIMULATION ONLY' else 'DA3 SHADOW / REAL OUTPUT / NEVER CONTROLS')
 if pred is None:
  cv2.putText(c,'NO DA3 OUTPUT: '+row.get('reason','warming')[:48],(8,150),0,.5,(80,180,255),1)
 elif row.get('status')!='fresh':
  cv2.rectangle(c,(0,310),(640,360),(0,0,100),-1);cv2.putText(c,'UNAVAILABLE / STALE HISTORY - NOT USED',(5,340),0,.42,(255,255,255),1)

 research=active.get('mode')=='UNQUALIFIED — SIMULATION ONLY'
 d=np.zeros((360,640,3),dtype='u1');lines=['UNQUALIFIED - SIMULATION ONLY' if research else 'ACTIVE: GT ONLY -> PX4',
  ('DA3 active: ' if research else 'GT active: ')+str(active.get('controller_state') if active_fresh else 'ACTIVE FEED STALE' if active else 'IDLE - manual flight NOT STARTED'),
  'DA3 shadow: '+str(row.get('shadow_state') if row.get('status')=='fresh' else 'UNAVAILABLE: '+row.get('reason','warming')),
  'age WALL ms: '+milliseconds(row.get('age_wall_s')),
  'infer ms: '+milliseconds(row.get('inference_s'))]
 if research:
  lines += ['STOP REASON: '+str(active.get('stop_reason')), 'Supervisor: '+str(active.get('supervisor_reason')), 'Requested / applied: '+str(active.get('requested_velocity',{}).get('forward_m_s'))+' / '+str(active.get('applied_velocity',{}).get('forward_m_s'))]
 if active_fresh:lines += [f"Speed {active.get('actual_speed_m_s')} m/s",f"Body wall clearance {active.get('wall_clearance_m')} m",'Safety: '+str(active.get('safety_event')), 'ACT cmd fwd m/s: '+str(active.get('applied_velocity',{}).get('forward_m_s'))]
 telemetry=row.get('PX4_telemetry',{});lines += ['PX4: '+str(telemetry.get('status','connecting'))+' / '+('ARMED' if telemetry.get('armed') else 'DISARMED' if telemetry.get('armed') is False else 'arming UNKNOWN'), 'PX4 speed: '+str(telemetry.get('speed_m_s'))+' m/s', 'Mode: '+str(telemetry.get('flight_mode')), 'PX4 pos NED: '+str(telemetry.get('position_NED_m'))]
 lines += ['DA3 hypothetical RC forward: '+str(row.get('hypothetical_command',{}).get('forward_backward') if row.get('status')=='fresh' else 'N/A')+' (NEVER SENT)']
 lines += ['Front-wall body clearance: '+str(row.get('front_wall_clearance_m'))+' m']
 lines += [('Paired GT state: ' if row.get('status')=='fresh' else 'Last paired GT (history): ')+str(row.get('reference_state')), 'DA3 capture SIM: '+str(row.get('RGB_timestamp_SIM'))]
 for name,s in row.get('sectors',{}).items():lines.append(f"SH {name}: min={s['minimum_m']:.2f} P10={s['distance_m']:.2f}" if s['known'] else f'SH {name}: UNKNOWN')
 if active_fresh:
  for name,s in active.get('sector_distances',{}).items():lines.append(f"ACT {name}: P10={s['distance_m']:.2f}" if s['known'] else f'ACT {name}: UNKNOWN')
 for name,s in row.get('reference_sectors',{}).items():lines.append(f"GT {name}: min={s['minimum_m']:.2f} P10={s['distance_m']:.2f}" if s['known'] else f'GT {name}: UNKNOWN')
 if row.get('status')=='fresh' and row.get('forward_vs_reference_stop'):lines.append('WARNING: SHADOW FORWARD / PAIRED GT STOP')
 if row.get('status')=='fresh' and row.get('false_stop_disagreement'):lines.append('DISAGREEMENT: shadow STOP / paired GT FORWARD')
 for i,line in enumerate(lines[:24]):cv2.putText(d,str(line)[:65],(8,18+i*14),0,.43,(80,210,255) if i>10 else (255,255,255),1)
 return np.vstack((np.hstack((a,b)),np.hstack((c,d))))

def run(args):
 out=Path(args.output);out.mkdir(parents=True,exist_ok=False);cfg=ControllerConfig(**json.loads(Path(args.config).read_text())['controller'])
 cv2.setNumThreads(1)
 from .research_exchange import PredictionWriter
 exchange=PredictionWriter(out/'prediction.npz')
 camera=GazeboRGBDCamera(model=args.model,calibration=sdf_intrinsics(args.camera_rig or args.px4_root));worker=None;observer=ShadowObserver(cfg);stop=False
 def stopping(*_):
  nonlocal stop
  stop=True
 signal.signal(signal.SIGTERM,stopping);signal.signal(signal.SIGINT,stopping)
 start=time.monotonic();saved_fresh_at=0.;rendered_at=0.;published_at=0.;fresh_count=0;last_fresh_wall=None;image=None;samples=0;latest=dict(status='unavailable',reason='warming');shown=None;last=-1;log=(out/'shadow.jsonl').open('w');status=out/'status.json'
 telemetry=None
 if args.px4_pid:
  from .shadow_telemetry import TelemetryPoller
  telemetry=TelemetryPoller(args.px4_root,args.px4_pid)
 try:
  rgb,gt,rk,dk=wait_pair(camera,40);(out/'camera.json').write_text(json.dumps(rk.calibration_json(),indent=2))
  try:
   import torch
   torch.set_num_threads(8);torch.set_num_interop_threads(1)
   backend=model_backend('da3',out/'camera.json','cuda',True,da3_config='fast504');identity=model_identity('da3',backend)
   worker=NeuralProvider('da3',backend,rk.fingerprint)
  except Exception as exc:
   identity=dict(available=False,error=str(exc));latest=dict(status='unavailable',reason='model unavailable: '+str(exc))
  (out/'identity.json').write_text(json.dumps(identity,indent=2))
  if args.display:
   cv2.namedWindow('GT FLIGHT / DA3 READ-ONLY SHADOW',cv2.WINDOW_NORMAL|cv2.WINDOW_GUI_NORMAL);cv2.resizeWindow('GT FLIGHT / DA3 READ-ONLY SHADOW',1280,720)
  while not stop and (args.seconds is None or time.monotonic()-start<args.seconds):
   f=camera.rgb_snapshot()['frame']
   if worker is not None:worker.submit(f)
   estimate=worker.latest() if worker else None;now=time.monotonic();snap=camera.snapshot()
   if estimate is not None and estimate.index!=last:
    exchange.publish(estimate)
    last=estimate.index;pair=camera.pair(at=estimate.timestamp,tolerance=.004)
    latest=observer.consume(estimate,pair,now,snap['sim_time']);samples+=1
    latest.update(inference_s=estimate.latency_s,completed_wall=estimate.processed,completion_age_wall_s=estimate.processed-estimate.received,observer_delay_wall_s=max(0.,now-estimate.processed),queue_and_submit_wall_s=max(0.,estimate.processed-estimate.received-estimate.latency_s),depth_shape=list(estimate.depth.shape),valid_coverage=estimate.valid_coverage,depth_units='m camera Z')
    if latest.get('status')=='fresh':fresh_count+=1;last_fresh_wall=time.monotonic();rendered_at=0.
    active=read_active(args.active_feed);latest['active_observation']=active
    latest['active_observation_age_wall_s']=now-active['monotonic_time_s'] if active else None
    latest['hypothetical_telemetry']='none; fixed original threshold, independent of active dynamic stopping margin'
    latest['prediction_sha256']=hashlib.sha256(estimate.depth.tobytes()).hexdigest()
    latest['input_rgb_sha256']=hashlib.sha256(pair[0].rgb.tobytes()).hexdigest() if pair is not None else None
    latest['active_time_relation']='observation only; not a timestamp-matched decision comparison'
    latest['PX4_telemetry']=dict(telemetry.latest) if telemetry else dict(status='unavailable')
    latest['front_wall_clearance_m']=(6.-snap['pose']['x']-.5) if snap.get('pose') and snap.get('pose_received') is not None and 0<=now-snap['pose_received']<=.5 else None
    log.write(json.dumps(latest,allow_nan=False)+'\n');log.flush()
    shown=estimate.depth
   if estimate is not None and latest.get('status')=='fresh':latest=dict(latest,age_wall_s=now-estimate.received)
   if worker is not None and worker.error:latest=dict(status='unavailable',reason=worker.error)
   if estimate is not None and now-estimate.received>.15:latest=dict(latest,status='unavailable',reason='stale prediction',age_wall_s=now-estimate.received,inference_s=estimate.latency_s,RGB_timestamp_SIM=estimate.timestamp)
   now=time.monotonic()
   latest['front_wall_clearance_m']=(6.-snap['pose']['x']-.5) if snap.get('pose') and snap.get('pose_received') is not None and 0<=now-snap['pose_received']<=.5 else None
   latest['PX4_telemetry']=dict(telemetry.latest) if telemetry else dict(status='unavailable',error='no SITL PID supplied')
   if latest['PX4_telemetry'].get('status')=='connected' and now-latest['PX4_telemetry'].get('received_wall',0)>.5:latest['PX4_telemetry']['status']='stale'
   active=read_active(args.active_feed);fresh=active is not None and 0<=now-active.get('monotonic_time_s',-1)<=.5
   if now-rendered_at<.2:
    if now-published_at>=.1:
     tmp=status.with_suffix('.tmp');tmp.write_text(json.dumps(dict(latest,updated_wall=now,samples=samples,fresh_samples=fresh_count,last_fresh_wall=last_fresh_wall,never_dispatched=True),allow_nan=False));tmp.replace(status);published_at=now
    time.sleep(.01);continue
   rendered_at=now
   current_pair=camera.pair();gt_display=aligned_reference(current_pair[1].depth,current_pair[3],current_pair[2]) if current_pair else None
   # RGB/current GT display are live; prediction has its own displayed timestamp.
   display_rgb=f.rgb
   # Live camera panels must not follow the slower neural result cache.
   latest['live_RGB_timestamp_SIM']=f.timestamp
   latest['live_GT_timestamp_SIM']=current_pair[1].timestamp if current_pair else None
   image=panel(display_rgb,gt_display,shown,latest,active or {},fresh)
   if args.display:
    cv2.imshow('GT FLIGHT / DA3 READ-ONLY SHADOW',image)
    if cv2.waitKey(1)&255 in (27,ord('q')) or cv2.getWindowProperty('GT FLIGHT / DA3 READ-ONLY SHADOW',cv2.WND_PROP_VISIBLE)<1:break
   if latest.get('status')=='fresh' and now-saved_fresh_at>.5:
    cv2.imwrite(str(out/'fresh_monitor.png'),image);(out/'fresh_monitor.json').write_text(json.dumps(latest,allow_nan=False));saved_fresh_at=now
   if samples and samples%20==0:cv2.imwrite(str(out/'monitor.png'),image)
   payload=dict(latest,updated_wall=now,samples=samples,fresh_samples=fresh_count,last_fresh_wall=last_fresh_wall,never_dispatched=True,shadow_output_dir=str(out))
   tmp=status.with_suffix('.tmp');tmp.write_text(json.dumps(payload,allow_nan=False));tmp.replace(status);published_at=now
   time.sleep(.005)
  if samples and image is not None:cv2.imwrite(str(out/'monitor.png'),image)
 finally:
  exchange.close()
  if worker:worker.close()
  if telemetry:telemetry.close()
  camera.close();log.close()
  if args.display:cv2.destroyAllWindows()
  status.write_text(json.dumps(dict(status='closed',reason='monitor stopped; cached results are not live',updated_wall=time.monotonic(),never_dispatched=True)))
  (out/'closed.json').write_text(json.dumps(dict(samples=samples,never_dispatched=True)))

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--px4-root',required=True);p.add_argument('--camera-rig');p.add_argument('--model',default='x500_depth_0');p.add_argument('--output',required=True)
 p.add_argument('--px4-pid',type=int);p.add_argument('--active-feed',default='outputs/simulation/demo/active.json');p.add_argument('--config',default='simulation/configs/x500.json');p.add_argument('--display',action='store_true');p.add_argument('--seconds',type=float)
 run(p.parse_args())
