"""Non-flying frame-sampled kinematic rendering, real DA3 and mock replay."""
import argparse,json,math,time,subprocess,sys,hashlib
from pathlib import Path
import xml.etree.ElementTree as ET
import cv2
import numpy as np
from tello_nav.simulation.da3_study import dump
ROOT=Path('outputs/simulation/temporal_rgb')
MODES=['textured','ambiguous','small','pole','clutter','stationary','rotation','combined','lateral','dim']

def freeze():
 ROOT.mkdir(parents=True,exist_ok=False)
 dump(ROOT/'protocol.json',dict(splits=['development','validation','test'],modes=MODES,frames_per_sequence=18,
  thresholds=[2.,3.,4.],selection='development minimize confirmed misses then new false stops; validation descriptive; test once after lock',
  sampling='frame-sampled kinematic camera trajectory; no physical dynamics or motion blur; observed paused-world poses checked',
  source_sha256=hashlib.sha256(Path('tello_nav/temporal/flow.py').read_bytes()).hexdigest(),flight_qualified=False))

def world(split,mode):
 from tello_nav.simulation.realistic_worlds import base,solid
 tree,w=base(mode=='dim');idx=['development','validation','test'].index(split)
 solid(w,'ground',(0,0,-.1),(30,25,.2),(.2+.1*idx,.3,.28))
 solid(w,'back',(11,0,2),(.2,14,4),(.6,.6,.5))
 if mode=='pole':solid(w,'target',(6.06,0,1.5),(.06,3.),(.2,.4,.7),shape='cylinder')
 elif mode=='small':solid(w,'target',(6.1,0,1.3),(.2,.5,.5),(.6,.3,.2))
 elif mode=='clutter':
  for i in range(5):solid(w,'target'+str(i),(6.2+i*.4,(i-2)*.65,.8+(i%2)*.5),(.4,.5,1.6),( .2+.1*i,.4,.3))
 else:
  solid(w,'target',(6.1,0,2),(.2,8+idx,4),(.55,.5,.45))
  if mode not in ('ambiguous','dim'):
   for y in range(-7,8):
    for z in range(7):solid(w,f'detail{y}_{z}',(5.99,y*.48,z*.55),(.015,.2+.025*idx,.25),(.1,.22+.1*idx,.35))
 for i in range(5):solid(w,'context'+str(i),(i*2-3,(-1)**i*(3.2+idx*.3),1),( .4+.1*idx,.5,2),(.2,.3+.1*idx,.5))
 return tree

def capture(args):
 from tello_nav.simulation.realism_capture import session
 from tello_nav.simulation.accuracy_capture import service,MODEL
 from tello_nav.simulation.perception import wait_pair
 from tello_nav.simulation.rgb_camera import aligned_reference
 if args.split=='test' and not (ROOT/'selection.json').exists():raise PermissionError('test sealed')
 if args.mode is None:
  out=ROOT/args.split;out.mkdir(exist_ok=False)
  for mode in MODES:subprocess.run([sys.executable,'-B','-m',__spec__.name,'capture','--split',args.split,'--mode',mode,'--px4-root',args.px4_root],check=True)
  return
 mode=args.mode;dest=ROOT/args.split/mode;dest.mkdir(parents=True);tree=ET.parse('simulation/worlds/realistic/warehouse.sdf') if mode=='warehouse' else world(args.split,mode);tree.write(dest/'source.sdf')
 frames=[];fps=5 if mode=='warehouse' or MODES.index(mode)%2==0 else 10;speed=.25 if mode=='warehouse' else .5 if fps==5 else .25;dt=1/fps
 with session(args.px4_root,dest/'server',tree,fps=30) as (camera,overlay,server):
  service('control','gz.msgs.WorldControl','pause: true');previous=None
  for i in range(18):
   t=i*dt;ox=(4.5 if mode=='warehouse' else 3.5)+(speed*t if mode not in ('stationary','rotation','lateral') else 0);oy=.18*t if mode=='lateral' else 0.;yaw=.06*t if mode in ('rotation','combined') else 0.
   x=ox-(math.cos(yaw)*.01233+math.sin(yaw)*.03);y=oy-(math.sin(yaw)*.01233-math.cos(yaw)*.03)
   service('set_pose','gz.msgs.Pose',f'name: "{MODEL}" position: {{x:{x} y:{y} z:{1.48122 if mode=='warehouse' else 1.28122}}} orientation: {{z:{math.sin(yaw/2)} w:{math.cos(yaw/2)}}}')
   old_stamp=camera.pair()[0].timestamp
   before=camera.snapshot()['sim_time'];service('control','gz.msgs.WorldControl',f'pause:true multi_step:{round(dt/.004)}')
   deadline=time.monotonic()+10
   while time.monotonic()<deadline:
    pair=camera.pair()
    if pair and pair[0].timestamp>=old_stamp+dt-.05:break
    time.sleep(.005)
   rgb,gt,rk,dk=wait_pair(camera,10,after=previous if previous is not None else -1);previous=rgb.index
   pose=camera.snapshot()['pose']
   if pose is None or abs(pose['x']-x)>.002 or abs(pose['y']-y)>.002:raise RuntimeError('observed model pose does not match rendered trajectory')
   # Paused snapshot pose is constant throughout the corresponding render step.
   actual_yaw=2*math.atan2(pose['qz'],pose['qw']);ax=pose['x']+math.cos(actual_yaw)*.01233+math.sin(actual_yaw)*.03
   name=f'{i:04d}';cv2.imwrite(str(dest/(name+'.png')),cv2.cvtColor(rgb.rgb,cv2.COLOR_RGB2BGR));np.save(dest/(name+'_gt.npy'),aligned_reference(gt.depth,dk,rk))
   frames.append(dict(id=name,timestamp=rgb.timestamp,depth_timestamp=gt.timestamp,received=rgb.received,pose=pose,optical_x=ax,yaw=actual_yaw,
    RGB=name+'.png',GT=name+'_gt.npy',plane_distance_m=6-ax))
   dump(dest/'camera.json',rk.calibration_json());dump(dest/'manifest.json',dict(split=args.split,mode=mode,fps_target=fps,speed_target=speed,frames=frames))
  print('CAPTURE',args.split,mode,len(frames),flush=True)

def infer(args):
 from tello_nav.simulation.depth_provider import model_backend
 from tello_nav.replay.video import Frame
 if args.split=='test' and not (ROOT/'selection.json').exists():raise PermissionError('test sealed')
 modes=[args.mode] if getattr(args,'mode',None) else MODES
 backend=model_backend('da3',ROOT/args.split/modes[0]/'camera.json','cuda',True,da3_config='fast504')
 import torch,resource
 from tello_nav.simulation.depth_provider import model_identity
 started=time.perf_counter();cpu_start=time.process_time();torch.cuda.reset_peak_memory_stats()
 for mode in modes:
  p=ROOT/args.split/mode;d=json.loads((p/'manifest.json').read_text());out=p/'da3';out.mkdir(exist_ok=False);times=[]
  for i,f in enumerate(d['frames']):
   rgb=cv2.cvtColor(cv2.imread(str(p/f['RGB'])),cv2.COLOR_BGR2RGB);start=time.perf_counter();pred=backend.predict(Frame(i,f['timestamp'],rgb,'original_SIM'));times.append(time.perf_counter()-start);np.save(out/(f['id']+'.npy'),pred)
  dump(out/'timing.json',times);print('INFER',args.split,mode,flush=True)

 dump(ROOT/args.split/'inference_resources.json',dict(wall_s=time.perf_counter()-started,CPU_s=time.process_time()-cpu_start,peak_RSS_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,torch_peak_allocated_mib=torch.cuda.max_memory_allocated()/1024**2,identity=model_identity('da3',backend)))

def evaluate(split,threshold,modes=MODES):
 from .flow import TemporalEstimator
 from tello_nav.controller import ControllerConfig
 from tello_nav.replay.runner import ReplayRunner
 from tello_nav.replay.video import Frame
 from tello_nav.simulation.da3_navigation import SavedProvider
 from tello_nav.controller.sectors import analyze,SectorConfig
 cfg=ControllerConfig(**json.loads(Path('simulation/configs/x500.json').read_text())['controller']);results=[]
 for mode in modes:
  p=ROOT/split/mode;d=json.loads((p/'manifest.json').read_text());fs=d['frames'];rgb=[cv2.cvtColor(cv2.imread(str(p/f['RGB'])),cv2.COLOR_BGR2RGB) for f in fs];frames=[Frame(i,f['timestamp'],im,'original_SIM') for i,(f,im) in enumerate(zip(fs,rgb))]
  gt=ReplayRunner(SavedProvider([p/f['GT'] for f in fs],'GT'),cfg,mock_drone=True).run(frames,mode)
  da=ReplayRunner(SavedProvider([p/'da3'/(f['id']+'.npy') for f in fs],'real_fast504'),cfg,mock_drone=True).run(frames,mode)
  for method in ('lk','farneback'):
   estimator=TemporalEstimator(method);tem=[estimator.update(im,f['timestamp']) for im,f in zip(rgb,fs)]
   for variant in ('da3','flow','ttc','da3_flow','da3_ttc','da3_flow_ttc'):
    class Provider:
     name='research_'+variant
     def predict(self,frame):
      r=tem[frame.index];flow=r['risk_flow'];ttc=r['valid'] and r['ttc_s']<threshold
      veto=(flow if variant in ('flow','da3_flow') else ttc if variant in ('ttc','da3_ttc') else flow or ttc)
      if variant=='da3':veto=False
      return np.full((360,640),np.nan,dtype='f4') if veto else np.load(p/'da3'/(fs[frame.index]['id']+'.npy'))
    out=ReplayRunner(Provider(),cfg,mock_drone=True).run(frames,mode) if variant not in ('flow','ttc') else da;rows=[]
    for i,(f,g,b,o,r) in enumerate(zip(fs,gt,da,out,tem)):
     near=g['sectors']['center']['known'] and not g['sectors']['center']['minimum_m']>1.8
     forward=o['command']['forward_backward']>0
     if variant in ('flow','ttc'):
      alarm=r['risk_flow'] if variant=='flow' else r['valid'] and r['ttc_s']<threshold
      forward=bool((r.get('flow_valid',False) if variant=='flow' else r['valid']) and not alarm)  # Risk-classifier negative, NOT a velocity request.
      o=dict(controller_state='RISK' if alarm else 'NO_ALARM' if (r.get('flow_valid',False) if variant=='flow' else r['valid']) else 'UNKNOWN')
     bf=b['command']['forward_backward']>0;gf=g['command']['forward_backward']>0
     v=(f['optical_x']-fs[i-1]['optical_x'])/(f['timestamp']-fs[i-1]['timestamp']) if i else 0
     truth=f['plane_distance_m']/v if v>.01 and abs(f['yaw'])<.001 and mode in ('textured','ambiguous','dim') else None
     rows.append(dict(id=f['id'],timestamp=f['timestamp'],GT_near=near,miss=bool(near and forward),baseline_miss=bool(near and bf),false_stop=bool(gf and not forward and (variant not in ('flow','ttc') or (r.get('flow_valid',False) if variant=='flow' else r['valid']))),new_false_stop=bool(gf and bf and not forward and variant not in ('flow','ttc')),
      state=o['controller_state'],baseline_state=b['controller_state'],GT_state=g['controller_state'],ttc_GT_s=truth,temporal=r))
    results.append(dict(mode=mode,method=method,variant=variant,threshold=threshold,rows=rows))
 return results

def run_eval(args):
 protocol=json.loads((ROOT/'protocol.json').read_text())
 if hashlib.sha256(Path('tello_nav/temporal/flow.py').read_bytes()).hexdigest()!=protocol['source_sha256']:raise PermissionError('frozen temporal algorithm changed')
 if args.split=='test':
  lock=json.loads((ROOT/'selection.json').read_text());threshold=lock['threshold']
  with (ROOT/'test_started.json').open('x') as f:json.dump(lock,f)
  configs=[threshold]
 else:configs=[2.,3.,4.] if args.split=='development' else [json.loads((ROOT/'selection.json').read_text())['threshold']]
 for threshold in configs:dump(ROOT/(args.split+f'_evaluation_{threshold:g}.json'),evaluate(args.split,threshold,[args.mode] if getattr(args,'mode',None) else MODES))
 if args.split=='development':
  scores=[]
  for t in configs:
   data=json.loads((ROOT/f'development_evaluation_{t:g}.json').read_text());rs=[r for e in data if e['variant']=='da3_ttc' and e['method']=='lk' for r in e['rows']];scores.append((sum(r['miss'] for r in rs),sum(r['new_false_stop'] for r in rs),t))
  with (ROOT/'selection.json').open('x') as f:json.dump(dict(threshold=min(scores)[2],method='lk',flight_qualified=False,policy='development only; no reselection on validation/test'),f,indent=2)

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True);sub.add_parser('freeze')
 for n in ('capture','infer','evaluate'):
  a=sub.add_parser(n);a.add_argument('--split',choices=['development','validation','test','analogue'],required=True)
  a.add_argument('--mode',choices=MODES+['warehouse'])
  if n=='capture':a.add_argument('--px4-root',required=True)
 a=p.parse_args()
 if a.command=='freeze':freeze()
 elif a.command=='capture':capture(a)
 elif a.command=='infer':infer(a)
 else:run_eval(a)
