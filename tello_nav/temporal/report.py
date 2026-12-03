"""Frozen-result scientific summaries and non-flying preview videos."""
import json,hashlib
from pathlib import Path
import cv2
import numpy as np
from .study import ROOT,MODES
from tello_nav.simulation.da3_study import dump

def run():
 out=ROOT/'analysis';out.mkdir(exist_ok=True);lock=json.loads((ROOT/'selection.json').read_text());threshold=lock['threshold'];summary=dict(selection=lock,flight_qualified=False,splits={})
 for split in ('development','validation','test','analogue'):
  path=ROOT/f'{split}_evaluation_{threshold:g}.json'
  if not path.exists():continue
  data=json.loads(path.read_text());table={}
  for method in ('lk','farneback'):
   for variant in ('da3','flow','ttc','da3_flow','da3_ttc','da3_flow_ttc'):
    entries=[e for e in data if e['method']==method and e['variant']==variant];rows=[r for e in entries for r in e['rows']]
    if not rows:continue
    ts=[r['temporal']['runtime_s'] for r in rows];errors=[abs(r['temporal']['ttc_s']-r['ttc_GT_s']) for r in rows if r['ttc_GT_s'] is not None and r['temporal']['valid']]
    table[method+'_'+variant]=dict(metric_semantics='risk classifier, UNKNOWN excluded from confident negatives; not vehicle commands' if variant in ('flow','ttc') else 'actual controller/mock replay',unknown_GT_near_frames=sum(r['GT_near'] and not (r['temporal'].get('flow_valid',False) if variant=='flow' else r['temporal']['valid']) for r in rows),frames=len(rows),GT_near=sum(r['GT_near'] for r in rows),misses=sum(r['miss'] for r in rows),false_stops=sum(r['false_stop'] for r in rows),new_false_stops=sum(r['new_false_stop'] for r in rows),
     recovered_frames=sum(r['baseline_miss'] and not r['miss'] for r in rows),unknown=sum(not (r['temporal'].get('flow_valid',False) if variant=='flow' else r['temporal']['valid']) for r in rows),
     TTC_absolute_error_mean_s=float(np.mean(errors)) if errors else None,TTC_evaluated_pairs=len(errors),
     temporal_runtime_s={f'p{q}':float(np.percentile(ts,q)) for q in (50,95,99)},
     sequences_with_unsafe_forward=sum(any(r['miss'] for r in e['rows']) for e in entries),
     near_sequences=sum(any(r['GT_near'] for r in e['rows']) for e in entries),
     by_mode={e['mode']:dict(misses=sum(r['miss'] for r in e['rows']),false_stops=sum(r['false_stop'] for r in e['rows']),unknown=sum(not r['temporal']['valid'] for r in e['rows'])) for e in entries})
  summary['splits'][split]=table
  samples=[e for e in data if e['method']=='lk' and e['variant']=='da3_ttc']
  for entry in samples:
   mode=entry['mode'];folder=ROOT/split/mode;meta=json.loads((folder/'manifest.json').read_text());tiles=[]
   times=json.loads((folder/'da3/timing.json').read_text());combined=[a+r['temporal']['runtime_s'] for a,r in zip(times,entry['rows'])][1:];summary.setdefault('offline_DA3_plus_LK_compute_s',{})[split+'_'+mode]={f'p{q}':float(np.percentile(combined,q)) for q in (50,95,99)};summary.setdefault('DA3_predict_wall_s',{})[split+'_'+mode]={f'p{q}':float(np.percentile(times[1:],q)) for q in (50,95,99)}
   if split not in ('test','analogue'):continue
   writer=cv2.VideoWriter(str(out/(split+'_'+mode+'.avi')),cv2.VideoWriter_fourcc(*'MJPG'),meta['fps_target'],(640,360))
   for f,r in zip(meta['frames'],entry['rows']):
    rgb=cv2.imread(str(folder/f['RGB']));flow=cv2.resize(rgb,(320,180));t=r['temporal']
    for p,v in zip(t['points'],t['vectors']):cv2.arrowedLine(flow,tuple(np.int32(p)),tuple(np.int32(np.array(p)+np.array(v)*5)),(0,255,0),1,tipLength=.2)
    def depth(path):
     d=np.load(path);im=cv2.applyColorMap(np.uint8(np.clip(np.nan_to_num(d)/6,0,1)*255),cv2.COLORMAP_TURBO);return cv2.resize(im,(320,180))
    panels=[cv2.resize(rgb,(320,180)),flow,depth(folder/f['GT']),depth(folder/'da3'/(f['id']+'.npy'))]
    for im,title in zip(panels,['RGB','flow x5','GT Z 0..6m','DA3 Z 0..6m']):
     cv2.rectangle(im,(106,36),(213,153),(0,255,255),1);cv2.putText(im,title,(3,17),0,.45,(255,255,255),1)
    image=np.vstack((np.hstack(panels[:2]),np.hstack(panels[2:])));text=f"{mode} {r['state']} TTC={t['ttc_s'] if t['valid'] else 'UNKNOWN'}"
    cv2.putText(image,text[:85],(3,350),0,.4,(255,255,255),1);writer.write(image)
    if f['id']=='0010':cv2.imwrite(str(out/(split+'_'+mode+'.png')),image)
   writer.release()
 dump(out/'summary.json',summary);print(json.dumps(summary['splits'].get('test',{}),indent=2)[:3000])
if __name__=='__main__':run()
