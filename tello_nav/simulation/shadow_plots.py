"""Postprocess read-only shadow records; no controller or command construction."""
import argparse,json
from pathlib import Path
import numpy as np

def plot(source,output):
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 rows=[json.loads(line) for line in Path(source).read_text().splitlines() if line.strip()]
 rs=[r for r in rows if r.get('status')=='fresh'];fig,axes=plt.subplots(3,2,figsize=(13,10),layout='constrained')
 if not rs:
  for ax in axes.flat:ax.text(.1,.5,'No fresh shadow data; unavailable is not success')
 else:
  t=[r['RGB_timestamp_SIM'] for r in rs]
  def center(r,key):
   s=r.get(key,{}).get('center',{});return s.get('distance_m',np.nan)
  axes[0,0].plot(t,[center(r,'sectors') for r in rs],label='DA3 shadow P10')
  axes[0,0].plot(t,[center(r,'reference_sectors') for r in rs],label='Paired RGB-FOV GT P10');axes[0,0].legend();axes[0,0].set_ylabel('Optical Z m')
  states=['STOP','BRAKE','FORWARD','AVOID_LEFT','AVOID_RIGHT'];ix=lambda x:states.index(x) if x in states else np.nan
  axes[0,1].step(t,[ix(r.get('shadow_state')) for r in rs],label='Hypothetical DA3')
  axes[0,1].step(t,[ix(r.get('reference_state')) for r in rs],label='Hypothetical paired GT')
  axes[0,1].set_yticks(range(len(states)),states);axes[0,1].legend()
  axes[1,0].plot(t,[r['inference_s']*1000 for r in rs],label='Inference')
  axes[1,0].plot(t,[r['age_wall_s']*1000 for r in rs],label='Receipt age');axes[1,0].axhline(150,color='r',ls='--');axes[1,0].set_ylabel('WALL ms');axes[1,0].legend()
  active=[(r,r.get('active_observation')) for r in rs if r.get('active_observation')]
  if active:
   at=[a['simulation_time_s'] for r,a in active];axes[1,1].plot(at,[a['actual_speed_m_s'] for r,a in active],label='PX4 speed m/s');axes[1,1].plot(at,[a['wall_clearance_m'] for r,a in active],label='Body wall clearance m');axes[1,1].legend()
   axes[2,0].step(at,[ix(a['controller_state']) for r,a in active],label='ACTUAL GT active, own timestamps');axes[2,0].set_yticks(range(len(states)),states);axes[2,0].legend()
  else:
   axes[1,1].text(.05,.5,'No active flight telemetry (stationary/no flight)')
   axes[2,0].text(.05,.5,'Active flight not started; no executed commands')
  axes[2,1].step(t,[int(r.get('forward_vs_reference_stop',False)) for r in rs],label='Shadow forward / paired GT stop (history differs)');axes[2,1].legend(fontsize=8)
 for ax in axes.flat:ax.set_xlabel('Original simulation seconds (separate traces retain own stamps)')
 fig.suptitle('GT active / DA3 READ-ONLY SHADOW — hypothetical commands never dispatched')
 fig.savefig(output,dpi=130);plt.close(fig)
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('source');p.add_argument('--output',required=True);a=p.parse_args();plot(a.source,a.output)
