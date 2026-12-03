"""Scientific plots from saved evaluations; no inference or control."""
import json
import numpy as np
from .study import ROOT

def run():
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 s=json.loads((ROOT/'analysis/summary.json').read_text());t=s['selection']['threshold']
 data=json.loads((ROOT/f'test_evaluation_{t:g}.json').read_text());fig,axs=plt.subplots(2,2,figsize=(13,9),layout='constrained')
 for method in ('lk','farneback'):
  rows=[r for e in data if e['method']==method and e['variant']=='da3_ttc' for r in e['rows']]
  pairs=[r for r in rows if r['ttc_GT_s'] is not None and r['temporal']['valid']]
  axs[0,0].scatter([r['ttc_GT_s'] for r in pairs],[r['temporal']['ttc_s'] for r in pairs],label=f'{method}: {len(pairs)} valid GT pairs')
  vals=s['splits']['test'][method+'_da3_ttc'];modes=list(vals['by_mode']);xs=np.arange(len(modes))
  axs[0,1].plot(xs,[vals['by_mode'][m]['unknown']/18 for m in modes],'o-',label=method)
  qs=vals['temporal_runtime_s'];axs[1,0].plot([50,95,99],[qs['p'+str(q)]*1000 for q in (50,95,99)],'o-',label=method)
 axs[0,0].plot([0,12],[0,12],'k--');axs[0,0].set(xlabel='Reference plane TTC (SIM s)',ylabel='RGB estimate TTC (SIM s)',title='Valid pairs only; most frames are UNKNOWN');axs[0,0].legend()
 axs[0,1].set(xticks=xs,xticklabels=modes,ylabel='TTC UNKNOWN fraction',title='Observability is not calibrated safety confidence');axs[0,1].tick_params(axis='x',rotation=45);axs[0,1].legend()
 axs[1,0].set(xlabel='Percentile',ylabel='CPU flow + fit wall ms',title='Offline compute, not live frame age');axs[1,0].legend()
 variants=['da3','da3_flow','da3_ttc','da3_flow_ttc'];axs[1,1].bar(variants,[s['splits']['test']['lk_'+v]['false_stops'] for v in variants]);axs[1,1].set(ylabel='False-stop frames',title='Actual LK fusion/controller replay')
 fig.savefig(ROOT/'analysis/results.png',dpi=140);plt.close(fig)
if __name__=='__main__':run()
