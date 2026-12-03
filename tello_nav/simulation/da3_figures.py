"""Scientific plots from saved DA3 experiments; no inference or commands."""
import json
from pathlib import Path

import cv2
import numpy as np

from .da3_study import ROOT,summarize


def run():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=ROOT/'figures';out.mkdir(exist_ok=True)
    summary=json.loads((ROOT/'analysis/summary.json').read_text())
    grid=json.loads((ROOT/'development_grid/report.json').read_text())['configs']
    grid.update(json.loads((ROOT/'development_confirmed/report.json').read_text())['configs'])
    grid.update(json.loads((ROOT/'development252/report.json').read_text())['configs'])
    names=['baseline','array504','fast252','fast336','fast392','fast504','fast672','fast504fp16','fast504fp32','fast504sky']
    names=[n for n in names if grid[n]['status']=='measured']
    values=[summarize(grid[n]['rows']) for n in names];x=np.arange(len(names))
    fig,axs=plt.subplots(2,2,figsize=(14,9),layout='constrained')
    for ax,key,label in [(axs[0,0],'AbsRel','Development AbsRel'),(axs[0,1],'RMSE_m','Development RMSE (m)'),(axs[1,0],'near_ROI_over_050m','Near-ROI overestimation >0.5m (fraction)')]:
        ax.bar(x,[v[key] for v in values]);ax.set(ylabel=label,xticks=x,xticklabels=names);ax.tick_params(axis='x',rotation=45)
    axs[1,1].plot(x,[v['latency_percentiles_s']['p95']*1000 for v in values],'o-');axs[1,1].axhline(150,color='r',ls='--')
    axs[1,1].set(xticks=x,xticklabels=names,ylabel='P95 predict-call wall time (ms)');axs[1,1].tick_params(axis='x',rotation=45)
    fig.suptitle('Development screening; not held-out results or flight qualification')
    fig.savefig(out/'configuration_tradeoffs.png',dpi=150);plt.close(fig)
    labels=list(summary['test']);fig,axs=plt.subplots(2,2,figsize=(11,8),layout='constrained')
    for ax,key,title in [(axs[0,0],'AbsRel','Held-out AbsRel'),(axs[0,1],'RMSE_m','Held-out RMSE (m)'),(axs[1,0],'near_ROI_over_050m','Near-ROI overestimation >0.5m (fraction)')]:
        ax.bar(labels,[summary['test'][n]['summary'][key] for n in labels]);ax.set_title(title)
    a=np.arange(len(labels));axs[1,1].bar(a-.18,[summary['test'][n]['navigation']['forward_when_GT_unknown'] for n in labels],.36,label='NN FORWARD while GT unknown inhibits')
    axs[1,1].bar(a+.18,[summary['test'][n]['navigation']['false_stop_disagreement'] for n in labels],.36,label='NN stop / GT FORWARD')
    axs[1,1].set(xticks=a,xticklabels=labels,title='Actual controller replay; no confirmed center misses here')
    axs[1,1].legend(fontsize=8);fig.suptitle('Locked once-only test: 2 new environments / 48 frames; no reselection')
    fig.savefig(out/'heldout.png',dpi=150);plt.close(fig)
    live=summary['live'];chosen=summary['selection']['config'];fig,axs=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    for ax,field,title in [(axs[0,0],'model_GPU_elapsed_s','CUDA event forward interval'),(axs[0,1],'inference_wall_s','Full provider predict wall time'),(axs[1,0],'receipt_to_completion_s','Original native receipt → completion'),(axs[1,1],'receipt_to_decision_s','Original native receipt → controller decision')]:
        data=[[r[field]*1000 for run in live['runs'] if run['config']==name for r in run['rows'][2:]] for name in ['baseline',chosen]]
        ax.boxplot(data,tick_labels=['baseline',chosen],showfliers=True);ax.set(ylabel='ms',title=title)
        if field.startswith('receipt'):ax.axhline(150,color='r',ls='--',label='unchanged 150ms receipt-completion ceiling');ax.legend(fontsize=8)
    fig.suptitle('Measured stationary live pipeline: 30 SIM FPS, target 0.25×; no GUI / recording load')
    fig.savefig(out/'live_timing.png',dpi=150);plt.close(fig)
    # Every static and actual stateful false-clear case gets individual evidence.
    cases=out/'historical_cases';cases.mkdir(exist_ok=True)
    combined={f['id']:f for f in summary['historical_static_false_safe_cases']+summary['historical_actual_false_safe_cases']}
    for f in combined.values():
        rgb=cv2.cvtColor(cv2.imread(f['RGB']),cv2.COLOR_BGR2RGB);gt=np.load(f['reference']);p=np.load(f['prediction'])
        fig,axs=plt.subplots(2,2,figsize=(10,6),layout='constrained')
        for ax,image,title in zip(axs.flat,[rgb,gt,p,p-gt],['Actual RGB','GT optical Z (0–10m)','Original DA3 (0–10m)','DA3 − GT (±2m)']):
            if title=='Actual RGB':ax.imshow(image)
            else:ax.imshow(image,cmap='coolwarm' if title.startswith('DA3 −') else 'turbo',vmin=-2 if title.startswith('DA3 −') else 0,vmax=2 if title.startswith('DA3 −') else 10)
            ax.set_title(title);ax.set_axis_off()
        actual=f['actual_controller_record'];center=actual['sectors']['center'];gcenter=actual['GT_sectors']['center']
        fig.suptitle(f"{f['id']}\nActual replay: {actual['predicted_state']} / GT {actual['GT_state']}; center min {center['minimum_m']:.2f} / GT {gcenter['minimum_m']:.2f}m")
        fig.savefig(cases/(f['id']+'.png'),dpi=120);plt.close(fig)
    test=json.loads((ROOT/'final_test/report.json').read_text());base={f['id']:f for f in test['configs']['baseline']['rows']};candidate=test['configs'][chosen]['rows']
    fig,axs=plt.subplots(2,3,figsize=(14,8),layout='constrained')
    for col,(axis,label) in enumerate([('wall_axial_distance_m','Nominal wall distance (m)'),('height_m','Camera height (m)'),('yaw_rad','Yaw (rad)')]):
        for name,record in test['configs'].items():
            xs=sorted({r[axis] for r in record['rows']})
            vals=[summarize([r for r in record['rows'] if r[axis]==v]) for v in xs]
            for row,key in enumerate(('AbsRel','near_ROI_over_050m')):
                axs[row,col].plot(xs,[v[key] for v in vals],'o-',label=name)
                axs[row,col].set(xlabel=label,ylabel='AbsRel' if row==0 else 'Near-ROI error >0.5m (fraction)')
                axs[row,col].legend(fontsize=8)
    fig.suptitle('Held-out conditional errors; nominal wall distance is not every pixel’s GT depth')
    fig.savefig(out/'heldout_conditions.png',dpi=150);plt.close(fig)
    ordered=sorted(candidate,key=lambda r:r['metrics']['all']['AbsRel']-base[r['id']]['metrics']['all']['AbsRel'])
    selected=[ordered[0],ordered[-1]];fig,axs=plt.subplots(2,5,figsize=(16,6),layout='constrained')
    for row,f in enumerate(selected):
        rgb=cv2.cvtColor(cv2.imread(str(Path(test['corpus'])/f['rgb_path'])),cv2.COLOR_BGR2RGB);g=np.load(Path(test['corpus'])/f['reference_path'])
        a=np.load(ROOT/'final_test/baseline'/(f['id']+'.npy'));b=np.load(ROOT/'final_test'/chosen/(f['id']+'.npy'))
        for col,(image,title) in enumerate(zip([rgb,g,a,b,b-g],[f['id'],'GT','Original504',chosen,chosen+' − GT'])):
            ax=axs[row,col]
            if col==0:ax.imshow(image)
            else:ax.imshow(image,cmap='coolwarm' if col==4 else 'turbo',vmin=-2 if col==4 else 0,vmax=2 if col==4 else 10)
            ax.set_title(title,fontsize=8);ax.set_axis_off()
    fig.suptitle('Held-out best improvement and worst regression (post-test diagnostic only); depth 0–10m, errors ±2m')
    fig.savefig(out/'heldout_examples.png',dpi=150);plt.close(fig)
    seq=json.loads((ROOT/'approach_predictions/report.json').read_text());fig,axs=plt.subplots(2,2,figsize=(13,8),layout='constrained')
    for col,scene in enumerate(sorted({r['scene'] for r in seq['configs']['baseline']['rows']})):
        for name,color in [('baseline','tab:blue'),(chosen,'tab:orange')]:
            rows=sorted([r for r in seq['configs'][name]['rows'] if r['scene']==scene],key=lambda r:r['rgb_timestamp_s']);start=rows[0]['rgb_timestamp_s']
            times=[r['rgb_timestamp_s']-start for r in rows]
            axs[0,col].plot(times,[r['metrics']['sector_statistics']['prediction']['center']['distance_m'] for r in rows],'o-',label=name,color=color)
            if name=='baseline':axs[0,col].plot(times,[r['metrics']['sector_statistics']['reference']['center']['distance_m'] for r in rows],'k--',label='GT')
        axs[0,col].axhline(1.8,color='r',ls=':');axs[0,col].set(title=scene,ylabel='Center P10 optical Z (m)',xlabel='Original SIM seconds since first capture');axs[0,col].legend()
        vals=summary['temporal_minimum']['scenarios'][scene]
        axs[1,col].plot([r['current_capture']-vals[0]['current_capture'] for r in vals],[1000*r['counterfactual_receipt_age_wall_s'] for r in vals],'o-');axs[1,col].axhline(150,color='r',ls='--')
        axs[1,col].set(ylabel='Recent-minimum oldest-contributor age (ms WALL)',xlabel='SIM seconds',title='Counterfactual filter rejected by freshness')
    fig.suptitle('Stepwise camera approaches only; no aircraft motion / no controller-driven flight')
    fig.savefig(out/'temporal.png',dpi=150);plt.close(fig)
    print('Saved configuration, held-out, timing, temporal and every historical failure-case figure.')


if __name__=='__main__':run()
