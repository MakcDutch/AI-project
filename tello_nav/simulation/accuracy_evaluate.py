"""Reproducible offline inference and signed-error analysis of a captured corpus.

Reports are deliberately NOT navigation qualification reports. No GT is supplied
to a model, and no scale/shift is fitted. Model wrappers remain authoritative.
"""
import argparse
import json
from pathlib import Path
import resource
import time

import cv2
import numpy as np

from tello_nav.replay.video import Frame
from .accuracy import evaluate, error_statistics, DISTANCE_BINS
from .depth_provider import model_backend, model_identity


def analyze(corpus, output):
    data=json.loads((output/'predictions.json').read_text())
    frames=data['frames']
    # Recompute from saved predictions/references: supports auditing a corrected
    # registration without rerunning or changing any model prediction.
    for row in frames:
        row['metrics']=evaluate(np.load(output/row['prediction_path']),
                                np.load(corpus/row['reference_path']))
    summary=dict(schema='offline_accuracy_analysis_v1',qualification_report=False,
        no_gt_scale_fit=True,source=data['source'],identity=data['identity'],frames=frames,groups={})
    keys=['all']+sorted({f"scene:{f['scene']}" for f in frames})+[
        f'height:{h:g}' for h in sorted({f['height_m'] for f in frames})]+[
        f'yaw:{v:g}' for v in sorted({f['yaw_rad'] for f in frames})]+[
        f'distance:{v:g}' for v in sorted({f['wall_axial_distance_m'] for f in frames})]+[
        f'scene_height:{s}:{h:g}' for s in sorted({f['scene'] for f in frames})
        for h in sorted({f['height_m'] for f in frames})]
    for key in keys:
        print('Analyzing full-resolution group:',key,flush=True)
        selected=[f for f in frames if key=='all' or
            key==f"scene:{f['scene']}" or key==f"height:{f['height_m']:g}" or
            key==f"yaw:{f['yaw_rad']:g}" or key==f"distance:{f['wall_axial_distance_m']:g}" or
            key==f"scene_height:{f['scene']}:{f['height_m']:g}"]
        p=np.concatenate([np.load(output/f['prediction_path']) for f in selected])
        g=np.concatenate([np.load(corpus/f['reference_path']) for f in selected])
        # Rows retain original image boundaries, so ROI selection must be per image.
        # Population statistics only; a stacked corpus has no sector state.
        # Avoid redundant sector analysis / synthetic ROI over stacked images.
        overall=dict(all=error_statistics(p,g),near_obstacle=error_statistics(p,g,g<=1.8),
            bins={f'{lo:g}..{hi:g}m':error_statistics(p,g,(g>lo)&(g<=hi))
                  for lo,hi in zip(DISTANCE_BINS[:-1],DISTANCE_BINS[1:])})
        roi_p=np.concatenate([np.load(output/f['prediction_path'])[72:306] for f in selected])
        roi_g=np.concatenate([np.load(corpus/f['reference_path'])[72:306] for f in selected])
        overall['controller_roi']=error_statistics(roi_p,roi_g)
        overall['near_controller_roi']=error_statistics(roi_p,roi_g,roi_g<=1.8)
        summary['groups'][key]=dict(frames=len(selected),metrics=overall)
        summary['groups'][key]['inference_mean_s']=float(np.mean([f['inference_s'] for f in selected]))
        summary['groups'][key]['static_sector_diagnostic']={
            threshold:dict(false_free_frames=sum(f['metrics']['static_sector_diagnostic'][threshold]['false_free_frame'] for f in selected),
                false_stop_frames=sum(f['metrics']['static_sector_diagnostic'][threshold]['false_stop_frame'] for f in selected),
                frames_with_unknown_prediction_sector=sum(bool(f['metrics']['static_sector_diagnostic'][threshold]['unknown_prediction_sectors']) for f in selected),
                frames_with_false_clear_sector=sum(bool(f['metrics']['static_sector_diagnostic'][threshold]['false_clear_sectors']) for f in selected))
            for threshold in ('1.8m','2.15m')}
    summary['latency']=dict(mean_s=float(np.mean([f['inference_s'] for f in frames])),
        p95_s=float(np.percentile([f['inference_s'] for f in frames],95)),
        note='offline sequential inference, not live effective FPS or end-to-end capture age')
    plot_diagnostics(corpus,output,summary)
    (output/'analysis.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    print(json.dumps(dict(source=data['source'],latency=summary['latency'],
        groups={k:v['metrics']['all'] for k,v in summary['groups'].items()}),indent=2),flush=True)


def plot_diagnostics(corpus,output,data):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    frames=data['frames']
    # Deterministic spatial subsampling for visualization ONLY. Metrics above use all pixels.
    p=np.concatenate([np.load(output/f['prediction_path'])[::8,::8].ravel() for f in frames])
    g=np.concatenate([np.load(corpus/f['reference_path'])[::8,::8].ravel() for f in frames])
    valid=np.isfinite(p)&np.isfinite(g)&(p>0)&(g>0)
    p,g=p[valid],g[valid]
    fig,axs=plt.subplots(2,2,figsize=(12,9),layout='constrained')
    im=axs[0,0].hexbin(g,p,gridsize=90,bins='log',mincnt=1,cmap='viridis')
    axs[0,0].plot([0,20],[0,20],'r--',lw=1);axs[0,0].set(xlim=(0,12),ylim=(0,12),xlabel='GT optical Z (m)',ylabel='Prediction (m)',title=f'Predicted vs GT; {np.sum(p>12)} sampled predictions >12 m off-scale')
    fig.colorbar(im,ax=axs[0,0],label='Subsampled pixel count')
    errors=p-g;upper=max(100.,float(np.max(errors))+1)
    lower=min(-12.,float(np.min(errors))-1)
    negative=(-np.geomspace(12.1,abs(lower),30)[::-1]) if lower<-12.1 else np.array([])
    axs[0,1].hist(errors,bins=np.r_[negative,np.linspace(-12,12,121),np.geomspace(12.1,upper,40)],density=True)
    axs[0,1].axvline(0,color='r');axs[0,1].set(xlabel='Prediction − GT (m); positive = overestimate',ylabel='Density',title='Signed error distribution (symlog includes far tail)',xscale='symlog')
    axs[1,0].hist(errors[g<=1.8],bins=np.r_[np.linspace(-2,3,101),np.geomspace(3.1,upper,40)],density=True)
    axs[1,0].axvline(.25,color='r',label='+0.25 m');axs[1,0].legend()
    axs[1,0].set(xlabel='Signed error where GT ≤ 1.8 m',ylabel='Density',title='Near-obstacle errors (symlog includes far tail)',xscale='symlog')
    for scene in sorted({f['scene'] for f in frames}):
        subset=[f for f in frames if f['scene']==scene]
        xs=sorted({f['wall_axial_distance_m'] for f in subset})
        ys=[np.mean([f['metrics']['all']['AbsRel'] for f in subset if f['wall_axial_distance_m']==x]) for x in xs]
        axs[1,1].plot(xs,ys,'o-',label=scene)
    axs[1,1].legend();axs[1,1].set(xlabel='Nominal wall axial distance (m)',ylabel='Mean frame AbsRel',title='Distance sweep (all visible surfaces)')
    fig.suptitle(data['source']+' — unscaled stationary rendered corpus; no flight')
    fig.savefig(output/'diagnostics.png',dpi=150);plt.close(fig)


def run(args):
    corpus,output=Path(args.corpus).resolve(),Path(args.output).resolve()
    if args.plots_only:
        plot_diagnostics(corpus,output,json.loads((output/'analysis.json').read_text()));return
    if args.analyze_only:
        analyze(corpus,output);return
    output.mkdir(parents=True,exist_ok=False)
    manifest=json.loads((corpus/'manifest.json').read_text())
    backend=model_backend(args.source,corpus/'camera.json',args.device,args.allow_model_download,args.precision)
    result=dict(source=args.source,identity=model_identity(args.source,backend),frames=[])
    # Explicit first-frame warmup, excluded from latency figures.
    first=manifest['frames'][0]
    rgb=cv2.cvtColor(cv2.imread(str(corpus/first['rgb_path'])),cv2.COLOR_BGR2RGB)
    backend.predict(Frame(0,first['rgb_timestamp_s'],rgb,'stationary_corpus'))
    import torch
    if torch.cuda.is_available():torch.cuda.reset_peak_memory_stats()
    for i,entry in enumerate(manifest['frames']):
        rgb=cv2.cvtColor(cv2.imread(str(corpus/entry['rgb_path'])),cv2.COLOR_BGR2RGB)
        start=time.monotonic()
        pred=backend.predict(Frame(i,entry['rgb_timestamp_s'],rgb,'stationary_corpus'))
        elapsed=time.monotonic()-start
        if pred.shape!=rgb.shape[:2]: raise ValueError('model output shape differs from RGB')
        prediction_path=entry['id']+'.npy';np.save(output/prediction_path,pred)
        row=dict(entry,prediction_path=prediction_path,inference_s=elapsed,
                 metrics=evaluate(pred,np.load(corpus/entry['reference_path'])))
        result['frames'].append(row)
        result['resources']=dict(process_peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
            torch_cuda_peak_allocated_mib=torch.cuda.max_memory_allocated()/1024**2 if torch.cuda.is_available() else None,
            torch_cuda_peak_reserved_mib=torch.cuda.max_memory_reserved()/1024**2 if torch.cuda.is_available() else None)
        (output/'predictions.json').write_text(json.dumps(result,indent=2,allow_nan=False))
        print(args.source,entry['id'],'AbsRel',round(row['metrics']['all']['AbsRel'],3),flush=True)
    del backend
    if not args.inference_only:analyze(corpus,output)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corpus',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--source',choices=['da3','metric3d'],default='da3')
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--precision',choices=['native','fp16'],default='native')
    parser.add_argument('--allow-model-download',action='store_true')
    parser.add_argument('--analyze-only',action='store_true')
    parser.add_argument('--plots-only',action='store_true')
    parser.add_argument('--inference-only',action='store_true',help='save predictions/measurements; run --analyze-only later')
    run(parser.parse_args())
