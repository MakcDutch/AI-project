"""Validate saved accuracy evidence and export comparison tables/plots; no flight."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_csv(path,rows):
    with Path(path).open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)


def report(args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    corpus,output=Path(args.corpus),Path(args.output)
    output.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((corpus/'manifest.json').read_text())
    models={s:json.loads((Path(getattr(args,s))/'analysis.json').read_text()) for s in ('da3','metric3d')}
    ids=[f['id'] for f in manifest['frames']]
    if len(ids)!=96 or len(set(ids))!=96: raise ValueError('expected 96 distinct captured poses')
    validation=dict(frames=96,models={},corpus_manifest_sha256=digest(corpus/'manifest.json'),
        maximum_pair_delta_s=max(f['pair_delta_s'] for f in manifest['frames']),
        no_new_flight=True,qualification_report=False,artifact_sha256={})
    if validation['maximum_pair_delta_s']>.0041:raise ValueError('unsynchronized stationary corpus')
    for frame in manifest['frames']:
        rgb=cv2.imread(str(corpus/frame['rgb_path']))
        gt=np.load(corpus/frame['reference_path'])
        if rgb.shape!=(360,640,3) or gt.shape!=(360,640):raise ValueError('invalid frame shape')
        for path in (frame['rgb_path'],frame['reference_path'],frame['native_reference_path']):
            validation['artifact_sha256'][str(corpus/path)]=digest(corpus/path)
    appearance_groups={}
    for frame in manifest['frames']:
        appearance_groups.setdefault(digest(corpus/frame['rgb_path']),[]).append(frame)
    validation['identical_RGB_with_different_distances']=[]
    for sha,group in appearance_groups.items():
        distances=sorted({f['wall_axial_distance_m'] for f in group})
        if len(distances)>1:
            validation['identical_RGB_with_different_distances'].append(dict(
                rgb_png_sha256=sha,frames=[f['id'] for f in group],wall_distances_m=distances,
                reference_medians_m=[float(np.nanmedian(np.load(corpus/f['reference_path']))) for f in group],
                explanation='Identical RGB and K cannot uniquely determine these different metric depths from a single image.'))
    tables=[];bins=[];frame_rows=[]
    for source,data in models.items():
        if [f['id'] for f in data['frames']]!=ids:raise ValueError('model corpus IDs/order differ')
        for f in data['frames']:
            path=Path(getattr(args,source))/f['prediction_path'];p=np.load(path)
            if p.shape!=(360,640) or not np.isfinite(p).all() or not (p>0).all():
                raise ValueError('invalid actual prediction: '+str(path))
            validation['artifact_sha256'][str(path)]=digest(path)
            m=f['metrics']['all'];near=f['metrics']['near_obstacle'];roi=f['metrics']['near_controller_roi']
            frame_rows.append(dict(model=source,frame=f['id'],scene=f['scene'],height_m=f['height_m'],yaw_rad=f['yaw_rad'],
                wall_axial_distance_m=f['wall_axial_distance_m'],inference_s=f['inference_s'],
                RMSE_m=m['RMSE_m'],AbsRel=m['AbsRel'],signed_bias_m=m['signed_bias_m'],
                near_overestimate_gt_050m_fraction=near.get('overestimate_gt_050m_fraction'),
                near_maximum_overestimate_m=near.get('maximum_overestimate_m'),
                near_roi_maximum_overestimate_m=roi.get('maximum_overestimate_m'),
                static_false_free_18m=f['metrics']['static_sector_diagnostic']['1.8m']['false_free_frame'],
                static_false_free_215m=f['metrics']['static_sector_diagnostic']['2.15m']['false_free_frame']))
        # Remove unused stacked-sector fields produced by older analysis code.
        for group in data['groups'].values():group['metrics'].pop('static_sector_diagnostic',None)
        validation['models'][source]=dict(predictions=len(data['frames']),identity=data['identity'],latency=data['latency'],groups=data['groups'])
        legacy=dict(pixels=0,absolute_relative_error_sum=0.,squared_error_sum=0.,signed_error_sum=0.)
        legacy_available=True
        for f in data['frames']:
            pred=np.load(Path(getattr(args,source))/f['prediction_path'])
            path=corpus/f['reference_path'];legacy_path=path.with_name(path.stem+'_legacy.npy')
            if not legacy_path.is_file():
                legacy_available=False;break
            gt=np.load(legacy_path)
            valid=np.isfinite(pred)&np.isfinite(gt)&(pred>0)&(gt>0)
            e=pred[valid].astype('f8')-gt[valid];g=gt[valid]
            legacy['pixels']+=int(valid.sum())
            legacy['absolute_relative_error_sum']+=float(np.sum(abs(e)/g))
            legacy['squared_error_sum']+=float(np.sum(e**2))
            legacy['signed_error_sum']+=float(np.sum(e))
        n=legacy['pixels']
        validation['models'][source]['legacy_registration_metrics']=(dict(
            AbsRel=legacy['absolute_relative_error_sum']/n,RMSE_m=float(np.sqrt(legacy['squared_error_sum']/n)),
            signed_bias_m=legacy['signed_error_sum']/n) if legacy_available and n else None)
        for key,group in data['groups'].items():
            m=group['metrics']['all'];near=group['metrics']['near_obstacle']
            tables.append(dict(model=source,group=key,frames=group['frames'],RMSE_m=m['RMSE_m'],AbsRel=m['AbsRel'],
                signed_bias_m=m['signed_bias_m'],signed_p05_m=m['signed_error_percentiles_m']['p05'],
                signed_p50_m=m['signed_error_percentiles_m']['p50'],signed_p95_m=m['signed_error_percentiles_m']['p95'],
                absolute_p95_m=m['absolute_error_percentiles_m']['p95'],
                near_overestimate_gt_050m_fraction=near.get('overestimate_gt_050m_fraction'),
                near_signed_p95_m=near.get('signed_error_percentiles_m',{}).get('p95'),
                static_false_free_frames_18m=group['static_sector_diagnostic']['1.8m']['false_free_frames'],
                static_false_free_frames_215m=group['static_sector_diagnostic']['2.15m']['false_free_frames']))
        for label,m in data['groups']['all']['metrics']['bins'].items():
            bins.append(dict(model=source,distance_bin=label,valid_pixels=m['valid_pixels'],
                RMSE_m=m.get('RMSE_m'),AbsRel=m.get('AbsRel'),signed_bias_m=m.get('signed_bias_m'),
                signed_p95_m=m.get('signed_error_percentiles_m',{}).get('p95'),
                overestimate_gt_050m_fraction=m.get('overestimate_gt_050m_fraction')))
    validation['analytic_Z_max_native_RMSE_m']=max(f['native_gt_vs_analytic_Z']['RMSE_m'] for f in manifest['frames'] if f['scene']=='flat')
    legacy_checks=[f['native_gt_vs_analytic_Z_legacy_pixel_origin']['RMSE_m'] for f in manifest['frames'] if 'native_gt_vs_analytic_Z_legacy_pixel_origin' in f]
    validation['analytic_Z_max_legacy_pixel_origin_RMSE_m']=max(legacy_checks,default=None)
    # Historical flights are evidence to preserve, not experiments rerun here.
    project=Path(__file__).resolve().parents[2]
    old=project/'docs/software/evidence/rgb_ai_2026-12-02/summary.json'
    if old.is_file():
        baseline=json.loads(old.read_text())
        validation['historical_GT_artifacts_unchanged']={}
        for scenario,row in baseline['gt_flights'].items():
            for suffix,expected in row['artifact_hashes'].items():
                path=project/f'outputs/simulation/rgb_verification/gt_{scenario}/{scenario}{suffix}'
                matched=path.is_file() and digest(path)==expected
                validation['historical_GT_artifacts_unchanged'][scenario+suffix]=matched
                if not matched:raise ValueError('historical GT artifact missing/changed: '+str(path))
    write_csv(output/'comparison.csv',tables);write_csv(output/'distance_bins.csv',bins);write_csv(output/'frames.csv',frame_rows)
    (output/'summary.json').write_text(json.dumps(validation,indent=2,allow_nan=False))
    fig,axs=plt.subplots(2,2,figsize=(12,9),layout='constrained')
    scenes=['flat','textured','clutter'];x=np.arange(3)
    for i,(source,data) in enumerate(models.items()):
        axs[0,0].bar(x+(i-.5)*.35,[data['groups']['scene:'+s]['metrics']['all']['AbsRel'] for s in scenes],.35,label=source)
        by=data['groups']['all']['metrics']['bins'];xs=[];bias=[];p95=[];over=[]
        for label,m in by.items():
            if m['valid_pixels']:
                lo,hi=map(float,label[:-1].split('..'));xs.append((lo+hi)/2)
                bias.append(m['signed_bias_m']);p95.append(m['signed_error_percentiles_m']['p95'])
                over.append(100*m['overestimate_gt_050m_fraction'])
        axs[0,1].plot(xs,bias,'o-',label=source)
        axs[1,0].plot(xs,p95,'o-',label=source)
        axs[1,1].plot(xs,over,'o-',label=source)
    axs[0,0].set(xticks=x,xticklabels=scenes,ylabel='AbsRel',title='All heights/distances/views; no fitted scale')
    axs[0,1].set(ylabel='Signed bias (m)',title='Prediction − GT; positive is overestimation')
    axs[1,0].set(ylabel='P95 signed error (m)',title='Upper error tail by actual GT depth')
    axs[1,1].set(ylabel='Pixels overestimating >0.5 m (%)',title='Conditional frequency within each GT bin')
    for ax in axs.flat:
        ax.legend();ax.grid(alpha=.2)
    for ax in (axs[0,1],axs[1,0],axs[1,1]):ax.set(xlabel='GT optical-Z bin midpoint (m)',xlim=(0,10))
    fig.savefig(output/'comparison.png',dpi=150);plt.close(fig)
    examples=['flat_h1.5_d8_v0','textured_h0.248_d1.2_v0','textured_h1.5_d1.2_v1']
    fig,axs=plt.subplots(3,4,figsize=(16,8),layout='constrained')
    for row,name in enumerate(examples):
        frame=next(f for f in manifest['frames'] if f['id']==name)
        rgb=cv2.cvtColor(cv2.imread(str(corpus/frame['rgb_path'])),cv2.COLOR_BGR2RGB)
        gt=np.load(corpus/frame['reference_path']);images=[rgb,gt]
        for source in models:images.append(np.load(Path(getattr(args,source))/(name+'.npy')))
        for col,im in enumerate(images):
            ax=axs[row,col]
            if col==0:ax.imshow(im);ax.set_title(name,fontsize=9)
            else:
                ax.imshow(im,cmap='turbo',vmin=0,vmax=10)
                ax.set_title(['','GT','DA3','Metric3D'][col]+f'; max={np.nanmax(im):.2f} m')
            ax.add_patch(Rectangle((0,72),640,234,fill=False,edgecolor='white',linestyle='--',linewidth=.7))
            ax.set_axis_off()
    fig.suptitle('Actual stationary renders; common depth color range 0–10 m (display clipped only); dashed = controller ROI')
    fig.savefig(output/'examples.png',dpi=150);plt.close(fig)
    print('Validated 96 synchronized frames and 192 actual predictions; no qualification or flight.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('corpus','da3','metric3d','output'):p.add_argument('--'+name,required=True)
    report(p.parse_args())
