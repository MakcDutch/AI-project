"""Compare frozen scene variants and held-out stationary predictions; never flies."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from .accuracy_report import write_csv


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    root=Path(args.study);corpus=root/'corpus_v2';out=root/'report';out.mkdir(exist_ok=True)
    manifest=json.loads((corpus/'manifest.json').read_text());frames=manifest['frames']
    assert len(frames)==336 and len({f['id'] for f in frames})==336
    assert max(f['pair_delta_s'] for f in frames)<=.0041
    design=json.loads((root/'frozen_design.json').read_text())
    assert all(sha(p)==h for p,h in design['assets_and_worlds_sha256'].items())
    result=dict(schema='realism_stationary_study_v1',qualification_report=False,no_flight=True,
        frozen_design=design,frame_count=len(frames),max_pair_delta_s=max(f['pair_delta_s'] for f in frames),
        scene_capture=manifest['scenes'],models={},matched_pairs={})
    models={s:json.loads((root/(s+'_v2')/'analysis.json').read_text()) for s in ('da3','metric3d')}
    frame_tables=[];sector_tables=[];summary_tables=[]
    for s,data in models.items():
        assert [f['id'] for f in data['frames']]==[f['id'] for f in frames]
        predmeta=json.loads((root/(s+'_v2')/'predictions.json').read_text())
        result['models'][s]=dict(identity=data['identity'],latency=data['latency'],resources=predmeta.get('resources'),groups=data['groups'])
        for f in data['frames']:
            p=np.load(root/(s+'_v2')/f['prediction_path']);g=np.load(corpus/f['reference_path'])
            assert p.shape==g.shape==(360,640)
            m=f['metrics']['all'];near=f['metrics']['near_controller_roi']
            frame_tables.append(dict(model=s,frame=f['id'],scene=f['scene'],split=f['split'],lighting=f['lighting'],
                height_m=f['height_m'],yaw_rad=f['yaw_rad'],wall_distance_m=f['wall_axial_distance_m'],
                RMSE_m=m['RMSE_m'],AbsRel=m['AbsRel'],signed_bias_m=m['signed_bias_m'],
                near_ROI_overestimate_050m=near.get('overestimate_gt_050m_fraction'),
                false_safe_215=f['metrics']['static_sector_diagnostic']['2.15m']['false_free_frame'],
                false_stop_215=f['metrics']['static_sector_diagnostic']['2.15m']['false_stop_frame']))
            for sector,ps in f['metrics']['sector_statistics']['prediction'].items():
                gs=f['metrics']['sector_statistics']['reference'][sector]
                sector_tables.append(dict(model=s,frame=f['id'],sector=sector,prediction_min_m=ps['minimum_m'],
                    prediction_p10_m=ps['distance_m'],reference_min_m=gs['minimum_m'],reference_p10_m=gs['distance_m'],
                    prediction_coverage=ps['valid_coverage'],reference_coverage=gs['valid_coverage']))
        for group,row in data['groups'].items():
            m=row['metrics']['all'];near=row['metrics']['near_controller_roi'];diag=row['static_sector_diagnostic']['2.15m']
            summary_tables.append(dict(model=s,group=group,frames=row['frames'],RMSE_m=m['RMSE_m'],AbsRel=m['AbsRel'],
                signed_bias_m=m['signed_bias_m'],median_absolute_m=m['absolute_error_percentiles_m']['p50'],
                P90_absolute_m=m['absolute_error_percentiles_m']['p90'],P95_absolute_m=m['absolute_error_percentiles_m']['p95'],
                paired_coverage=m['paired_coverage'],near_ROI_overestimate_050m=near.get('overestimate_gt_050m_fraction'),
                reference_fraction_of_image=m['reference_pixels']/(row['frames']*360*640),
                paired_valid_fraction_of_image=m['valid_pixels']/(row['frames']*360*640),
                false_safe_frames_215=diag['false_free_frames'],false_stop_frames_215=diag['false_stop_frames']))
    for a,b,factor in manifest['settings']['pair_factors']:
        rows=[]
        subset_a=[f for f in frames if f['scene']==a];subset_b=[f for f in frames if f['scene']==b]
        for fa,fb in zip(subset_a,subset_b):
            assert all(fa[k]==fb[k] for k in ('height_m','yaw_rad','wall_axial_distance_m','camera_optical_origin'))
            ga=np.load(corpus/fa['reference_path']);gb=np.load(corpus/fb['reference_path'])
            valid=np.isfinite(ga)&np.isfinite(gb)
            rgb_a=cv2.imread(str(corpus/fa['rgb_path'])).astype(float);rgb_b=cv2.imread(str(corpus/fb['rgb_path'])).astype(float)
            row=dict(a=fa['id'],b=fb['id'],GT_max_abs_change_m=float(np.max(abs(ga[valid]-gb[valid]))),
                GT_valid_masks_equal=bool(np.array_equal(np.isfinite(ga),np.isfinite(gb))),RGB_RMS_change_255=float(np.sqrt(np.mean((rgb_a-rgb_b)**2))))
            for s,data in models.items():
                ma=next(f['metrics']['all'] for f in data['frames'] if f['id']==fa['id']);mb=next(f['metrics']['all'] for f in data['frames'] if f['id']==fb['id'])
                row[s+'_a_AbsRel']=ma['AbsRel'];row[s+'_b_AbsRel']=mb['AbsRel'];row[s+'_delta_AbsRel']=mb['AbsRel']-ma['AbsRel']
            rows.append(row)
        result['matched_pairs'][a+'__'+b]=dict(factor=factor,frames=len(rows),rows=rows,
            GT_max_abs_change_m=max(r['GT_max_abs_change_m'] for r in rows),
            mean_delta_AbsRel={s:float(np.mean([r[s+'_delta_AbsRel'] for r in rows])) for s in models})
    # Previously frozen 96-frame and actual GT flight artifacts must remain intact.
    old=json.loads(Path('docs/software/evidence/depth_accuracy_2026-12-02/summary.json').read_text())
    result['previous_96_integrity']=dict(files=len(old['artifact_sha256']),all_unchanged=all(sha(p)==h for p,h in old['artifact_sha256'].items()))
    assert result['previous_96_integrity']['all_unchanged']
    oldflight=json.loads(Path('docs/software/evidence/rgb_ai_2026-12-02/summary.json').read_text())
    result['previous_GT_flight_hash_checks']={scene+suffix:sha(Path(f'outputs/simulation/rgb_verification/gt_{scene}/{scene}{suffix}'))==h
        for scene,row in oldflight['gt_flights'].items() for suffix,h in row['artifact_hashes'].items()}
    assert all(result['previous_GT_flight_hash_checks'].values())
    cal=root/('calibration_final' if (root/'calibration_final/report.json').exists() else 'calibration_v1')
    result['calibration']=json.loads((cal/'report.json').read_text())
    result['live']={}
    for s in models:
        path=root/('live_'+s)/'corridor_detailed/live.json'
        if path.exists():result['live'][s]=json.loads(path.read_text())
    performance=[]
    for s,data in models.items():
        res=result['models'][s]['resources']
        performance.append(dict(model=s,mode='offline',mean_inference_s=data['latency']['mean_s'],
            P95_inference_s=data['latency']['p95_s'],effective_FPS_wall=None,P95_receipt_to_completion_s=None,
            torch_peak_allocated_mib=res['torch_cuda_peak_allocated_mib'],process_peak_RSS_mib=res['process_peak_rss_mib']))
        if s in result['live']:
            live=result['live'][s];warm=live['rows'][2:]
            row=dict(model=s,mode='live_warm_excluding_first_two',mean_inference_s=float(np.mean([r['inference_s'] for r in warm])),
                P95_inference_s=float(np.percentile([r['inference_s'] for r in warm],95)),
                effective_FPS_wall=live['effective_consumed_fps_wall'],
                P95_receipt_to_completion_s=float(np.percentile([r['receipt_to_completion_wall_s'] for r in warm],95)),
                torch_peak_allocated_mib=live['torch_cuda_peak_allocated_mib'],process_peak_RSS_mib=live['process_peak_rss_mib'])
            performance.append(row)
    result['performance']=performance
    write_csv(out/'performance.csv',performance)
    write_csv(out/'frames.csv',frame_tables);write_csv(out/'sectors.csv',sector_tables);write_csv(out/'summary.csv',summary_tables)
    (out/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    fig,axs=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    for i in range(3):
        ax=axs.flat[i];ax.imshow(cv2.cvtColor(cv2.imread(str(cal/f'projection_{i}.png')),cv2.COLOR_BGR2RGB));ax.set_title(f'Actual render / projected corners, pose {i+1}');ax.set_axis_off()
    ax=axs.flat[3]
    for row in result['calibration']['rows']:
        expected=np.array([t['expected_center_px'] for t in row['targets']]);observed=np.array([t['observed_center_px'] for t in row['targets']]);e=observed-expected
        ax.quiver(expected[:,0],expected[:,1],e[:,0]*20,e[:,1]*20,angles='xy',scale_units='xy',scale=1)
    ax.set(xlim=(0,640),ylim=(360,0),xlabel='u (pixel index)',ylabel='v (pixel index)',title='Center residual arrows magnified 20×')
    fig.suptitle('Independent known-3D-target audit; no K adjustment; corner P95 = 0.717 px')
    fig.savefig(out/'calibration.png',dpi=150);plt.close(fig)
    # Broad views show the new geometry rather than only close-up walls.
    fig,axs=plt.subplots(2,4,figsize=(16,6),layout='constrained')
    for ax in axs.flat:ax.set_axis_off()
    for ax,scene in zip(axs.flat,manifest['settings']['diagnostic']+manifest['settings']['held_out']):
        f=next(f for f in frames if f['scene']==scene and f['height_m']==1.5 and f['wall_axial_distance_m']==8 and f['view']==0)
        ax.imshow(cv2.cvtColor(cv2.imread(str(corpus/f['rgb_path'])),cv2.COLOR_BGR2RGB));ax.set_title(scene+' / '+f['split'])
    fig.savefig(out/'scenes.png',dpi=150);plt.close(fig)
    fig,axs=plt.subplots(2,2,figsize=(13,9),layout='constrained')
    scenes=manifest['settings']['diagnostic']+manifest['settings']['held_out'];x=np.arange(len(scenes))
    for i,(s,data) in enumerate(models.items()):
        axs[0,0].bar(x+(i-.5)*.35,[data['groups']['scene:'+n]['metrics']['all']['AbsRel'] for n in scenes],.35,label=s)
        ds=sorted({f['wall_axial_distance_m'] for f in frames})
        axs[0,1].plot(ds,[data['groups'][f'distance:{d:g}']['metrics']['all']['AbsRel'] for d in ds],'o-',label=s)
        axs[1,0].plot(ds,[100*data['groups'][f'distance:{d:g}']['metrics']['near_controller_roi'].get('overestimate_gt_050m_fraction',float('nan')) for d in ds],'o-',label=s)
        by=data['groups']['all']['metrics']['bins'];loc=[];bias=[]
        for label,m in by.items():
            if m['valid_pixels']:
                lo,hi=map(float,label[:-1].split('..'));loc.append((lo+hi)/2);bias.append(m['signed_bias_m'])
        axs[1,1].plot(loc,bias,'o-',label=s)
    axs[0,0].set(xticks=x,xticklabels=scenes,ylabel='All-pixel AbsRel');axs[0,0].tick_params(axis='x',rotation=30)
    axs[0,1].set(xlabel='Nominal wall distance (m)',ylabel='AbsRel')
    axs[1,0].set(xlabel='Nominal wall distance (m)',ylabel='Near-ROI pixels overestimating >0.5m (%)',title='Gaps: no GT ≤1.8m pixels in the ROI')
    axs[1,1].set(xlabel='Actual GT depth bin midpoint (m)',ylabel='Signed bias (m)')
    for ax in axs.flat:ax.legend();ax.grid(alpha=.2)
    fig.savefig(out/'accuracy.png',dpi=150);plt.close(fig)
    fig,axs=plt.subplots(3,2,figsize=(12,9),layout='constrained')
    for row,(a,b,_) in enumerate(manifest['settings']['pair_factors']):
        for col,scene in enumerate((a,b)):
            f=next(f for f in frames if f['scene']==scene and f['height_m']==1.5 and f['wall_axial_distance_m']==3 and f['view']==0)
            ax=axs[row,col];ax.imshow(cv2.cvtColor(cv2.imread(str(corpus/f['rgb_path'])),cv2.COLOR_BGR2RGB));ax.set_axis_off()
            values={s:next(x['metrics']['all']['AbsRel'] for x in d['frames'] if x['id']==f['id']) for s,d in models.items()}
            ax.set_title(f"{scene}: DA3 {values['da3']:.3f}, Metric3D {values['metric3d']:.3f} AbsRel")
    fig.suptitle('Matched camera pose / intrinsics / nominal distance; detail pair changes geometry, other pairs preserve it')
    fig.savefig(out/'matched.png',dpi=150);plt.close(fig)
    fig,axs=plt.subplots(2,2,figsize=(13,7),layout='constrained')
    for row,(s,d) in enumerate(models.items()):
        candidates=[f for f in d['frames'] if f['metrics']['static_sector_diagnostic']['2.15m']['false_free_frame']]
        f=max(candidates or d['frames'],key=lambda f:f['metrics']['near_controller_roi'].get('overestimate_gt_050m_fraction',0))
        axs[row,0].imshow(cv2.cvtColor(cv2.imread(str(corpus/f['rgb_path'])),cv2.COLOR_BGR2RGB));axs[row,0].set_title(s+' static false-safe example: '+f['id'],fontsize=9);axs[row,0].set_axis_off()
        stats=f['metrics']['sector_statistics'];x=np.arange(3);names=['left','center','right']
        for i,(kind,key,label) in enumerate([('reference','minimum_m','GT min'),('prediction','minimum_m','pred min'),('reference','distance_m','GT P10'),('prediction','distance_m','pred P10')]):
            axs[row,1].bar(x+(i-1.5)*.18,[stats[kind][n][key] for n in names],.18,label=label)
        axs[row,1].axhline(1.8,color='r',ls='--');axs[row,1].axhline(2.15,color='k',ls=':')
        axs[row,1].set(xticks=x,xticklabels=names,ylabel='Optical Z (m)');axs[row,1].legend(fontsize=8)
    fig.suptitle('Unchanged static sector rules; not a flight or a stateful stopping test')
    fig.savefig(out/'sectors.png',dpi=150);plt.close(fig)
    # Include actual good and bad examples, selected only after frozen inference.
    selected=[]
    for s,data in models.items():
        selected.append(min(data['frames'],key=lambda f:f['metrics']['all']['AbsRel'])['id'])
        selected.append(max(data['frames'],key=lambda f:f['metrics']['near_controller_roi'].get('overestimate_gt_050m_fraction',0))['id'])
    fig,axs=plt.subplots(4,6,figsize=(19,9),layout='constrained')
    for row,name in enumerate(selected):
        f=next(f for f in frames if f['id']==name);g=np.load(corpus/f['reference_path'])
        rgb=cv2.cvtColor(cv2.imread(str(corpus/f['rgb_path'])),cv2.COLOR_BGR2RGB)
        da=np.load(root/'da3_v2'/(name+'.npy'));me=np.load(root/'metric3d_v2'/(name+'.npy'))
        images=[rgb,g,da,me,da-g,me-g]
        for col,image in enumerate(images):
            ax=axs[row,col]
            if col==0:ax.imshow(image);ax.set_title(name,fontsize=7)
            else:ax.imshow(image,cmap='coolwarm' if col>3 else 'turbo',vmin=-2 if col>3 else 0,vmax=2 if col>3 else 10);ax.set_title(['','GT','DA3','Metric3D','DA3 − GT','Metric3D − GT'][col])
            ax.add_patch(Rectangle((0,72),640,234,fill=False,edgecolor='white',lw=.6));ax.set_axis_off()
    fig.suptitle('Actual good/failure examples; depth display 0–10m; signed errors ±2m (display clipped only)')
    fig.savefig(out/'examples.png',dpi=150);plt.close(fig)
    lines=['| Model / subset | AbsRel | RMSE m | bias m | near-ROI over +0.5m | false-safe / false-stop at 2.15m |','|---|---:|---:|---:|---:|---:|']
    for row in summary_tables:
        if row['group']=='all' or row['group'].startswith(('scene:','height:','yaw:')):
            fraction=row['near_ROI_overestimate_050m']
            lines.append(f"| {row['model']} / {row['group']} | {row['AbsRel']:.4f} | {row['RMSE_m']:.3f} | {row['signed_bias_m']:+.3f} | {fraction:.1%} | {row['false_safe_frames_215']} / {row['false_stop_frames_215']} |")
    (out/'tables.md').write_text('\n'.join(lines)+'\n')
    print('Validated 336 synchronized stationary frames, paired comparisons and preserved historical evidence.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--study',required=True);run(p.parse_args())
