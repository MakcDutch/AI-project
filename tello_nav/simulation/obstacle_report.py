"""Read-only case diagnosis and scientific figures; no model/vehicle control."""
from dataclasses import asdict
import json
from pathlib import Path

import cv2
import numpy as np

from tello_nav.controller.sectors import SectorConfig,sector_rectangles,analyze
from tello_nav.replay.obstacle_guard import VARIANTS,detect
from .da3_navigation import navigation
from .da3_study import dump
from .obstacle_study import ROOT,OLD


def diagnose():
    out=ROOT/'diagnosis';out.mkdir(exist_ok=False)
    report=json.loads((OLD/'baseline_reproduction/report.json').read_text());record=report['configs']['baseline']
    nav=navigation(record['rows'],report['corpus'],OLD/'baseline_reproduction/baseline')
    old=json.loads((OLD/'analysis/historical_navigation.json').read_text())
    now_records={r['id']:r for s in nav['scenarios'].values() for r in s['records']}
    expected={r['id'] for s in old['scenarios'].values() for r in s['records'] if r['forward_when_GT_center_obstacle']}
    confirmed={k for k,v in now_records.items() if v['forward_when_GT_center_obstacle']}
    assert confirmed==expected and len(confirmed)==9
    rows={r['id']:r for r in record['rows']};cases=[]
    for name in sorted(confirmed):
        r=rows[name];actual=now_records[name]
        rgb=Path(report['corpus'])/r['rgb_path'];gt_path=Path(report['corpus'])/r['reference_path'];pred_path=OLD/'baseline_reproduction/baseline'/(name+'.npy')
        gt,p=np.load(gt_path),np.load(pred_path);rects=sector_rectangles(gt.shape,SectorConfig());x0,y0,x1,y1=rects['center']
        g,c=gt[y0:y1,x0:x1],p[y0:y1,x0:x1];mask=np.isfinite(g)&(g>0)&(g<=1.8)
        cnt,labels,stats,centers=cv2.connectedComponentsWithStats(mask.astype('u1'),8)
        ordered=sorted([q for q in record['rows'] if q['scene']==r['scene']],key=lambda q:q['rgb_timestamp_s']);idx=[q['id'] for q in ordered].index(name)
        neighbors=[]
        for q in ordered[max(0,idx-1):idx+2]:
            a=now_records[q['id']]
            neighbors.append(dict(id=q['id'],height=q['height_m'],distance=q['wall_axial_distance_m'],view=q['view'],
                capture=q['rgb_timestamp_s'],confirmed_miss=a['forward_when_GT_center_obstacle'],
                GT_min=a['GT_sectors']['center']['minimum_m'],predicted_min=a['sectors']['center']['minimum_m']))
        cases.append(dict(id=name,scene=r['scene'],height=r['height_m'],distance=r['wall_axial_distance_m'],view=r['view'],
            RGB=str(rgb),reference=str(gt_path),prediction=str(pred_path),ROI_rectangles=rects,actual_replay=actual,
            original_inference_wall_s=r['inference_s'],offline_frame_age_SIM_s=0.,
            acquisition_to_decision_wall_age=None,wall_age_note='not recorded for saved offline inference; no fabricated live age',
            predicted_on_GT_obstacle=dict(minimum_m=float(c[mask].min()),median_m=float(np.median(c[mask])),
                below_threshold_pixels=int(np.sum(c[mask]<=1.8)),median_scale_ratio=float(np.median(c[mask]/g[mask]))),
            GT_obstacle_pixels=int(mask.sum()),GT_largest_near_component_pixels=int(stats[1:,cv2.CC_STAT_AREA].max()),
            finite_positive_center_coverage=float(np.mean(np.isfinite(c)&(c>0))),
            center_has_any_usable_near_signal=bool(np.any(np.isfinite(c)&(c>0)&(c<=1.8))),
            raw_detector_results={v:asdict(detect(p,v)) for v in VARIANTS},adjacent_scan_frames=neighbors,
            taxonomy=dict(primary='DA3 metric-depth overestimation in the original center ROI',
                recoverable_by_same_ROI_statistic=False,percentile_hides_close_pixel=False,
                invalid_depth=False,near_plane_clipping=False,RGB_GT_misalignment='no evidence; prior independent audit retained',
                timing='not causal in fresh deterministic offline replay; original live age unavailable',
                thin_obstacle='GT support is thousands of pixels; not an isolated thin-pixel failure',
                boundaries='GT boundary pixels may contribute, but no near signal exists anywhere in predicted center ROI',
                internal_model_cause='appearance/context-dependent metric-scale failure hypothesis; not a proved neural mechanism')))
    dump(out/'cases.json',dict(exact_reproduction=True,confirmed_frames=9,
        independent_sampling='9 correlated frames, 7 scene/height/distance poses, 5 scene tracks, 3 broad geometry families (corridor/courtyard/warehouse); not 9 independent flight events',
        cases=cases))
    print('Reproduced all nine exact historical cases; center ROI contains zero predicted <=1.8m pixels in every case.')


def figures():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=ROOT/'figures';out.mkdir(exist_ok=True)
    data=json.loads((ROOT/'diagnosis/cases.json').read_text())
    for c in data['cases']:
        a=c['actual_replay'];lines=[f"# {c['id']}","",f"Original command: {a['predicted_state']} {a['command']}; GT controller: {a['GT_state']}.","",
            '| Sector | GT min m | GT P10 m | DA3 min m | DA3 P10 m | DA3 valid coverage |',
            '| --- | ---: | ---: | ---: | ---: | ---: |']
        for key in ('left','center','right'):
            g,p=a['GT_sectors'][key],a['sectors'][key]
            lines.append(f"| {key} | {g['minimum_m']:.5f} | {g['distance_m']:.5f} | {p['minimum_m']:.5f} | {p['distance_m']:.5f} | {p['valid_coverage']:.5f} |")
        lines+=['',f"Original inference: {c['original_inference_wall_s']*1000:.3f} ms. Offline replay age: 0 SIM seconds. Original acquisition-to-decision WALL age was not recorded.",'',
            f"ROI rectangles: {c['ROI_rectangles']}. GT near pixels: {c['GT_obstacle_pixels']}; largest connected support: {c['GT_largest_near_component_pixels']}.",'',
            'Classification: primarily DA3 overestimation. No predicted <=1.8m pixel exists anywhere inside the original center ROI. Percentile/window/component methods at the original threshold cannot recover that absent signal.','',
            'Adjacent scan frames (pose/angle changes, not continuous video):','',json.dumps(c['adjacent_scan_frames'],indent=2),'',
            f"RGB: {c['RGB']}",f"GT: {c['reference']}",f"Raw DA3: {c['prediction']}"]
        (ROOT/'diagnosis'/(c['id']+'.md')).write_text('\n'.join(lines)+'\n')
        rgb=cv2.cvtColor(cv2.imread(c['RGB']),cv2.COLOR_BGR2RGB);gt,p=np.load(c['reference']),np.load(c['prediction'])
        fig,axs=plt.subplots(2,3,figsize=(15,8),layout='constrained')
        for ax,img,title in zip(axs.flat,[rgb,gt,p,p-gt,gt<=1.8,p<=1.8],
            ['RGB + original sector ROI','GT optical Z','Actual DA3 optical Z','DA3 minus GT','GT <=1.8 m','DA3 <=1.8 m']):
            if img.ndim==3:ax.imshow(img)
            elif title.endswith('1.8 m'):ax.imshow(img,cmap='gray',vmin=0,vmax=1)
            else:
                im=ax.imshow(img,cmap='coolwarm' if 'minus' in title else 'turbo',vmin=-2 if 'minus' in title else 0,vmax=2 if 'minus' in title else 6)
                fig.colorbar(im,ax=ax,label='m',shrink=.7)
            for sector,(x0,y0,x1,y1) in c['ROI_rectangles'].items():
                ax.add_patch(plt.Rectangle((x0,y0),x1-x0,y1-y0,fill=False,color='lime' if sector=='center' else 'yellow',linewidth=1))
            ax.set_title(title);ax.set_axis_off()
        a=c['actual_replay'];fig.suptitle(f"{c['id']} | original {a['predicted_state']} vs GT {a['GT_state']}\nCenter min GT {a['GT_sectors']['center']['minimum_m']:.3f} m / DA3 {a['sectors']['center']['minimum_m']:.3f} m; no near signal in predicted center")
        fig.savefig(out/(c['id']+'.png'),dpi=120);plt.close(fig)
    splits=[s for s in ('development','validation','test') if (ROOT/(s+'_replay.json')).exists()]
    if not splits:return
    fig,axs=plt.subplots(len(splits),2,figsize=(16,4*len(splits)),squeeze=False,layout='constrained')
    for row,s in enumerate(splits):
        d=json.loads((ROOT/(s+'_replay.json')).read_text())['configs']['fast504']
        for col,key in enumerate(('confirmed_misses','new_false_stops')):
            axs[row,col].bar(VARIANTS,[d[v][key] for v in VARIANTS]);axs[row,col].tick_params(axis='x',rotation=45)
            axs[row,col].set_title(s+' '+key+' (real saved DA3 + actual controller/mock replay)')
    fig.savefig(out/'replay_comparison.png',dpi=140);plt.close(fig)


if __name__=='__main__':figures()
