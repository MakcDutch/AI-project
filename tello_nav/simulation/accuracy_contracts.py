"""Observe real wrapper inputs/raw outputs and independently check conversions.

Temporary observers call the original neural inference method unchanged. This
diagnostic never uses reference depth or supplies flight qualification.
"""
import argparse
import gc
import json
from pathlib import Path

import cv2
import numpy as np

from tello_nav.replay.video import Frame
from .depth_provider import model_backend, model_identity


def audit(corpus, output, frame_id='textured_h1.5_d4_v0'):
    import torch
    root=Path(corpus)
    meta=json.loads((root/'manifest.json').read_text())
    entry=next(f for f in meta['frames'] if f['id']==frame_id)
    rgb=cv2.cvtColor(cv2.imread(str(root/entry['rgb_path'])),cv2.COLOR_BGR2RGB)
    result=dict(frame_id=frame_id,no_reference_depth_used=True,qualification_report=False,models={})
    for source in ('da3','metric3d'):
        backend=model_backend(source,root/'camera.json','cuda',True)
        wrapper=backend.model
        original=wrapper.model.inference
        observed={}
        def observer(*args,**kwargs):
            if source=='da3':
                read=cv2.cvtColor(cv2.imread(args[0][0]),cv2.COLOR_BGR2RGB)
                observed['loaded_rgb_equal']=bool(np.array_equal(read,rgb))
            else:
                observed['input']=args[0]['input'].detach().cpu()
            out=original(*args,**kwargs)
            if source=='da3':
                observed['raw']=np.array(out.depth[0],copy=True)
                # The pinned upstream AddictDict returns {} for a missing
                # is_metric key; this is NOT a reliable units/type discriminator.
                observed['api_is_metric_flag']=out.is_metric
            else:
                observed['raw']=out[0].detach().cpu()
            return out
        wrapper.model.inference=observer
        actual=backend.predict(Frame(0,entry['rgb_timestamp_s'],rgb,'stationary_contract_audit'))
        wrapper.model.inference=original
        h,w=rgb.shape[:2];f=backend.calibration.focal_for(w,h)
        row=dict(identity=model_identity(source,backend),input_shape=list(rgb.shape),
            focal_input_px=f,raw_shape=list(observed['raw'].shape),
            output_shape=list(actual.shape),output_percentiles_m=list(map(float,np.percentile(actual,[0,1,50,99,100]))))
        if source=='da3':
            raw=observed['raw'];hp,wp=raw.shape
            expected=cv2.resize(raw*(f*wp/w)/300.,(w,h),interpolation=cv2.INTER_LINEAR)
            row.update(loaded_rgb_exact=observed['loaded_rgb_equal'],
                api_is_metric_flag=observed['api_is_metric_flag'],
                api_is_metric_flag_type=type(observed['api_is_metric_flag']).__name__,
                output_mode='DA3METRIC-LARGE canonical-focal depth; explicit f_processed/300 conversion',
                processed_fx_px=f*wp/w,processed_fy_px=f*hp/h,
                mean_processed_focal_alternative_ratio=((wp/w+hp/h)/2)/(wp/w),
                note='Nonuniform patch rounding changes mean-focal convention by <1%; no GT fitted scale.')
        else:
            ih,iw=wrapper.INPUT_SIZE;scale=min(ih/h,iw/w)
            im=cv2.resize(rgb,(int(w*scale),int(h*scale)),interpolation=cv2.INTER_LINEAR)
            ph,pw=ih-im.shape[0],iw-im.shape[1];top,left=ph//2,pw//2
            im=cv2.copyMakeBorder(im,top,ph-top,left,pw-left,cv2.BORDER_CONSTANT,value=[123.675,116.28,103.53])
            mean=torch.tensor([123.675,116.28,103.53])[:,None,None]
            std=torch.tensor([58.395,57.12,57.375])[:,None,None]
            tensor=(torch.from_numpy(im.transpose(2,0,1)).float()-mean)/std
            difference=float((observed['input'][0]-tensor).abs().max())
            raw=observed['raw'].squeeze();raw=raw[top:raw.shape[0]-(ph-top),left:raw.shape[1]-(pw-left)]
            expected=torch.nn.functional.interpolate(raw[None,None],(h,w),mode='bilinear').squeeze()
            expected=torch.clamp(expected*(f*scale/1000.),0,300).numpy()
            expected[~np.isfinite(expected)|(expected<=0)|(expected>=300)]=np.nan
            row.update(official_normalized_input_max_abs_difference=difference,
                resize_scale=scale,padding=[top,ph-top,left,pw-left],
                processed_focal_px=f*scale,canonical_focal_px=1000.,
                output_mode='canonical metric depth, explicit resized focal/1000 conversion',
                intrinsics_requirement='matched image fx,fy; scalar wrapper uses average; square simulated pixels fx=fy')
        row['independent_conversion_max_abs_difference_m']=float(np.nanmax(abs(actual-expected)))
        assert np.allclose(actual,expected,rtol=1e-6,atol=1e-6,equal_nan=True)
        if source=='da3': assert row['loaded_rgb_exact']
        else: assert row['official_normalized_input_max_abs_difference']==0.
        result['models'][source]=row
        del backend,wrapper,original,observed
        gc.collect();torch.cuda.empty_cache()
    Path(output).write_text(json.dumps(result,indent=2,allow_nan=False))
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--corpus',required=True);p.add_argument('--output',required=True)
    p.add_argument('--frame',default='textured_h1.5_d4_v0')
    args=p.parse_args();audit(args.corpus,args.output,args.frame)
