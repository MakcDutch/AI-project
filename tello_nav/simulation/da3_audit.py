"""Real raw-output repeatability/sky audit, no model changes or flight."""
import argparse
import hashlib
import inspect
import json
from pathlib import Path

import cv2
import numpy as np

from .depth_provider import model_backend,model_identity


def run(output):
    import torch
    from depth_anything_3.utils.alignment import compute_sky_mask
    corpus=Path('outputs/simulation/realism_study/corpus_v2')
    manifest=json.loads((corpus/'manifest.json').read_text())
    backend=model_backend('da3',corpus/'camera.json','cuda',True);api=backend.model.model
    result=dict(identity=model_identity('da3',backend),raw_repeats=[],
        upstream_api_sha256=hashlib.sha256(Path(inspect.getfile(type(api))).read_bytes()).hexdigest(),
        parameter_count=sum(p.numel() for p in api.parameters()),
        training_module_count=sum(m.training for m in api.model.modules()),
        bf16_supported=torch.cuda.is_bf16_supported(),fine_tuning_performed=False)
    for name in ['warehouse_h1_d8_v0','corridor_empty_h1.5_d8_v0','corridor_empty_h1_d8_v0']:
        f=next(f for f in manifest['frames'] if f['id']==name)
        rgb=cv2.cvtColor(cv2.imread(str(corpus/f['rgb_path'])),cv2.COLOR_BGR2RGB)
        cpu,_,_=api.input_processor([rgb],num_workers=1,sequential=True)
        imgs,_,_=api._prepare_model_inputs(cpu,None,None)
        depths=[];sky=None
        with torch.inference_mode():
            for seed in (11,12,13,14,15):
                torch.manual_seed(seed);raw=api.forward(imgs,export_feat_layers=[])
                depths.append(raw['depth'].squeeze().float().cpu().numpy().copy())
                sky=(~compute_sky_mask(raw['sky'],threshold=.3)).squeeze().cpu().numpy()
        differences=np.max(np.stack(depths),axis=0)-np.min(np.stack(depths),axis=0)
        result['raw_repeats'].append(dict(id=name,seeds=[11,12,13,14,15],raw_keys=list(raw.keys()),
            sky_pixels=int(sky.sum()),changed_pixels=int(np.sum(differences>0)),
            changed_outside_official_sky=int(np.sum((differences>0)&~sky)),
            max_metric_difference_m=float(differences.max()*backend.calibration.focal*depths[0].shape[1]/640/300)))
    params=result['parameter_count'];result['memory_lower_bounds_GiB']=dict(FP32_weights=params*4/1024**3,
        full_FP32_Adam_weights_grad_two_moments=params*16/1024**3,
        excludes='activations, optimizer temporaries, CUDA context/workspace and Gazebo; estimates are not a successful training run')
    Path(output).write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True);run(p.parse_args().output)
