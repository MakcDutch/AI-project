"""Opt-in DA3 metric inference adapter; original team wrapper remains unchanged.

Uses the pinned upstream InputProcessor and neural model, with no GT inputs.
Only temporary PNGs, visualization conversion, logging and redundant global
CUDA timing fences are omitted. Research precision/resolution are explicit.
"""
from dataclasses import asdict,dataclass
import time

import cv2
import numpy as np

from .model_provider import TeamModelDepthProvider


@dataclass(frozen=True)
class DA3Config:
    resolution: int = 504
    precision: str = 'native'
    path: str = 'fast'
    sky_policy: str = 'legacy_fill'

    def __post_init__(self):
        if self.resolution not in (252,336,392,504,672):
            raise ValueError('research resolution must be a tested multiple of 14')
        if self.precision not in ('native','fp16','fp32') or self.path not in ('fast','array_api'):
            raise ValueError('unsupported DA3 inference configuration')
        if self.path=='array_api' and self.precision!='native':
            raise ValueError('official API owns its native autocast precision')
        if self.sky_policy not in ('legacy_fill','unknown') or (self.path=='array_api' and self.sky_policy!='legacy_fill'):
            raise ValueError('unsupported sky validity policy')


DA3_CONFIGS={'array504':DA3Config(path='array_api'),
    'fast252':DA3Config(252),'fast336':DA3Config(336),'fast392':DA3Config(392),
    'fast504':DA3Config(504),'fast672':DA3Config(672),
    'fast504fp16':DA3Config(504,'fp16'),'fast504fp32':DA3Config(504,'fp32'),
    'fast504sky':DA3Config(sky_policy='unknown')}


class OptimizedDA3:
    name='DA3-metric-large-opt-in'

    def __init__(self,api,config=DA3Config()):
        import torch
        if api.model_name!='da3metric-large':
            raise ValueError('canonical metric conversion supports DA3METRIC-LARGE only')
        self.api,self.config=api,config
        self.device=next(api.parameters()).device
        self.pinned=None;self.last_timing={}
        self.api.model.eval()

    def predict(self,rgb,fx):
        import torch
        h,w=rgb.shape[:2];begin=time.monotonic()
        if self.config.path=='array_api':
            prediction=self.api.inference([rgb],process_res=self.config.resolution)
            raw=np.asarray(prediction.depth[0],dtype='f4')
            self.last_timing=dict(total_s=time.monotonic()-begin,path='official_array_api')
        else:
            sky_unknown=None
            with torch.inference_mode():
                cpu,_,_=self.api.input_processor([rgb],process_res=self.config.resolution,
                    process_res_method='upper_bound_resize',num_workers=1,sequential=True)
                preprocessed=time.monotonic()
                if self.device.type=='cuda':
                    if self.pinned is None or self.pinned.shape!=cpu.shape:
                        self.pinned=torch.empty_like(cpu,pin_memory=True)
                    self.pinned.copy_(cpu)
                    images=self.pinned.to(self.device,non_blocking=True)[None]
                else:images=cpu.to(self.device)[None]
                submitted=time.monotonic()
                if self.config.precision=='native':
                    # Upstream inference supplies []; the direct forward's
                    # None default is incompatible with its aux-feature loop.
                    output=self.api.forward(images,export_feat_layers=[])
                else:
                    # Same forward invocation as upstream API.forward; explicit
                    # research precision replaces its hard-coded dtype choice.
                    dtype=torch.float16 if self.config.precision=='fp16' else torch.float32
                    with torch.autocast(device_type=self.device.type,dtype=dtype,
                                        enabled=self.config.precision!='fp32'):
                        output=self.api.model(images,None,None,[],False,False,'saddle_balanced')
                forward_submitted=time.monotonic()
                # This required output transfer fences this prediction. No
                # whole-device synchronize before/after the forward is added.
                raw=output['depth'].squeeze(0).squeeze(-1)[0].float().cpu().numpy()
                if self.config.sky_policy=='unknown':
                    from depth_anything_3.utils.alignment import compute_sky_mask
                    sky=output.get('sky')
                    if sky is None:raise RuntimeError('checkpoint does not expose the official sky head')
                    sky_unknown=(~compute_sky_mask(sky,threshold=.3)).squeeze().cpu().numpy()
                copied=time.monotonic()
            self.last_timing=dict(preprocess_s=preprocessed-begin,
                transfer_submit_s=submitted-preprocessed,forward_submit_s=forward_submitted-submitted,
                output_wait_copy_s=copied-forward_submitted,
                note='CPU monotonic stages; asynchronous submit time is not isolated GPU execution time')
        # Preserve the original wrapper's operation order, not a fitted scale.
        metric=(fx*raw.shape[1]/w)*raw/300.
        result=cv2.resize(metric,(w,h),interpolation=cv2.INTER_LINEAR)
        if self.config.sky_policy=='unknown':
            unknown=cv2.resize(sky_unknown.astype('u1'),(w,h),interpolation=cv2.INTER_NEAREST)>0
            result[unknown]=np.nan
        self.last_timing['total_s']=time.monotonic()-begin
        self.last_timing['processed_shape_hw']=list(raw.shape)
        return result


class ConfiguredDA3Provider(TeamModelDepthProvider):
    def metadata(self):
        return dict(super().metadata(),inference_configuration=asdict(self.model.config))


def optimized_provider(original,config):
    """Reuse loaded official checkpoint and the existing shared metric adapter."""
    wrapper=OptimizedDA3(original.model.model,config)
    return ConfiguredDA3Provider(wrapper,original.calibration,kind='da3')
