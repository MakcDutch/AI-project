"""Experimental depth-only STOP vetoes for mock replay, never flight admission.

The source model map is never rescaled or overwritten. A veto is represented
explicitly as unavailable input to the unchanged controller. The baseline
minimum rule is retained; coherent statistics cannot erase a thin obstacle.
"""
from dataclasses import dataclass

import cv2
import numpy as np

from tello_nav.controller.sectors import SectorConfig, sector_rectangles


VARIANTS=('baseline','windows','adaptive','components','robust_min','multiscale',
          'margin','combined','without_multiscale','without_margin')


@dataclass(frozen=True)
class GuardResult:
    veto: bool
    reasons: tuple[str,...]
    support_pixels: int


def detect(depth, variant='baseline', threshold=1.8, hysteresis=.35):
    if variant not in VARIANTS:
        raise ValueError('unknown obstacle-analysis variant')
    if not np.isfinite(threshold) or threshold<=0 or not np.isfinite(hysteresis) or hysteresis<0:
        raise ValueError('invalid metric threshold')
    if not isinstance(depth,np.ndarray) or depth.ndim!=2 or not depth.size or not np.issubdtype(depth.dtype,np.number) or np.iscomplexobj(depth):
        raise ValueError('expected a nonempty real depth map')
    if variant=='baseline':return GuardResult(False,(),0)
    h,w=depth.shape;x0,y0,x1,y1=sector_rectangles(depth.shape,SectorConfig())['center']
    center=depth[y0:y1,x0:x1];valid=np.isfinite(center)&(center>0)
    near=valid&(center<=threshold);support=int(near.sum());reasons=[]
    def coherent(mask,minimum=16):
        if not mask.any():return False
        count,labels,stats,centers=cv2.connectedComponentsWithStats(mask.astype('u1'),8)
        return bool(count>1 and stats[1:,cv2.CC_STAT_AREA].max()>=minimum)
    def windows():
        for row in np.array_split(center,3,axis=0):
            for tile in np.array_split(row,3,axis=1):
                v=tile[np.isfinite(tile)&(tile>0)]
                if len(v)>=16 and np.percentile(v,5)<=threshold and np.sum(v<=threshold)>=4:return True
        return False
    tests={
        'windows':windows,
        'adaptive':lambda:coherent(near & (center<=np.median(center[valid])*.75)) if valid.any() else False,
        'components':lambda:coherent(near),
        'robust_min':lambda:coherent(cv2.medianBlur(near.astype('u1'),3)>0,4),
        # Separate geometry ablation: extend vertical ROI to 10..100%, retaining
        # horizontal center. This can detect the ground and must count false stops.
        'multiscale':lambda:any(coherent(cv2.resize((np.isfinite(depth[int(.1*h):,x0:x1])&(depth[int(.1*h):,x0:x1]>0)&(depth[int(.1*h):,x0:x1]<=threshold)).astype('u1'),None,fx=s,fy=s,interpolation=cv2.INTER_NEAREST)>0,4) for s in (1.,.5)),
        # Explicit threshold ablation uses the existing release threshold during
        # forward motion too. This is NOT the primary unchanged-threshold rule.
        'margin':lambda:coherent(valid&(center<=threshold+hysteresis)),
    }
    keys=list(tests) if variant in ('combined','without_multiscale','without_margin') else [variant]
    if variant.startswith('without_'):keys.remove(variant[len('without_'):])
    for key in keys:
        if tests[key]():reasons.append(key)
    return GuardResult(bool(reasons),tuple(reasons),support)


class GuardedProvider:
    """Mock replay only. Explicit veto -> NaN map -> existing safety STOP.

    Raw depth, units and timestamp are unchanged outside this separate research
    adapter. This does not pretend that NaNs came from the neural network.
    """
    def __init__(self,provider,variant,threshold=1.8,hysteresis=.35):
        self.provider,self.variant=provider,variant
        self.threshold,self.hysteresis=threshold,hysteresis
        self.name=provider.name+'+research_'+variant;self.last=None
    def predict(self,frame):
        depth=self.provider.predict(frame)
        self.last=detect(depth,self.variant,self.threshold,self.hysteresis)
        return np.full(depth.shape,np.nan,dtype='f4') if self.last.veto else depth
    def frame_metadata(self,frame):
        return dict(research_only=True,variant=self.variant,explicit_STOP_veto=self.last.veto,
                    reasons=list(self.last.reasons),raw_model_depth_not_modified=True,
                    no_navigation_qualification=True)
