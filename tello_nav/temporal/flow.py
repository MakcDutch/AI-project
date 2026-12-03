"""Bounded RGB-only optical flow and similarity-expansion TTC."""
import time
import cv2
import numpy as np

class TemporalEstimator:
    def __init__(self,method='lk',max_gap=.5):
        if method not in ('lk','farneback'):raise ValueError('unknown flow method')
        self.method=method;self.max_gap=max_gap;self.previous=None
    def update(self,rgb,stamp):
        start=time.perf_counter()
        if not isinstance(rgb,np.ndarray) or rgb.dtype!=np.uint8 or rgb.ndim!=3 or rgb.shape[2]!=3 or not rgb.size or not np.isfinite(stamp):
            self.previous=None;return dict(valid=False,reason='missing input',risk_flow=False,ttc_s=None,runtime_s=time.perf_counter()-start)
        gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY);gray=cv2.resize(gray,(320,180))
        old=self.previous;self.previous=(gray.copy(),stamp)
        result=dict(valid=False,flow_valid=False,reason='first frame',risk_flow=False,ttc_s=None,tracks=0,fb_median_px=None,points=[],vectors=[])
        if old is None:return dict(result,runtime_s=time.perf_counter()-start)
        a,t=old;dt=stamp-t
        if not 0<dt<=self.max_gap:
            self.previous=None
            return dict(result,reason='nonincreasing timestamp or gap',runtime_s=time.perf_counter()-start)
        if self.method=='lk':
            p=cv2.goodFeaturesToTrack(a,350,.01,6)
            if p is None:return dict(result,reason='no features',runtime_s=time.perf_counter()-start)
            q,s,_=cv2.calcOpticalFlowPyrLK(a,gray,p,None,winSize=(21,21),maxLevel=3)
            if q is None:return dict(result,reason='tracking failure',runtime_s=time.perf_counter()-start)
            back,bs,_=cv2.calcOpticalFlowPyrLK(gray,a,q,None,winSize=(21,21),maxLevel=3)
            if back is None:return dict(result,reason='backward tracking failure',runtime_s=time.perf_counter()-start)
            p,q,back=p[:,0],q[:,0],back[:,0];good=s.ravel().astype(bool)&bs.ravel().astype(bool)
        else:
            f=cv2.calcOpticalFlowFarneback(a,gray,None,.5,3,15,3,5,1.2,0)
            b=cv2.calcOpticalFlowFarneback(gray,a,None,.5,3,15,3,5,1.2,0)
            yy,xx=np.mgrid[12:168:8,12:308:8];p=np.c_[xx.ravel(),yy.ravel()].astype('f4');q=p+f[yy,xx].reshape(-1,2)
            back=q+cv2.remap(b,q[:,0].astype('f4'),q[:,1].astype('f4'),cv2.INTER_LINEAR).reshape(-1,2)
            texture=cv2.cornerMinEigenVal(a,3);good=texture[yy,xx].ravel()>.0001
        fb=np.linalg.norm(back-p,axis=1)
        good&=np.isfinite(q).all(1)&np.isfinite(fb)&(fb<1.)&(q[:,0]>0)&(q[:,0]<320)&(q[:,1]>0)&(q[:,1]<180)
        p,q,fb=p[good],q[good],fb[good]
        result.update(tracks=len(p),fb_median_px=float(np.median(fb)) if len(p) else None,points=p.tolist(),vectors=(q-p).tolist())
        if len(p)<20 or np.min(np.std(p,axis=0))<15:return dict(result,reason='insufficient distributed tracks',runtime_s=time.perf_counter()-start)
        result['flow_valid']=True
        center=p-np.array([160,90]);radial=np.sum((q-p)*center,axis=1)/np.maximum(np.sum(center**2,axis=1),400)/dt
        result['sector_expansion_per_s']={}
        for name,left,right in [('left',0,106),('center',106,213),('right',213,320)]:
            mask=(p[:,0]>=left)&(p[:,0]<right)&(p[:,1]>=36)&(p[:,1]<153)
            result['sector_expansion_per_s'][name]=float(np.median(radial[mask])) if mask.sum()>=10 else None
        velocity=(q-p)/dt;result['risk_flow']=bool(np.percentile(np.linalg.norm(velocity,axis=1),75)>10.)
        matrix,inliers=cv2.estimateAffinePartial2D(p,q,method=cv2.RANSAC,ransacReprojThreshold=1.5)
        if matrix is None:return dict(result,reason='motion fit failure',runtime_s=time.perf_counter()-start)
        A=matrix[:,:2];alpha=(np.trace(A)/2-1)/dt
        residual=np.linalg.norm(p@A.T+matrix[:,2]-q,axis=1)
        foe=np.linalg.lstsq(np.eye(2)-A,matrix[:,2],rcond=None)[0]
        result.update(expansion_per_s=float(alpha),rotation_rad=float(np.arctan2(A[1,0],A[0,0])),
            foe_px=foe.tolist(),inlier_fraction=float(inliers.mean()),fit_residual_px=float(np.median(residual)))
        valid=alpha>.001 and inliers.mean()>=.6 and np.median(residual)<1.5 and np.linalg.norm(foe-[160,90])<90 and abs(result['rotation_rad'])<.03
        result.update(valid=bool(valid),reason='observable similarity expansion' if valid else 'degenerate/off-axis/rotation/nonapproach',ttc_s=float(1/alpha) if valid else None)
        return dict(result,runtime_s=time.perf_counter()-start)
