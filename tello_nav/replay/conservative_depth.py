"""Experimental bounded recent-minimum diagnostic, NOT enabled in navigation."""
from collections import deque
import math

import numpy as np


class RecentMinimum:
    def __init__(self,max_age_s=.5,max_frames=2):
        if not math.isfinite(max_age_s) or max_age_s<0 or type(max_frames)is not int or max_frames<1:
            raise ValueError('invalid history bounds')
        self.max_age_s=max_age_s;self.history=deque(maxlen=max_frames-1);self.last=None

    def update(self,current,timestamp):
        if not math.isfinite(timestamp) or (self.last is not None and timestamp<=self.last):
            raise ValueError('capture timestamps must strictly increase')
        self.last=timestamp
        while self.history and timestamp-self.history[0][0]>self.max_age_s:self.history.popleft()
        if current is None:return None,timestamp
        current=np.array(current,dtype='f4',copy=True)
        if current.ndim!=2 or not all(current.shape):raise ValueError('depth must be nonempty HxW')
        current[~np.isfinite(current)|(current<=0)]=np.nan
        result=current.copy()
        for stamp,previous in self.history:
            if previous.shape!=current.shape:raise ValueError('geometry changed within temporal window')
            result=np.fmin(result,previous)
        # Never fill unavailable CURRENT observations with old known values.
        result[~np.isfinite(current)|(current<=0)]=np.nan
        oldest=self.history[0][0] if self.history else timestamp
        self.history.append((timestamp,current.copy()))
        return result,oldest
