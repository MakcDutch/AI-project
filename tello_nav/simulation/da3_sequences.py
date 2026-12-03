"""Non-flying scripted camera approaches on development scenes only."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

import cv2
import numpy as np

from .da3_study import ROOT,dump
from .realism_capture import session,settle
from .rgb_camera import aligned_reference

SCENES=('wall_textured','corridor_detailed')


def run(args):
    root=ROOT/'approach'
    if args.scene is None:
        root.mkdir(exist_ok=False);merged=None
        for scene in SCENES:
            subprocess.run([sys.executable,'-B','-m',__spec__.name,'--px4-root',args.px4_root,'--scene',scene],check=True)
            data=json.loads((root/scene/'manifest.json').read_text())
            if merged is None:merged=dict(data,frames=[])
            for f in data['frames']:
                for k in ('rgb_path','reference_path','native_reference_path'):f[k]=scene+'/'+f[k]
                merged['frames'].append(f)
            (root/'camera.json').write_text((root/scene/'camera.json').read_text());dump(root/'manifest.json',merged)
        return
    out=root/args.scene;out.mkdir()
    source=Path('simulation/worlds/realistic')/(args.scene+'.sdf')
    manifest=dict(schema='quasistatic_development_camera_approach_v1',frames=[],
        note='stepwise static camera poses, target 0.45m/SIM-second; no aircraft physics, motion blur, PX4 or flight')
    with session(args.px4_root,out/'server',ET.parse(source)) as (camera,overlay,server):
        epoch=camera.snapshot()['sim_time']
        for i in range(21):
            distance=4.-i*.15
            while camera.snapshot()['sim_time']<epoch+i*(.15/.45):time.sleep(.005)
            rgb,gt,rk,dk=settle(camera,(6-distance,0,1.5))
            name=f'{args.scene}_approach_{i:03d}'
            cv2.imwrite(str(out/(name+'.png')),cv2.cvtColor(rgb.rgb,cv2.COLOR_RGB2BGR))
            np.save(out/(name+'_gt.npy'),aligned_reference(gt.depth,dk,rk));np.save(out/(name+'_native.npy'),gt.depth)
            manifest['frames'].append(dict(id=name,scene=args.scene,height_m=1.5,wall_axial_distance_m=distance,yaw_rad=0.,
                view=0,split='development_sequence',lighting='normal',rgb_path=name+'.png',reference_path=name+'_gt.npy',native_reference_path=name+'_native.npy',
                rgb_timestamp_s=rgb.timestamp,gt_timestamp_s=gt.timestamp,pair_delta_s=abs(rgb.timestamp-gt.timestamp),
                original_received_wall_monotonic_s=rgb.received))
            (out/'camera.json').write_text(json.dumps(rk.calibration_json(),indent=2));dump(out/'manifest.json',manifest)
            print('Approach frame',args.scene,i,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--px4-root',required=True);p.add_argument('--scene',choices=SCENES);run(p.parse_args())
