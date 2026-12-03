"""Render a stationary, camera-only accuracy corpus in an isolated Gazebo server.

No PX4 process, MAVLink client, controller, or arming API is used. The baseline
world file and any prepared demonstration remain untouched.
"""
import argparse
import copy
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import time
import uuid
import xml.etree.ElementTree as ET

import cv2
import numpy as np

from .camera_config import camera_overlay
from .demo import PROJECT, environment
from .perception import wait_pair
from .rgb_camera import GazeboRGBDCamera, aligned_reference, sdf_intrinsics

MODEL = 'rgb_accuracy_probe'


def service(name, request_type, request):
    result = subprocess.run(['gz','service','-s','/world/obstacle_world/'+name,
        '--reqtype',request_type,'--reptype','gz.msgs.Boolean','--timeout','10000',
        '--req',request],text=True,capture_output=True,timeout=15)
    if result.returncode or 'data: true' not in result.stdout:
        raise RuntimeError(f'Gazebo {name} rejected: {result.stdout} {result.stderr}')


def box(parent, name, xyz, size, color):
    visual = ET.SubElement(parent,'visual',name=name)
    ET.SubElement(visual,'pose').text = ' '.join(map(str,(*xyz,0,0,0)))
    ET.SubElement(ET.SubElement(visual,'geometry'),'box').append(ET.Element('size'))
    visual.find('geometry/box/size').text = ' '.join(map(str,size))
    material=ET.SubElement(visual,'material')
    for tag in ('ambient','diffuse'):
        ET.SubElement(material,tag).text=' '.join(map(str,(*color,1)))


def furnishings(kind):
    sdf=ET.Element('sdf',version='1.9')
    model=ET.SubElement(sdf,'model',name='accuracy_'+kind)
    ET.SubElement(model,'static').text='true'
    link=ET.SubElement(model,'link',name='link')
    if kind=='texture':
        # Physical-size visual cues; rendered by Gazebo, not painted onto RGB.
        for y in range(-15,15):
            for z in range(6):
                c=(.75,.72,.62) if (y+z)%2 else (.12,.2,.3)
                box(link,f'wall_{y}_{z}',(5.999,y+.5,z+.5),(.002,.98,.98),c)
        for x in range(-4,6):
            for y in range(-8,9):
                c=(.6,.58,.5) if (x+y)%2 else (.23,.25,.27)
                box(link,f'floor_{x}_{y}',(x+.5,y+.5,.001),(1,1,.002),c)
    else:
        for i,(x,y,z,sx,sy,sz,c) in enumerate([
            (3.3,-1.6,.6,.6,.7,1.2,(.15,.45,.65)),
            (4.5,1.2,.9,.8,.7,1.8,(.65,.45,.15)),
            (5.5,0,1.1,.4,.35,2.2,(.35,.55,.2))]):
            box(link,f'box_{i}',(x,y,z),(sx,sy,sz),c)
    return ET.tostring(sdf,encoding='unicode')


def plane_reference(k, origin, yaw):
    """Analytic Z for the ORIGINAL flat wall/ground, independent of depth shader."""
    K=np.array(k.k).reshape(3,3)
    u,v=np.meshgrid(np.arange(k.width)+.5,np.arange(k.height)+.5)
    a,b=(u-K[0,2])/K[0,0],(v-K[1,2])/K[1,1]
    dx,dy=math.cos(yaw)+math.sin(yaw)*a,math.sin(yaw)-math.cos(yaw)*a
    wall=(6-origin[0])/dx
    good=(wall>0)&(abs(origin[1]+wall*dy)<15)&(origin[2]-wall*b>=0)&(origin[2]-wall*b<=6)
    wall=np.where(good,wall,np.inf)
    ground=np.divide(origin[2],b,out=np.full_like(b,np.inf),where=b>0)
    result=np.minimum(wall,ground)
    result[(result<.2)|(result>19.1)]=np.nan
    return result


def capture(args):
    output=Path(args.output).resolve()
    output.mkdir(parents=True,exist_ok=False)
    overlay=camera_overlay(args.px4_root,output/'camera_overlay',640,360,25)
    tree=ET.parse(PROJECT/'simulation/worlds/obstacle_world.sdf')
    model=copy.deepcopy(ET.parse(Path(overlay)/'OakD-Lite/model.sdf').getroot().find('model'))
    model.set('name',MODEL)
    model.find('static').text='true'
    model.find('pose').text='0 0 1.5 0 0 0'
    link=model.find('link')
    for child in list(link):
        if child.tag not in ('sensor',): link.remove(child)
    for sensor in link.findall('sensor'):
        sensor.find('update_rate').text='25'
    tree.find('world').append(model)
    world=output/'world.sdf';tree.write(world,encoding='utf-8',xml_declaration=True)
    config=dict(root=str(Path(args.px4_root).resolve()),partition='ai_depth_accuracy_'+uuid.uuid4().hex[:12])
    os.environ.update(environment(config))
    log=(output/'gazebo.log').open('w')
    server=subprocess.Popen(['gz','sim','-s','-r','--headless-rendering',str(world)],
        stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    camera=None
    manifest=dict(schema='stationary_accuracy_corpus_v1',partition=config['partition'],
        no_flight=True,qualification_report=False,rgb_fps_sim=25,frames=[],
        world_source='simulation/worlds/obstacle_world.sdf',description='Isolated static camera; no PX4 or commands to vehicles')
    try:
        camera=GazeboRGBDCamera(model=MODEL,calibration=sdf_intrinsics(overlay))
        wait_pair(camera,90)
        for scene in ('flat','textured','clutter'):
            if scene!='flat':
                service('create','gz.msgs.EntityFactory','sdf: '+json.dumps(furnishings('texture' if scene=='textured' else 'clutter')))
            for height in (.248,1.5):
                for distance in (.5,.8,1.2,1.8,2.5,4.,6.,8.):
                    for view,yaw in enumerate((-.08,.08)):
                        origin=(6-distance,(-.4,.4)[view],height)
                        # Convert desired sensor optical origin to model origin.
                        sx,sy,sz=.01233,-.03,.01878
                        mx=origin[0]-(math.cos(yaw)*sx-math.sin(yaw)*sy)
                        my=origin[1]-(math.sin(yaw)*sx+math.cos(yaw)*sy)
                        req=f'name: "{MODEL}" position: {{x: {mx} y: {my} z: {height-sz}}} orientation: {{z: {math.sin(yaw/2)} w: {math.cos(yaw/2)}}}'
                        service('set_pose','gz.msgs.Pose',req)
                        before=camera.snapshot()['sim_time']
                        deadline=time.monotonic()+20
                        while True:
                            pair=wait_pair(camera,10)
                            rgb,gt,rk,dk=pair
                            if rgb.timestamp>before+.12 and abs(rgb.timestamp-gt.timestamp)<.0041: break
                            if time.monotonic()>deadline: raise TimeoutError('no settled, synchronized stationary pair')
                            time.sleep(.02)
                        stem=f'{scene}_h{height:g}_d{distance:g}_v{view}'
                        reference=aligned_reference(gt.depth,dk,rk)
                        cv2.imwrite(str(output/(stem+'_rgb.png')),cv2.cvtColor(rgb.rgb,cv2.COLOR_RGB2BGR))
                        np.save(output/(stem+'_gt.npy'),reference)
                        np.save(output/(stem+'_native_gt.npy'),gt.depth)
                        entry=dict(id=stem,scene=scene,height_m=height,wall_axial_distance_m=distance,
                            camera_optical_origin=origin,yaw_rad=yaw,rgb_path=stem+'_rgb.png',
                            reference_path=stem+'_gt.npy',native_reference_path=stem+'_native_gt.npy',
                            rgb_timestamp_s=rgb.timestamp,gt_timestamp_s=gt.timestamp,
                            pair_delta_s=abs(rgb.timestamp-gt.timestamp))
                        if scene=='flat':
                            analytic=plane_reference(dk,origin,yaw)
                            valid=np.isfinite(analytic)&np.isfinite(gt.depth)
                            e=gt.depth[valid]-analytic[valid]
                            entry['native_gt_vs_analytic_Z']=dict(RMSE_m=float(np.sqrt(np.mean(e**2))),
                                p99_abs_error_m=float(np.percentile(abs(e),99)))
                            # A ray-range hypothesis differs; report, never alter GT.
                            K=np.array(dk.k).reshape(3,3);u,v=np.meshgrid(np.arange(dk.width)+.5,np.arange(dk.height)+.5)
                            ray=analytic*np.sqrt(1+((u-K[0,2])/K[0,0])**2+((v-K[1,2])/K[1,1])**2)
                            entry['ray_range_hypothesis_RMSE_m']=float(np.sqrt(np.mean((gt.depth[valid]-ray[valid])**2)))
                        manifest['frames'].append(entry)
                        snapshot=camera.rgb_snapshot()
                        manifest['runtime_camera_info_received']={k:snapshot[k] for k in ('rgb_info_received','depth_info_received')}
                        (output/'camera.json').write_text(json.dumps(rk.calibration_json(),indent=2))
                        (output/'manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False))
                        print('Captured',stem,flush=True)
    finally:
        if camera: camera.close()
        if server.poll() is None:
            os.killpg(server.pid,signal.SIGTERM)
            try:server.wait(timeout=10)
            except subprocess.TimeoutExpired:os.killpg(server.pid,signal.SIGKILL);server.wait()
        log.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--px4-root',required=True)
    parser.add_argument('--output',required=True,help='NEW output directory, never overwrites a corpus')
    capture(parser.parse_args())
