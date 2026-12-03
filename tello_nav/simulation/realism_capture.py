"""Stationary-only scene study. Own isolated Gazebo process; never starts PX4."""
import argparse
from contextlib import contextmanager
import copy
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import resource
import signal
import shutil
import subprocess
import sys
import time
import uuid
import xml.etree.ElementTree as ET

import cv2
import numpy as np

from .accuracy_capture import service, MODEL
from .camera_config import camera_overlay
from .demo import PROJECT, environment
from .depth_provider import model_backend, model_identity, NeuralProvider
from .perception import wait_pair
from .realistic_worlds import SCENES
from .rgb_camera import GazeboRGBDCamera, aligned_reference, sdf_intrinsics


def probe(overlay,mounted=False):
    if mounted:
        model=ET.Element('model',name=MODEL)
        ET.SubElement(model,'static').text='true'
        for uri,pose in [('model://x500_base','0 0 0 0 0 0'),('model://OakD-Lite','.12 .03 .242 0 0 0')]:
            inc=ET.SubElement(model,'include',merge='true');ET.SubElement(inc,'uri').text=uri
            ET.SubElement(inc,'pose').text=pose
        # Same fixed camera mounting, with no motor plugins, PX4 or actuator client.
        joint=ET.SubElement(model,'joint',name='CameraJoint',type='fixed')
        ET.SubElement(joint,'parent').text='base_link';ET.SubElement(joint,'child').text='camera_link'
        ET.SubElement(joint,'pose',relative_to='base_link').text='.12 .03 .242 0 0 0'
        return model
    model=copy.deepcopy(ET.parse(Path(overlay)/'OakD-Lite/model.sdf').getroot().find('model'))
    model.set('name',MODEL);model.find('static').text='true'
    link=model.find('link')
    for child in list(link):
        if child.tag!='sensor':link.remove(child)
    return model


@contextmanager
def session(root,output,tree,mounted=False,fps=25):
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    overlay=camera_overlay(root,output/'camera_overlay',640,360,fps)
    # Keep exact 25Hz synchronization for both sensors in this diagnostic rig.
    sdf=Path(overlay)/'OakD-Lite/model.sdf';oak=ET.parse(sdf)
    for sensor in oak.findall('.//sensor'):sensor.find('update_rate').text=str(fps)
    oak.write(sdf,encoding='utf-8',xml_declaration=True)
    tree.find('world').append(probe(overlay,mounted))
    world=output/'world.sdf';tree.write(world,encoding='utf-8',xml_declaration=True)
    config=dict(root=str(Path(root).resolve()),camera_overlay=overlay,
                partition='ai_realism_'+uuid.uuid4().hex[:12])
    old=dict(os.environ);env=environment(config)
    env['GZ_SIM_RESOURCE_PATH']=str(PROJECT/'simulation/assets')+':'+env['GZ_SIM_RESOURCE_PATH']
    os.environ.update(env)
    (output/'session.json').write_text(json.dumps(config,indent=2))
    log=(output/'gazebo.log').open('w')
    server=subprocess.Popen(['gz','sim','-s','-r','--headless-rendering',str(world.resolve())],
        stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    camera=None
    try:
        camera=GazeboRGBDCamera(model=MODEL,calibration=sdf_intrinsics(overlay))
        wait_pair(camera,90)
        yield camera,overlay,server
    finally:
        cleanup=dict(parent_pid=os.getpid(),parent_pgid=os.getpgrp(),server_pid=server.pid,
            server_poll=server.poll(),stage='closing subscriptions')
        (output/'cleanup.json').write_text(json.dumps(cleanup,indent=2))
        if camera:camera.close()
        cleanup['stage']='stopping owned server group';(output/'cleanup.json').write_text(json.dumps(cleanup,indent=2))
        if server.poll() is None:
            if os.getpgid(server.pid)!=server.pid or server.pid==os.getpgrp():
                raise RuntimeError('owned server process group identity changed')
            os.killpg(server.pid,signal.SIGTERM)
            try:server.wait(timeout=10)
            except subprocess.TimeoutExpired:os.killpg(server.pid,signal.SIGKILL);server.wait()
        log.close();os.environ.clear();os.environ.update(old)
        cleanup.update(stage='closed',server_returncode=server.returncode)
        (output/'cleanup.json').write_text(json.dumps(cleanup,indent=2))


def settle(camera,origin,yaw=0,mounted=False):
    sx,sy,sz=(.13233,0,.26078) if mounted else (.01233,-.03,.01878)
    x=origin[0]-(math.cos(yaw)*sx-math.sin(yaw)*sy)
    y=origin[1]-(math.sin(yaw)*sx+math.cos(yaw)*sy)
    req=f'name: "{MODEL}" position: {{x: {x} y: {y} z: {origin[2]-sz}}} orientation: {{z: {math.sin(yaw/2)} w: {math.cos(yaw/2)}}}'
    service('set_pose','gz.msgs.Pose',req)
    before=camera.snapshot()['sim_time'];deadline=time.monotonic()+20
    while time.monotonic()<deadline:
        pair=wait_pair(camera,10)
        if pair[0].timestamp>before+.12 and abs(pair[0].timestamp-pair[1].timestamp)<.0041:return pair
        time.sleep(.02)
    raise TimeoutError('no settled synchronized pair')


def system_sample(server):
    rows=subprocess.check_output(['ps','-eo','pid,ppid,rss','--no-headers'],text=True).splitlines()
    processes=[tuple(map(int,r.split())) for r in rows];owned={server.pid}
    for _ in range(8):owned.update(p for p,parent,_ in processes if parent in owned)
    ram=sum(rss for p,_,rss in processes if p in owned)/1024
    gpu=subprocess.run(['nvidia-smi','--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True)
    values=[float(v.strip()) for v in gpu.stdout.split(',')] if gpu.returncode==0 else [None,None]
    mem=dict((line.split(':')[0],int(line.split()[1])/1024) for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith(('MemTotal:','MemAvailable:')))
    return dict(owned_gazebo_process_rss_mib=ram,gpu_device_used_mib=values[0],gpu_device_utilization_pct=values[1],host_memory_mib=mem)


def render_benchmark(camera,server,seconds=5):
    start=time.monotonic();r0=camera.rgb_count;g0=camera.count;s0=camera.snapshot()['sim_time'];samples=[]
    while time.monotonic()-start<seconds:
        samples.append(system_sample(server));time.sleep(.5)
    elapsed=time.monotonic()-start;dt=camera.snapshot()['sim_time']-s0
    return dict(wall_seconds=elapsed,sim_seconds=dt,observed_RTF=dt/elapsed,
        received_rgb_fps_wall=(camera.rgb_count-r0)/elapsed,received_gt_fps_wall=(camera.count-g0)/elapsed,
        received_rgb_fps_sim=(camera.rgb_count-r0)/dt,
        note='actual sensor frames received headless; not GUI display FPS',system_samples=samples)


def live(camera,overlay,server,args,output):
    rk=camera.rgb_info;cal=output/'camera.json';cal.write_text(json.dumps(rk.calibration_json(),indent=2))
    backend=model_backend(args.live_source,cal,'cuda',args.allow_model_download)
    identity=model_identity(args.live_source,backend)
    import torch
    torch.cuda.reset_peak_memory_stats()
    worker=NeuralProvider(args.live_source,backend,rk.fingerprint)
    rows=[];seen=-1;start=time.monotonic();samples=[]
    r0=camera.rgb_count
    try:
        while time.monotonic()-start<args.live_seconds:
            worker.submit(camera.rgb_snapshot()['frame'])
            estimate=worker.latest()
            if worker.error:raise RuntimeError(worker.error)
            if estimate and estimate.index!=seen:
                seen=estimate.index
                rows.append(dict(index=seen,timestamp=estimate.timestamp,inference_s=estimate.latency_s,
                    receipt_to_completion_wall_s=estimate.processed-estimate.received,
                    observed_sim_age_s=camera.snapshot()['sim_time']-estimate.timestamp))
            if len(samples)<int((time.monotonic()-start)*2)+1:samples.append(system_sample(server))
            time.sleep(.01)
    finally:worker.close()
    duration=time.monotonic()-start
    report=dict(schema='stationary_live_realism_v1',qualification_report=False,no_flight=True,identity=identity,
        rows=rows,effective_consumed_fps_wall=len(rows)/duration,received_rgb_fps_wall=(camera.rgb_count-r0)/duration,
        dropped_pending_inputs=worker.dropped,native_overwrites=camera.rgb_snapshot()['transport_dropped'],system_samples=samples,
        process_peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
        torch_cuda_peak_allocated_mib=torch.cuda.max_memory_allocated()/1024**2,
        note='includes initial warmup; no GUI or recording load; original capture/receipt times retained')
    (output/'live.json').write_text(json.dumps(report,indent=2))


def capture(args):
    output=Path(args.output).resolve();output.mkdir(parents=True,exist_ok=False)
    if args.world is None:
        # Native Transport/rendering state is process-scoped. A fresh Python
        # process per world avoids repeated teardown/reinitialization races.
        merged=None
        for scene in SCENES:
            child=output/('run_'+scene)
            command=[sys.executable,'-B','-m',__spec__.name,'--px4-root',args.px4_root,
                '--output',str(child),'--world',scene,'--benchmark-seconds',str(args.benchmark_seconds)]
            for flag,values in [('--distances',args.distances),('--heights',args.heights)]:
                if values:command.extend([flag,*map(str,values)])
            subprocess.run(command,check=True)
            data=json.loads((child/'manifest.json').read_text())
            if merged is None:
                merged=dict(data,frames=[],scenes={})
                shutil.copyfile(child/'camera.json',output/'camera.json')
            elif data['rgb_intrinsics']!=merged['rgb_intrinsics'] or data['depth_intrinsics']!=merged['depth_intrinsics']:
                raise RuntimeError('camera changed between scenes')
            for frame in data['frames']:
                for key in ('rgb_path','reference_path','native_reference_path'):
                    frame[key]=child.name+'/'+frame[key]
                merged['frames'].append(frame)
            merged['scenes'].update(data['scenes'])
            (output/'manifest.json').write_text(json.dumps(merged,indent=2,allow_nan=False))
        print('All isolated scene children exited successfully; no flight commands.',flush=True)
        return
    settings=json.loads((PROJECT/'simulation/worlds/realistic/study.json').read_text())
    if args.distances:settings['distances_m']=args.distances
    if args.heights:settings['heights_m']=args.heights
    manifest=dict(schema='realistic_stationary_corpus_v1',qualification_report=False,no_flight=True,
        settings=settings,frames=[],scenes={})
    for scene in ([args.world] if args.world else SCENES):
        tree=ET.parse(PROJECT/f'simulation/worlds/realistic/{scene}.sdf')
        with session(args.px4_root,output/scene,tree) as (camera,overlay,server):
            pair=settle(camera,((-2 if args.preview else 4),0,1.5));rk,dk=pair[2:]
            (output/'camera.json').write_text(json.dumps(rk.calibration_json(),indent=2))
            manifest['rgb_intrinsics']=asdict(rk);manifest['depth_intrinsics']=asdict(dk)
            manifest['scenes'][scene]=dict(render=render_benchmark(camera,server,args.benchmark_seconds),
                split='held_out' if scene in settings['held_out'] else 'diagnostic')
            if args.live_source:
                live(camera,overlay,server,args,output/scene)
                continue
            if args.preview:
                try:
                    while True:
                        rgb=camera.rgb_snapshot()['frame']
                        cv2.imshow('Actual Gazebo RGB: '+scene+' (q closes owned server)',cv2.cvtColor(rgb.rgb,cv2.COLOR_RGB2BGR))
                        if cv2.waitKey(30)&255 in (27,ord('q')):break
                finally:cv2.destroyAllWindows()
                continue
            for height in settings['heights_m']:
                for distance in settings['distances_m']:
                    for view,yaw in enumerate(settings['yaws_rad']):
                        pair=settle(camera,(6-distance,0,height),yaw);rgb,gt,rk,dk=pair
                        stem=f'{scene}_h{height:g}_d{distance:g}_v{view}'
                        rgbpath=scene+'/'+stem+'_rgb.png';gtpath=scene+'/'+stem+'_gt.npy';native=scene+'/'+stem+'_native_gt.npy'
                        cv2.imwrite(str(output/rgbpath),cv2.cvtColor(rgb.rgb,cv2.COLOR_RGB2BGR))
                        np.save(output/gtpath,aligned_reference(gt.depth,dk,rk));np.save(output/native,gt.depth)
                        manifest['frames'].append(dict(id=stem,scene=scene,height_m=height,wall_axial_distance_m=distance,
                            yaw_rad=yaw,view=view,split=manifest['scenes'][scene]['split'],
                            lighting='dim' if scene=='corridor_dim' else 'normal',rgb_path=rgbpath,reference_path=gtpath,
                            native_reference_path=native,rgb_timestamp_s=rgb.timestamp,gt_timestamp_s=gt.timestamp,
                            pair_delta_s=abs(rgb.timestamp-gt.timestamp),camera_optical_origin=[6-distance,0,height]))
                        manifest['scenes'][scene]['camera_info_received']={key:camera.rgb_snapshot()[key] for key in ('rgb_info_received','depth_info_received')}
                        (output/'manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False))
                        print('Captured',stem,flush=True)
    print('All requested stationary scenes completed; no flight commands.',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--px4-root',required=True);p.add_argument('--output',required=True)
    p.add_argument('--world',choices=SCENES);p.add_argument('--preview',action='store_true')
    p.add_argument('--live-source',choices=['da3','metric3d']);p.add_argument('--live-seconds',type=float,default=15)
    p.add_argument('--distances',type=float,nargs='+');p.add_argument('--heights',type=float,nargs='+')
    p.add_argument('--benchmark-seconds',type=float,default=5)
    p.add_argument('--allow-model-download',action='store_true',help='explicit consent to existing cached-model constructors; they may fetch if caches are missing')
    a=p.parse_args()
    if (a.preview or a.live_source) and not a.world:p.error('preview/live require one --world')
    if a.preview and a.live_source:p.error('preview and live are separate benchmarks')
    if a.live_source and not a.allow_model_download:p.error('live models require explicit --allow-model-download constructor permission; preserve caches / offline settings')
    capture(a)
