"""Actual stationary CUDA/transport/guard timing; optional owned GUI recording.

No PX4, telemetry client or command adapter is constructed. Only generated
static-camera worlds are used. GUI/recorder cleanup targets owned processes.
"""
import argparse
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import time
import xml.etree.ElementTree as ET

import numpy as np

from tello_nav.controller import ControllerConfig,ReactiveController
from tello_nav.replay.obstacle_guard import detect
from .da3_live import ObservedBackend
from .da3_study import dump
from .depth_provider import model_backend,NeuralProvider
from .realism_capture import session,settle
from .obstacle_study import ROOT,verify


def windows():
    s=subprocess.check_output(['xwininfo','-root','-tree'],text=True,stderr=subprocess.STDOUT)
    return set(re.findall(r'(0x[0-9a-f]+)',s))


def owned_window(gui,before):
    # Select by the new process group's X11 PID, not a translated/changed title.
    owned={int(pid) for pid,group in (line.split() for line in subprocess.check_output(['ps','-eo','pid,pgid','--no-headers'],text=True).splitlines()) if int(group)==gui.pid}
    candidates=[]
    for wid in windows()-before:
        p=subprocess.run(['xprop','-id',wid,'_NET_WM_PID'],text=True,capture_output=True)
        pid=re.search(r'=\s*(\d+)',p.stdout)
        if not pid or int(pid[1]) not in owned:continue
        info=subprocess.run(['xwininfo','-id',wid],text=True,capture_output=True).stdout
        width=re.search(r'Width:\s*(\d+)',info);height=re.search(r'Height:\s*(\d+)',info)
        if width and height and int(width[1])>=640 and int(height[1])>=400:candidates.append((int(width[1])*int(height[1]),wid))
    return max(candidates)[1] if candidates else None


def close_owned(p):
    if p is not None and p.poll() is None:
        os.killpg(p.pid,signal.SIGTERM)
        try:p.wait(timeout=8)
        except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()


def run(args):
    verify();out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    selected=json.loads((ROOT/'selection.json').read_text())['variant']
    # Include the predeclared combined stress/control even when selection rejects
    # it. Timing cannot make an accuracy-rejected guard eligible for flight.
    variants=list(dict.fromkeys(['baseline',selected,'combined']))
    report=dict(qualification_report=False,flight=False,no_command_adapter=True,
        profile=dict(camera_SIM_fps=30,target_RTF=.25),gui_recording_requested=args.gui_record,
        acquisition_before_native_wall_s=None,runs=[])
    gui=rec=None;log_gui=log_rec=None
    try:
        with session(args.px4_root,out/'server',ET.parse('simulation/worlds/obstacle_safety/panel_gallery.sdf'),fps=30) as (camera,overlay,server):
            rgb,gt,rk,dk=settle(camera,(2.2,0,1.6));dump(out/'camera.json',rk.calibration_json())
            if args.gui_record:
                before=windows();env=dict(os.environ);env['QT_QPA_PLATFORM']='xcb'
                # Importing the OpenCV wheel exports its private Qt plugin path;
                # Gazebo uses the system Qt build, so do not mix those plugins.
                for key in ('QT_QPA_PLATFORM_PLUGIN_PATH','QT_PLUGIN_PATH','QT_QPA_FONTDIR'):
                    if '/cv2/' in env.get(key,''):env.pop(key)
                log_gui=(out/'gui.log').open('w')
                gui=subprocess.Popen(['gz','sim','-g','--gui-config','simulation/configs/demo_gui.config'],env=env,
                    stdout=log_gui,stderr=subprocess.STDOUT,start_new_session=True)
                deadline=time.monotonic()+35;wid=None
                while time.monotonic()<deadline and gui.poll() is None:
                    wid=owned_window(gui,before)
                    if wid:break
                    time.sleep(.2)
                if wid is None:raise RuntimeError('no owned Gazebo X11 window >=640x400 within 35 seconds; recording not started')
                time.sleep(3)
                subprocess.run(['ffmpeg','-y','-loglevel','error','-f','x11grab','-window_id',wid,
                    '-i',os.environ['DISPLAY'],'-frames:v','1',str(out/'gui.png')],check=True,timeout=15)
                log_rec=(out/'recording.log').open('w')
                rec=subprocess.Popen(['ffmpeg','-y','-loglevel','warning','-f','x11grab','-window_id',wid,
                    '-framerate','30','-i',os.environ['DISPLAY'],'-an','-c:v','libx264','-preset','veryfast',
                    '-crf','23','-vf','pad=ceil(iw/2)*2:ceil(ih/2)*2','-pix_fmt','yuv420p',str(out/'recording.mp4')],
                    stdout=log_rec,stderr=subprocess.STDOUT,start_new_session=True)
                report['owned_gui_window_id']=wid
            original=model_backend('da3',out/'camera.json','cuda',True,da3_config='fast504')
            cfg=ControllerConfig(**json.loads(Path('simulation/configs/x500.json').read_text())['controller'])
            for repeat in range(args.repeats):
                order=variants if repeat%2==0 else list(reversed(variants))
                for variant in order:
                    observer=ObservedBackend(original);worker=NeuralProvider('da3',observer,rk.fingerprint)
                    clock=0.;controller=ReactiveController(cfg,clock=lambda:clock);start=time.monotonic();rows=[];last=-1
                    try:
                        while time.monotonic()-start<args.seconds:
                            if gui is not None and (gui.poll() is not None or rec.poll() is not None):raise RuntimeError('GUI/recording exited during benchmark')
                            frame=camera.rgb_snapshot()['frame'];observer.submit_observation(frame,camera.snapshot()['sim_time']);worker.submit(frame)
                            if worker.error:raise RuntimeError(worker.error)
                            e=worker.latest()
                            if e is not None and e.index!=last:
                                last=e.index;clock=camera.snapshot()['sim_time'];before=time.monotonic();decision=detect(e.depth,variant);after=time.monotonic()
                                cmd=controller.compute(np.full(e.depth.shape,np.nan,dtype='f4') if decision.veto else e.depth,e.timestamp)
                                end=time.monotonic();detail=observer.completed.pop(e.index)
                                rows.append(dict(detail,index=e.index,capture_SIM_s=e.timestamp,
                                    receipt_to_completion_wall_s=e.processed-e.received,
                                    receipt_to_decision_wall_s=end-e.received,
                                    guard_wall_s=after-before,controller_wall_s=end-after,
                                    actual_SIM_capture_age_s=clock-e.timestamp,guard_veto=decision.veto,
                                    computed_state=cmd.state,forward_request=cmd.forward_backward,command_dispatched=False))
                            time.sleep(.002)
                    finally:worker.close()
                    elapsed=time.monotonic()-start;warm=rows[2:]
                    metrics={k:{f'p{q}':float(np.percentile([r[k] for r in warm],q)) for q in (50,95,99)} for k in
                        ('receipt_to_completion_wall_s','receipt_to_decision_wall_s','guard_wall_s','controller_wall_s','queue_wait_s','inference_wall_s')}
                    report['runs'].append(dict(variant=variant,repeat=repeat,rows=rows,warm_percentiles=metrics,
                        effective_FPS_wall=len(rows)/elapsed,dropped_pending=worker.dropped,
                        passes_receipt_150ms_P95=metrics['receipt_to_completion_wall_s']['p95']<=.15))
                    dump(out/'report.json',report);print('LIVE',variant,repeat,metrics['receipt_to_decision_wall_s'],flush=True)
    finally:
        close_owned(rec);close_owned(gui)
        if log_gui:log_gui.close()
        if log_rec:log_rec.close()
        report['owned_gui_returncode']=gui.returncode if gui else None;report['owned_recorder_returncode']=rec.returncode if rec else None
        dump(out/'report.json',report)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--px4-root',required=True);p.add_argument('--output',required=True)
    p.add_argument('--gui-record',action='store_true');p.add_argument('--seconds',type=float,default=12);p.add_argument('--repeats',type=int,default=3)
    a=p.parse_args()
    if not 3<=a.seconds<=60 or not 1<=a.repeats<=5:p.error('bounded 3..60s /1..5 repeats required')
    run(a)
