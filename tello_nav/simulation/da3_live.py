"""Detailed stationary RGB->DA3->controller timing. No command adapter exists."""
import argparse
from collections import OrderedDict
import json
from pathlib import Path
import resource
import threading
import time
import xml.etree.ElementTree as ET

import numpy as np

from tello_nav.controller import ControllerConfig,ReactiveController
from tello_nav.replay.da3_optimized import optimized_provider
from .da3_study import CONFIGS,ROOT,dump
from .depth_provider import model_backend,model_identity,NeuralProvider
from .realism_capture import session,settle,system_sample


class ObservedBackend:
    def __init__(self,backend):
        self.backend=backend;self.arrivals=OrderedDict();self.completed=OrderedDict()
    def submit_observation(self,frame,sim_time):
        if frame.index not in self.arrivals:
            self.arrivals[frame.index]=dict(received=frame.received,decoded=frame.decoded,
                submitted=time.monotonic(),submit_sim_time=sim_time,capture_sim=frame.timestamp)
            while len(self.arrivals)>128:self.arrivals.popitem(last=False)
    def predict(self,frame):
        import torch
        start=time.monotonic();arrival=self.arrivals[frame.index].copy()
        wrapper=self.backend.model;api=wrapper.api if hasattr(wrapper,'api') else wrapper.model
        begin_event=torch.cuda.Event(enable_timing=True);end_event=torch.cuda.Event(enable_timing=True)
        before=api.model.register_forward_pre_hook(lambda *unused:begin_event.record())
        after=api.model.register_forward_hook(lambda *unused:end_event.record())
        try:depth=self.backend.predict(frame)
        finally:before.remove();after.remove()
        end=time.monotonic()
        self.completed[frame.index]=dict(arrival,inference_started=start,inference_ended=end,
            inference_wall_s=end-start,model_GPU_elapsed_s=begin_event.elapsed_time(end_event)/1000.,
            queue_wait_s=start-arrival['submitted'],receipt_to_submit_s=arrival['submitted']-arrival['received'],
            native_to_python_decoded_s=None if arrival['decoded'] is None else arrival['decoded']-arrival['received'],
            preprocessing_stages=getattr(self.backend.model,'last_timing',{}).copy())
        while len(self.completed)>128:self.completed.popitem(last=False)
        return depth


def run(args):
    out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    selection=json.loads((ROOT/'selection.json').read_text());chosen=args.control_config or selection['config']
    scene=Path('simulation/worlds/da3_protocol/validation_office.sdf')
    report=dict(schema='da3_stationary_live_timing_v1',qualification_report=False,no_command_adapter=True,
        locked_research_choice=selection['config'],timing_control_only=bool(args.control_config),
        acquisition_before_native_wall_latency=None,
        acquisition_note='Gazebo header is SIM time; pre-native receipt WALL latency is not directly observable. Do not invent a wall capture timestamp.',
        profile=dict(rgb_fps_sim=30,target_RTF=.25),runs=[])
    with session(args.px4_root,out/'server',ET.parse(scene),fps=30) as (camera,overlay,server):
        rgb,gt,rk,dk=settle(camera,(3.8,0,1.4))
        cal=out/'camera.json';cal.write_text(json.dumps(rk.calibration_json(),indent=2))
        original=model_backend('da3',cal,'cuda',True)
        providers={'baseline':original,chosen:optimized_provider(original,CONFIGS[chosen])}
        resources=[];stop=threading.Event()
        def sample():
            while not stop.is_set():
                resources.append(system_sample(server));stop.wait(1.)
        sampler=threading.Thread(target=sample,daemon=True);sampler.start()
        cfg=ControllerConfig(**json.loads(Path('simulation/configs/x500.json').read_text())['controller'])
        try:
            for repeat in range(args.repeats):
                # Alternate order to reduce always-warm / always-first bias.
                order=['baseline',chosen] if repeat%2==0 else [chosen,'baseline']
                for name in order:
                    backend=providers[name];observed=ObservedBackend(backend)
                    import torch
                    torch.cuda.reset_peak_memory_stats();resource_start=len(resources)
                    worker=NeuralProvider('da3',observed,rk.fingerprint)
                    clock=0.;controller=ReactiveController(cfg,clock=lambda:clock)
                    start=time.monotonic();rows=[];last=-1;rgb_start=camera.rgb_count
                    try:
                        while time.monotonic()-start<args.seconds:
                            f=camera.rgb_snapshot()['frame'];snapshot=camera.snapshot()
                            observed.submit_observation(f,snapshot['sim_time']);worker.submit(f)
                            if worker.error:raise RuntimeError(worker.error)
                            e=worker.latest()
                            if e is not None and e.index!=last:
                                last=e.index;clock=camera.snapshot()['sim_time'];before=time.monotonic()
                                command=controller.compute(e.depth,e.timestamp,telemetry=dict(speed_mps=0.,timestamp=clock,reliable=True))
                                after=time.monotonic();detail=observed.completed.pop(e.index)
                                rows.append(dict(detail,index=e.index,capture_sim_time=e.timestamp,
                                    processed_monotonic=e.processed,receipt_to_completion_s=e.processed-e.received,
                                    receipt_to_decision_s=after-e.received,decision_CPU_s=after-before,
                                    observed_capture_age_SIM_s=clock-e.timestamp,controller_state=command.state,
                                    forward_request=command.forward_backward,
                                    telemetry='known stationary camera, speed zero; not aircraft telemetry; request NOT dispatched'))
                            time.sleep(.002)
                    finally:worker.close()
                    elapsed=time.monotonic()-start;warm=rows[2:]
                    metrics={}
                    for field in ('inference_wall_s','model_GPU_elapsed_s','queue_wait_s','receipt_to_submit_s','native_to_python_decoded_s','receipt_to_completion_s','receipt_to_decision_s','decision_CPU_s','observed_capture_age_SIM_s'):
                        values=[r[field] for r in warm if r[field] is not None]
                        metrics[field]={f'p{q}':float(np.percentile(values,q)) for q in (50,95,99)}
                    report['runs'].append(dict(config=name,repeat=repeat,identity=model_identity('da3',backend),rows=rows,
                        warm_percentiles=metrics,effective_FPS_wall=len(rows)/elapsed,
                        received_RGB_FPS_wall=(camera.rgb_count-rgb_start)/elapsed,dropped_pending=worker.dropped,
                        torch_peak_allocated_mib=torch.cuda.max_memory_allocated()/1024**2,
                        process_peak_RSS_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                        resources=resources[resource_start:],
                        freshness_150ms_pass=bool(len(warm)>=5 and metrics['receipt_to_completion_s']['p95']<=.15),
                        effective_FPS_5_pass=len(rows)/elapsed>=5.))
                    report['resource_samples']=resources;dump(out/'report.json',report)
                    print('LIVE',name,repeat,'age P95',metrics['receipt_to_completion_s']['p95'],flush=True)
        finally:stop.set();sampler.join(timeout=3)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--px4-root',required=True);p.add_argument('--output',required=True)
    p.add_argument('--seconds',type=float,default=12);p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--control-config',choices=['fast504'],help='predeclared lossless native-resolution timing control; does not reselect the locked test candidate')
    run(p.parse_args())
