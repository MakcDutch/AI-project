"""Contract, registration and failure tests; model stubs are NOT neural evidence."""
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace as NS
import unittest

import numpy as np

from tello_nav.simulation.rgb_camera import decode_rgb, Intrinsics, RGBFrame, aligned_reference
from tello_nav.simulation.depth_provider import (Estimate, NeuralProvider, GroundTruthProvider,
    validate_prediction, validate_navigation_report, navigation_eligible)
from tello_nav.simulation.perception import metrics
from tello_nav.simulation.safety_monitor import SafetyMonitor, Velocity
from tello_nav.simulation import demo


def message(data, width=2, height=1, step=6, fmt=3):
    return NS(width=width,height=height,step=step,pixel_format_type=fmt,data=data,
              header=NS(stamp=NS(sec=10,nsec=250000000)))


def intrinsic(w=2,h=2,f=2):
    return Intrinsics(w,h,(f,0,w/2,0,f,h/2,0,0,1))


class RGBTests(unittest.TestCase):
    def test_rgb_bgr_alpha_stride_and_capture_time(self):
        for fmt,data,step in [(3,bytes([1,2,3,4,5,6,99,99]),8),
                             (8,bytes([3,2,1,6,5,4]),6),
                             (4,bytes([1,2,3,255,4,5,6,255]),8),
                             (5,bytes([3,2,1,255,6,5,4,255]),8)]:
            rgb,stamp=decode_rgb(message(data,step=step,fmt=fmt))
            np.testing.assert_array_equal(rgb,[[[1,2,3],[4,5,6]]])
            self.assertEqual(stamp,10.25)
            self.assertTrue(rgb.flags.c_contiguous)

    def test_reject_bad_encoding_size_bytes_and_time(self):
        from copy import deepcopy
        good=message(bytes(6))
        for name,value in [('pixel_format_type',13),('step',5),('data',b''),('width',0)]:
            m=deepcopy(good);setattr(m,name,value)
            with self.assertRaises(ValueError): decode_rgb(m)
        good.header.stamp.nsec=-1
        with self.assertRaises(ValueError): decode_rgb(good)

    def test_intrinsics_reject_nonfinite_distortion_and_zero_focal(self):
        with self.assertRaises(ValueError): intrinsic(f=0)
        m=NS(width=2,height=2,distortion=NS(k=[.1]),intrinsics=NS(k=intrinsic().k))
        with self.assertRaises(ValueError): Intrinsics.from_message(m)

    def test_projection_uses_fov_not_naive_resize(self):
        gt=np.arange(16,dtype='f4').reshape(4,4)+1
        k=intrinsic(4,4,2)
        np.testing.assert_equal(aligned_reference(gt,k,k),gt)
        narrow=Intrinsics(2,2,(2,0,1,0,2,1,0,0,1))
        # Same focal in pixels, half width: samples the center, NOT whole-image resizing.
        np.testing.assert_equal(aligned_reference(gt,k,narrow),gt[1:3,1:3])
        wide=intrinsic(8,8,2)
        aligned=aligned_reference(gt,k,wide)
        self.assertTrue(np.isnan(aligned[0,0]))

    def test_metrics_do_not_rescale_or_fill_holes(self):
        g=np.array([[2,4],[np.nan,8]],dtype='f4');p=2*g;p[0,0]=np.nan
        m=metrics(p,g)
        self.assertEqual(m['AbsRel'],1.)
        self.assertEqual(m['median_scale_ratio'],2.)
        self.assertAlmostEqual(m['paired_coverage'],2/3)
        with self.assertRaises(ValueError): metrics(p,g[:1])


class ProviderTests(unittest.TestCase):
    def frame(self,index):
        return RGBFrame(index,10+index*.01,time.monotonic(),np.zeros((8,8,3),dtype='u1'))

    def test_estimate_rejects_relative_units_and_shape(self):
        estimate=Estimate(1,10.,time.monotonic()-1,np.ones((8,8),dtype='f4'),time.monotonic(),.2,'da3',1.)
        with self.assertRaises(ValueError): replace(estimate,units='relative')
        with self.assertRaises(ValueError): validate_prediction(np.ones((3,3)),(8,8))
        x=np.array([[0,np.inf],[-1,np.nan]],dtype='f4')
        self.assertTrue(np.isnan(validate_prediction(x,x.shape)).all())

    def test_neural_source_never_uses_gt_and_keeps_capture_age(self):
        class Backend:
            def predict(self,frame): return np.full((8,8),3.7,dtype='f4')
        f=self.frame(1);p=NeuralProvider('da3',Backend(),'camera')
        try:
            p.submit(f)
            deadline=time.monotonic()+2
            while p.latest() is None and time.monotonic()<deadline: time.sleep(.01)
            e=p.latest();self.assertIsNotNone(e)
            self.assertEqual(e.timestamp,f.timestamp);self.assertEqual(e.received,f.received)
            self.assertEqual(e.source,'da3');self.assertAlmostEqual(float(e.depth[0,0]),3.7,places=5)
            self.assertEqual(e.calibration_id,'camera')
        finally: p.close()

    def test_bounded_queue_drops_intermediate_inputs(self):
        entered,release=threading.Event(),threading.Event();seen=[]
        class Backend:
            def predict(self,frame):
                seen.append(frame.index);entered.set();release.wait(2)
                return np.ones((8,8),dtype='f4')
        p=NeuralProvider('metric3d',Backend(),'camera')
        try:
            p.submit(self.frame(1));self.assertTrue(entered.wait(1))
            for i in range(2,20): p.submit(self.frame(i))
            self.assertEqual(p.dropped,17)
            release.set();deadline=time.monotonic()+2
            while (p.latest() is None or p.latest().index!=19) and time.monotonic()<deadline: time.sleep(.01)
            self.assertEqual(seen,[1,19])
        finally: release.set();p.close()

    def test_inference_exception_latches_no_prediction(self):
        class Backend:
            def predict(self,frame): raise RuntimeError('GPU failed')
        p=NeuralProvider('da3',Backend(),'camera')
        try:
            p.submit(self.frame(1));deadline=time.monotonic()+2
            while p.error is None and time.monotonic()<deadline: time.sleep(.01)
            self.assertIn('GPU failed',p.error);self.assertIsNone(p.latest())
        finally:p.close()

    def test_no_moving_gate_for_slow_or_bad_scale(self):
        rows=[dict(metrics=dict(paired_coverage=1.,AbsRel=.1,median_scale_ratio=1.1),
                   sector_coverage_ok=True,receipt_to_completion_wall_s=.05,
                   started_monotonic_s=i*.1,completed_monotonic_s=i*.1+.05) for i in range(5)]
        self.assertTrue(navigation_eligible(rows))
        rows[0]['receipt_to_completion_wall_s']=1.
        self.assertFalse(navigation_eligible(rows))
        rows[0]['receipt_to_completion_wall_s']=.05;rows[1]['metrics']['median_scale_ratio']=2.
        self.assertFalse(navigation_eligible(rows))
        with self.assertRaisesRegex(ValueError,'requires --perception-report'):
            validate_navigation_report(None,'da3','camera',{'checkpoint_sha256':{}},{})

    def test_stale_capture_stops_even_with_recent_processing(self):
        monitor=SafetyMonitor()
        applied,event=monitor.check(Velocity(.45),now=100.,sensor_received=99.,telemetry_received=100.,
            command_received=100.,connected=True,altitude=1.5,travel=1.,clearance=4.)
        self.assertEqual(applied,Velocity());self.assertIn('timeout',event)

    def test_demo_model_and_scenario_flags_reach_existing_runner(self):
        opts=NS(depth_source='metric3d',experiment='stale',device='cuda',
                allow_model_download=True,perception_report='report.json')
        command=demo.runner_command({'root':'/tmp/px4','px4':{'pid':123}},options=opts)
        for flag,value in [('--depth-source','metric3d'),('--experiment','stale'),('--device','cuda')]:
            self.assertEqual(command[command.index(flag)+1],value)
        self.assertIn('--simulation-only',command)


if __name__=='__main__':unittest.main()


class PairingTests(unittest.TestCase):
    def camera(self):
        from collections import deque
        from tello_nav.simulation.rgb_camera import GazeboRGBDCamera
        from tello_nav.simulation.gazebo_camera import DepthFrame
        c=object.__new__(GazeboRGBDCamera)
        c.lock=threading.Lock();c.rgb_error=c.fault=None
        c.rgb_info=c.depth_info=intrinsic()
        c.rgb_frames=deque([RGBFrame(1,10.,100.,np.zeros((2,2,3),dtype='u1'))],maxlen=8)
        c.depth_frames=deque([DepthFrame(1,10.,100.,np.ones((2,2),dtype='f4'))],maxlen=16)
        return c

    def test_pair_rejects_mismatched_capture_stamp_and_reset(self):
        c=self.camera();self.assertIsNotNone(c.pair())
        self.assertIsNone(c.pair(at=9.))
        c.depth_frames[0]=replace(c.depth_frames[0],timestamp=10.02)
        self.assertIsNone(c.pair(tolerance=.004))
        self.assertIsNotNone(c.pair())  # Independent 30 Hz sensors may have different phases.
        c.fault='clock reset'
        with self.assertRaisesRegex(ValueError,'clock reset'): c.pair()

    def test_camera_info_dimensions_are_enforced(self):
        c=self.camera();c.rgb_info=intrinsic(3,3)
        with self.assertRaisesRegex(ValueError,'dimensions'): c.pair()

    def test_rgb_transport_fault_is_latched(self):
        c=self.camera();c.rgb_count=1
        c._rgb(message(bytes(6)))  # shape changes from 2x2 to 1x2
        self.assertIn('dimensions changed',c.rgb_error)
        self.assertEqual(len(c.rgb_frames),0)


class CameraOverlayTests(unittest.TestCase):
    def test_rgb_settings_preserve_reference_sensor_and_upstream_source(self):
        import xml.etree.ElementTree as ET
        from tello_nav.simulation.camera_config import camera_overlay
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);source=root/'Tools/simulation/gz/models/OakD-Lite';source.mkdir(parents=True)
            sdf='''<sdf version="1.9"><model name="OakD-Lite"><link name="camera_link">
            <sensor name="IMX214" type="camera"><pose>0 0 0 0 0 0</pose><update_rate>30</update_rate>
            <camera><horizontal_fov>1.204</horizontal_fov><image><width>1920</width><height>1080</height></image></camera></sensor>
            <sensor name="StereoOV7251" type="depth_camera"><pose>0 0 0 0 0 0</pose><update_rate>30</update_rate>
            <camera><horizontal_fov>1.274</horizontal_fov><image><width>640</width><height>480</height></image></camera></sensor>
            </link></model></sdf>'''
            (source/'model.sdf').write_text(sdf);(source/'model.config').write_text('<model/>')
            overlay=Path(camera_overlay(root,root/'overlay',640,360,15))
            t=ET.parse(overlay/'OakD-Lite/model.sdf')
            self.assertEqual(t.findtext(".//sensor[@name='IMX214']/camera/image/width"),'640')
            self.assertEqual(t.findtext(".//sensor[@name='IMX214']/update_rate"),'15')
            self.assertEqual(t.findtext(".//sensor[@name='StereoOV7251']/update_rate"),'30')
            self.assertEqual((source/'model.sdf').read_text(),sdf)


class NativeBoundaryTests(unittest.TestCase):
    def test_partial_ipc_reads_and_truncation(self):
        from tello_nav.simulation.native_camera import read_exact
        from io import BytesIO
        class Chunks(BytesIO):
            def read(self,n):return super().read(min(2,n))
        self.assertEqual(read_exact(Chunks(b'abcdef'),6),b'abcdef')
        with self.assertRaises(EOFError):read_exact(Chunks(b'ab'),3)

    def test_rgb_keeps_native_receipt_before_pipe_queue_delay(self):
        from collections import deque
        from tello_nav.simulation.rgb_camera import GazeboRGBDCamera
        c=object.__new__(GazeboRGBDCamera);c.lock=threading.Lock()
        c.rgb_frames=deque(maxlen=8);c.rgb_count=0;c.rgb_error=None
        c._rgb(message(bytes([1,2,3,4,5,6])),received=10.)
        self.assertEqual(c.rgb_frames[-1].received,10.)
        self.assertEqual(c.rgb_frames[-1].timestamp,10.25)
