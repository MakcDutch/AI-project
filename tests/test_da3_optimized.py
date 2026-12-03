"""Contract tests use explicit fake tensors; actual CUDA evidence is separate."""
import importlib.util
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

from tello_nav.replay.da3_optimized import DA3Config,OptimizedDA3,ConfiguredDA3Provider
from tello_nav.replay.model_provider import CameraCalibration
from tello_nav.simulation.rgb_camera import RGBFrame
from tello_nav.simulation.depth_provider import NeuralProvider
from tello_nav.simulation import da3_study
from tello_nav.simulation.da3_live import ObservedBackend


class DA3ProtocolTests(unittest.TestCase):
    def test_reject_relative_checkpoint_and_unsupported_configuration(self):
        with self.assertRaises(ValueError):DA3Config(350)
        with self.assertRaises(ValueError):DA3Config(path='array_api',precision='fp16')
        with self.assertRaises(ValueError):OptimizedDA3(NS(model_name='da3-small'))

    def test_whole_scene_splits_do_not_reuse_historical_environments(self):
        d=json.loads(Path('simulation/worlds/da3_protocol/frozen_scenes.json').read_text())
        self.assertFalse(set(d['validation'])&set(d['test']))
        self.assertFalse(set(d['validation']+d['test'])&{'wall_plain','wall_textured','warehouse','courtyard','corridor_empty','corridor_detailed','corridor_dim'})

    def test_test_capture_is_sealed_before_selection_without_starting_server(self):
        with tempfile.TemporaryDirectory() as directory,patch.object(da3_study,'ROOT',Path(directory)),patch.object(da3_study,'session') as server:
            with self.assertRaises(PermissionError):da3_study.capture(NS(split='test'))
            server.assert_not_called()

    def test_decode_timestamp_never_refreshes_old_original_receipt(self):
        class Backend:
            def predict(self,f):return np.ones((8,8),dtype='f4')
        now=time.monotonic();f=RGBFrame(1,10.,now-1,np.zeros((8,8,3),dtype='u1'),decoded=now)
        p=NeuralProvider('da3',Backend(),'test')
        try:
            p.submit(f);deadline=time.monotonic()+2
            while p.latest() is None and time.monotonic()<deadline:time.sleep(.01)
            self.assertEqual(p.latest().received,now-1)
            self.assertEqual(p.latest().timestamp,10.)
        finally:p.close()

    def test_timing_records_are_bounded_and_duplicate_submission_is_not_refreshed(self):
        b=ObservedBackend(NS())
        f=RGBFrame(1,10.,time.monotonic()-1,np.zeros((2,2,3),dtype='u1'))
        b.submit_observation(f,10.);first=b.arrivals[1]['submitted'];b.submit_observation(f,11.)
        self.assertEqual(b.arrivals[1]['submitted'],first)
        for i in range(2,200):b.submit_observation(RGBFrame(i,10.+i,time.monotonic(),f.rgb),10.+i)
        self.assertEqual(len(b.arrivals),128)


@unittest.skipUnless(importlib.util.find_spec('torch'),'optional tensor tests need Torch')
class DA3TransformTests(unittest.TestCase):
    def api(self):
        import torch
        class API(torch.nn.Module):
            model_name='da3metric-large'
            def __init__(self):super().__init__();self.model=torch.nn.Linear(1,1);self.received=None
            def input_processor(self,images,**kwargs):
                self.received=images[0].copy();self.kwargs=kwargs
                return torch.zeros((1,3,14,28)),None,None
            def forward(self,images,export_feat_layers=None):
                assert export_feat_layers==[]
                return {'depth':torch.full((1,1,14,28),6.)}
        return API()

    def test_official_processor_path_metric_scaling_shape_and_RGB_immutability(self):
        api=self.api();model=OptimizedDA3(api);rgb=np.zeros((20,40,3),dtype='u1');rgb[:]=[201,99,17]
        before=rgb.copy();p=model.predict(rgb,100.)
        np.testing.assert_allclose(p,1.4,rtol=1e-6);self.assertEqual(p.shape,(20,40))
        np.testing.assert_array_equal(api.received,before);np.testing.assert_array_equal(rgb,before)
        self.assertTrue(api.kwargs['sequential']);self.assertEqual(api.kwargs['process_res_method'],'upper_bound_resize')

    def test_configuration_is_in_identity_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory)/'camera.json';p.write_text(json.dumps(dict(size=[40,20],K=[[100,0,20],[0,100,10],[0,0,1]],dist=[])))
            cal=CameraCalibration(p)
            a=ConfiguredDA3Provider(OptimizedDA3(self.api(),DA3Config(336)),cal,kind='da3')
            b=ConfiguredDA3Provider(OptimizedDA3(self.api(),DA3Config(504)),cal,kind='da3')
            self.assertNotEqual(a.metadata()['inference_configuration'],b.metadata()['inference_configuration'])
