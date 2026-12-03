"""Opt-in integration test: real Gazebo + PX4 communication, NEVER arms."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import json


@unittest.skipUnless(os.environ.get('AI_PROJECT_SITL_SMOKE')=='1', 'requires running real Gazebo/PX4 SITL')
class LiveSmoke(unittest.TestCase):
    def test_sensor_and_telemetry(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory)/'smoke.json'
            result = subprocess.run([sys.executable,'-B','-m','tello_nav.simulation.runner',
                '--simulation-only','--px4-root',os.environ['PX4_ROOT'],
                '--px4-pid',os.environ['PX4_PID'],'--smoke','--output',str(log)],
                capture_output=True,text=True,timeout=65)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            data = json.loads(log.read_text())
            self.assertTrue(data['metadata']['summary']['success'])
            self.assertFalse(data['metadata']['summary']['armed'])


@unittest.skipUnless(os.environ.get('AI_PROJECT_RGB_SMOKE')=='1', 'requires actual rendered Gazebo RGB/depth')
class LiveRGBSmoke(unittest.TestCase):
    def test_real_rgb_pair_calibration_and_independent_gt(self):
        from tello_nav.simulation.rgb_camera import GazeboRGBDCamera, aligned_reference
        from tello_nav.simulation.perception import wait_pair
        import numpy as np
        camera=GazeboRGBDCamera(model=os.environ.get('AI_PROJECT_RGB_MODEL','x500_depth_0'))
        try:
            rgb,gt,rgb_k,depth_k=wait_pair(camera,30)
            self.assertEqual(rgb.rgb.dtype,np.uint8)
            self.assertEqual(rgb.rgb.shape,(rgb_k.height,rgb_k.width,3))
            self.assertLessEqual(abs(rgb.timestamp-gt.timestamp),.021)
            aligned=aligned_reference(gt.depth,depth_k,rgb_k)
            self.assertEqual(aligned.shape,rgb.rgb.shape[:2])
            self.assertGreater(np.isfinite(aligned).mean(),.9)
            # Independent wall range check belongs ONLY to this rendered diagnostic.
            if os.environ.get('AI_PROJECT_RGB_MODEL')=='rgb_probe':
                self.assertAlmostEqual(float(np.median(aligned[:aligned.shape[0]//2])),5.98767,delta=.03)
        finally:
            camera.close()


@unittest.skipUnless(os.environ.get('AI_PROJECT_NEURAL_SMOKE') in {'da3','metric3d'},
                     'requires actual pretrained weights, CUDA and running X500/PX4; NEVER arms')
class LiveNeuralSmoke(unittest.TestCase):
    def test_actual_neural_provider_and_px4_without_flight(self):
        source=os.environ['AI_PROJECT_NEURAL_SMOKE']
        with tempfile.TemporaryDirectory() as directory:
            log=Path(directory)/'neural.json'
            command=[sys.executable,'-B','-m','tello_nav.simulation.runner','--simulation-only',
                '--px4-root',os.environ['PX4_ROOT'],'--px4-pid',os.environ['PX4_PID'],
                '--depth-source',source,'--device','cuda','--allow-model-download','--smoke','--output',str(log)]
            if os.environ.get('AI_PROJECT_RGB_RIG'):
                command+=['--camera-rig',os.environ['AI_PROJECT_RGB_RIG']]
            result=subprocess.run(command,capture_output=True,text=True,timeout=120)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            data=json.loads(log.read_text())['metadata']
            self.assertTrue(data['summary']['success'])
            self.assertFalse(data['summary']['armed'])
            self.assertEqual(data['depth_source'],source)
            self.assertTrue(data['model_identity']['checkpoint_sha256'])
            self.assertEqual(data['startup_evidence']['selected_depth_source'],source)
            calibration=json.loads(log.with_suffix('.camera.json').read_text())
            self.assertEqual(data['startup_evidence']['selected_depth_shape'],list(reversed(calibration['size'])))
