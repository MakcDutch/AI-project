"""CPU research-guard tests; not evidence of neural model accuracy."""
import tempfile
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from tello_nav.replay.obstacle_guard import detect,GuardedProvider,VARIANTS
from tello_nav.replay.runner import ReplayRunner,ReplayConfig
from tello_nav.replay.video import Frame
from tello_nav.controller import ControllerConfig
from tello_nav.simulation import obstacle_study


class ObstacleGuardTests(unittest.TestCase):
    def test_no_statistic_in_original_ROI_recovers_absent_metric_signal(self):
        depth=np.full((90,120),2.3,dtype='f4')
        for name in VARIANTS:
            self.assertFalse(detect(depth,name).veto,name)

    def test_margin_is_explicit_threshold_ablation(self):
        d=np.full((90,120),2.,dtype='f4')
        self.assertFalse(detect(d,'components').veto)
        self.assertTrue(detect(d,'margin').veto)
        self.assertFalse(detect(d,'without_margin').veto)

    def test_multiscale_uses_explicit_expanded_geometry(self):
        d=np.full((90,120),4.,dtype='f4');d[80:,45:75]=1.
        self.assertFalse(detect(d,'components').veto)
        self.assertTrue(detect(d,'multiscale').veto)
        self.assertFalse(detect(d,'without_multiscale').veto)

    def test_coherent_guard_does_not_mutate_source_or_suppress_thin_pixel_baseline(self):
        d=np.full((90,120),4.,dtype='f4');d[40,60]=.5;before=d.copy()
        class Provider:
            name='unit_fixture'
            def predict(self,frame):return d
        frames=[Frame(i,i*.1,np.zeros((90,120,3),dtype='u1'),'unit') for i in range(3)]
        for name in VARIANTS:
            logs=ReplayRunner(GuardedProvider(Provider(),name),ControllerConfig(min_distance_m=1.8),mock_drone=True).run(frames,name)
            self.assertTrue(all(r['command']['forward_backward']==0 for r in logs))
        np.testing.assert_array_equal(d,before)

    def test_stale_and_invalid_predictions_remain_stopped_and_replay_deterministic(self):
        class Provider:
            name='unit_fixture'
            def predict(self,frame):return np.full((90,120),4.,dtype='f4')
        frames=[Frame(i,i*.1,np.zeros((90,120,3),dtype='u1'),'unit') for i in range(5)]
        runner=ReplayRunner(GuardedProvider(Provider(),'combined'),config=ReplayConfig(mode='virtual',inference_delay_s=1.),mock_drone=True)
        a,b=runner.run(frames,'a'),runner.run(frames,'a')
        for x,y in zip(a,b):
            self.assertEqual(x['command'],y['command']);self.assertEqual(x['frame_age_s'],y['frame_age_s'])
            self.assertEqual(x['command']['forward_backward'],0)
        for v in VARIANTS:self.assertFalse(detect(np.full((90,120),np.nan,dtype='f4'),v).veto)
        with self.assertRaises(ValueError):detect(np.ones((10,10)),'unrecognized')

    def test_fresh_test_sealed_without_selection(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(obstacle_study,'ROOT',Path(tmp)),patch.object(obstacle_study,'verify'):
            with self.assertRaises(PermissionError):obstacle_study.seal_test()
        self.assertFalse(set(obstacle_study.SPLITS['validation'])&set(obstacle_study.SPLITS['test']))

    def test_test_seal_rejects_validation_changes_after_lock(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(obstacle_study,'ROOT',Path(tmp)),patch.object(obstacle_study,'verify'):
            root=Path(tmp);(root/'protocol.json').write_text('{}');(root/'validation_replay.json').write_text('{}')
            (root/'selection.json').write_text(json.dumps(dict(protocol_sha256=obstacle_study.sha(root/'protocol.json'),validation_sha256=obstacle_study.sha(root/'validation_replay.json'))))
            obstacle_study.seal_test()
            (root/'validation_replay.json').write_text('{"tampered":true}')
            with self.assertRaises(PermissionError):obstacle_study.seal_test()
