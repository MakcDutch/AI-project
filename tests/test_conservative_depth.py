import unittest
import numpy as np
from tello_nav.replay.conservative_depth import RecentMinimum


class ConservativeDepthTests(unittest.TestCase):
    def test_approaching_obstacle_is_never_smoothed_farther(self):
        f=RecentMinimum();f.update(np.full((2,2),3.),1.)
        p,stamp=f.update(np.full((2,2),.8),1.2)
        np.testing.assert_allclose(p,.8);self.assertEqual(stamp,1.)

    def test_old_near_values_keep_oldest_age_and_can_cause_false_stops(self):
        f=RecentMinimum();f.update(np.full((2,2),.8),1.)
        p,stamp=f.update(np.full((2,2),3.),1.2)
        np.testing.assert_allclose(p,.8);self.assertEqual(stamp,1.)

    def test_current_unknown_is_not_filled_from_history(self):
        f=RecentMinimum();f.update(np.ones((2,2)),1.)
        p,_=f.update(np.full((2,2),np.nan),1.2);self.assertTrue(np.isnan(p).all())
        self.assertEqual(f.update(None,1.3),(None,1.3))

    def test_expiry_bounds_and_reordered_capture(self):
        f=RecentMinimum(.5,2)
        for i in range(5):f.update(np.ones((2,2)),i*.1+1)
        self.assertEqual(len(f.history),1)
        p,stamp=f.update(np.full((2,2),4.),2.);np.testing.assert_allclose(p,4.);self.assertEqual(stamp,2.)
        with self.assertRaises(ValueError):f.update(p,2.)

    def test_invalid_old_values_do_not_become_close_valid_obstacles(self):
        f=RecentMinimum();f.update(np.zeros((2,2)),1.)
        p,_=f.update(np.ones((2,2)),1.2);np.testing.assert_allclose(p,1.)
