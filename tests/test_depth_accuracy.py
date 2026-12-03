"""Depth-error diagnostics and Gazebo pixel-center regression tests."""
import unittest
import numpy as np

from tello_nav.simulation.accuracy import error_statistics, evaluate
from tello_nav.simulation.accuracy_capture import plane_reference
from tello_nav.simulation.rgb_camera import Intrinsics, aligned_reference


class AccuracyTests(unittest.TestCase):
    def test_signed_errors_keep_overestimation_and_missing_near_pixels(self):
        g=np.array([[1.,2.],[.5,1.]])
        p=np.array([[2.,1.],[np.nan,1.]])
        m=error_statistics(p,g)
        self.assertEqual(m['signed_bias_m'],0.)
        self.assertAlmostEqual(m['RMSE_m'],np.sqrt(2/3))
        self.assertEqual(m['missing_prediction_pixels'],1)
        self.assertEqual(m['dangerous_false_free_pixels'],1)
        self.assertAlmostEqual(m['overestimate_gt_050m_fraction'],1/3)
        self.assertAlmostEqual(m['paired_coverage'],.75)

    def test_no_gt_fitted_scale_or_invalid_fill(self):
        g=np.full((10,10),2.)
        result=evaluate(g*2,g)
        self.assertEqual(result['all']['AbsRel'],1.)
        self.assertEqual(result['all']['signed_bias_m'],2.)
        self.assertEqual(result['bins']['1.5..2m']['valid_pixels'],100)
        self.assertEqual(error_statistics(np.full_like(g,np.nan),g)['valid_pixels'],0)
        with self.assertRaises(ValueError):error_statistics(g,g[:1])

    def test_camera_edge_coordinates_are_converted_to_remap_indices(self):
        depth=np.arange(16,dtype='f4').reshape(4,4)+1
        dk=Intrinsics(4,4,(1.5,0,2,0,1.5,2,0,0,1))
        rk=Intrinsics(2,2,(1,0,1,0,1,1,0,0,1))
        # Pixel-center rays map to .75 and 2.25, not .5 and 2.0.
        np.testing.assert_array_equal(aligned_reference(depth,dk,rk),depth[1:3,1:3])

    def test_analytic_wall_and_floor_use_optical_z_not_range(self):
        k=Intrinsics(4,2,(2,0,2,0,2,1,0,0,1))
        plane=plane_reference(k,(4.,0.,.1),0.)
        np.testing.assert_allclose(plane[0],2.)
        np.testing.assert_allclose(plane[1],.4)

    def test_static_false_free_requires_all_known_clear_sectors(self):
        gt=np.ones((100,90),dtype='f4')
        m=evaluate(gt*3,gt)['static_sector_diagnostic']['2.15m']
        self.assertTrue(m['false_free_frame'])
        self.assertEqual(m['false_clear_sectors'],['left','center','right'])
        pred=gt*3;pred[:,30:60]=np.nan
        m=evaluate(pred,gt)['static_sector_diagnostic']['2.15m']
        self.assertFalse(m['false_free_frame'])
        self.assertNotIn('center',m['false_clear_sectors'])

    def test_near_roi_does_not_hide_or_misattribute_outside_outliers(self):
        gt=np.ones((100,90),dtype='f4');pred=gt.copy();pred[:10]=100.
        m=evaluate(pred,gt)
        self.assertEqual(m['near_obstacle']['maximum_overestimate_m'],99.)
        self.assertEqual(m['near_controller_roi']['maximum_overestimate_m'],0.)
        self.assertFalse(m['static_sector_diagnostic']['1.8m']['false_free_frame'])
