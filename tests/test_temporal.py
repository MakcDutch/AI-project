"""Known transforms test estimator mechanics, not real-scene safety."""
import unittest
import cv2
import numpy as np
from tello_nav.temporal.flow import TemporalEstimator
class TemporalTests(unittest.TestCase):
 def image(self):return np.random.default_rng(5).integers(0,256,(360,640,3),dtype='u1')
 def test_identical_and_textureless_unobservable(self):
  for image in (self.image(),np.full((360,640,3),90,dtype='u1')):
   for method in ('lk','farneback'):
    e=TemporalEstimator(method);e.update(image,0.);r=e.update(image,.1);self.assertFalse(r['valid']);self.assertIsNone(r['ttc_s'])
 def test_missing_irregular_and_duplicate_time(self):
  e=TemporalEstimator();im=self.image();e.update(im,0.)
  for stamp in (0.,2.):self.assertFalse(e.update(im,stamp)['valid'])
  self.assertFalse(e.update(None,2.1)['valid']);self.assertFalse(e.update(im,2.2)['valid'])
 def test_known_expansion_and_rotation(self):
  im=self.image()
  for method in ('lk','farneback'):
   e=TemporalEstimator(method);e.update(im,0.)
   expanded=cv2.warpAffine(im,cv2.getRotationMatrix2D((320,180),0,1.02),(640,360))
   r=e.update(expanded,.1);self.assertTrue(r['valid'],str(r.get('reason')));self.assertAlmostEqual(r['ttc_s'],5.,delta=2.)
   e=TemporalEstimator(method);e.update(im,0.);rot=cv2.warpAffine(im,cv2.getRotationMatrix2D((320,180),8,1),(640,360))
   self.assertFalse(e.update(rot,.1)['valid'])
 def test_lateral_motion_not_TTC(self):
  im=self.image();e=TemporalEstimator();e.update(im,0.)
  r=e.update(cv2.warpAffine(im,np.array([[1,0,5],[0,1,0]],dtype='f4'),(640,360)),.1);self.assertFalse(r['valid'])
 def test_invalid_method(self):
  with self.assertRaises(ValueError):TemporalEstimator('fake')
 def test_tracking_failure_is_unknown(self):
  from unittest.mock import patch
  im=self.image();e=TemporalEstimator();e.update(im,0.)
  with patch('cv2.calcOpticalFlowPyrLK',return_value=(None,None,None)):
   r=e.update(im,.1)
  self.assertFalse(r['valid']);self.assertEqual(r['reason'],'tracking failure')
 def test_invalid_image_resets_bounded_state(self):
  e=TemporalEstimator();e.update(self.image(),0.)
  self.assertFalse(e.update(np.ones((10,10)),.1)['valid']);self.assertIsNone(e.previous)
