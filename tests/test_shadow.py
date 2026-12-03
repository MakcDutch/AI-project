"""Read-only shadow contracts; actual pretrained monitoring checked separately."""
import ast,inspect,json,tempfile,time
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
import numpy as np
from tello_nav.controller import ControllerConfig
from tello_nav.simulation.shadow import ShadowObserver,panel
from tello_nav.simulation.depth_provider import Estimate
from tello_nav.simulation.rgb_camera import Intrinsics,RGBFrame
from tello_nav.simulation import shadow,demo
from tello_nav.simulation.shadow_feed import ActiveFeed,active_loop_late
class ShadowTests(unittest.TestCase):
 def estimate(self,i=1,stamp=1.):return Estimate(i,stamp,10.,np.full((30,60),4.,dtype='f4'),10.01,.01,'da3',1.)
 def pair(self,stamp=1.):
  k=Intrinsics(60,30,tuple(np.array([[50,0,29.5],[0,50,14.5],[0,0,1]]).ravel()))
  return RGBFrame(1,stamp,10.,np.zeros((30,60,3),dtype='u1')),NS(timestamp=stamp,depth=np.ones((30,60),dtype='f4')),k,k
 def test_no_command_adapter_or_transmission_capability(self):
  tree=ast.parse(inspect.getsource(shadow))
  banned={'send','arm','takeoff','land','connect','set_velocity_body','PX4Adapter','TelloAdapter'}
  calls=[n.func.attr if isinstance(n.func,ast.Attribute) else n.func.id if isinstance(n.func,ast.Name) else '' for n in ast.walk(tree) if isinstance(n,ast.Call)]
  self.assertFalse(set(calls)&banned);self.assertNotIn('mavsdk',inspect.getsource(shadow));self.assertNotIn('adapter',inspect.signature(ShadowObserver).parameters)
 def test_state_is_independent_and_comparisons_are_paired(self):
  o=ShadowObserver(ControllerConfig(min_distance_m=1.8))
  a=o.consume(self.estimate(),self.pair(),10.1,1.)
  b=o.consume(self.estimate(2,1.2),self.pair(1.2),10.1,1.2)
  self.assertIsNot(o.controller,o.reference);self.assertEqual(b['shadow_state'],'FORWARD');self.assertNotEqual(b['reference_state'],'FORWARD')
  self.assertTrue(b['never_dispatched']);self.assertTrue(b['confirmed_center_obstacle_miss'])
 def test_missing_stale_duplicate_and_mismatch(self):
  o=ShadowObserver();self.assertEqual(o.consume(None,None,10.,1.)['status'],'unavailable')
  self.assertEqual(o.consume(self.estimate(),None,10.151,1.)['status'],'unavailable')
  r=o.consume(self.estimate(),self.pair(2.),10.1,1.);self.assertEqual(r['comparison'],'unpaired');self.assertIsNone(r['reference_state'])
  self.assertEqual(o.consume(self.estimate(),None,10.1,1.)['reason'],'duplicate prediction')
 def test_bad_clock_and_future_receipt_rejected(self):
  o=ShadowObserver();self.assertEqual(o.consume(self.estimate(),None,9.,1.)['status'],'unavailable');self.assertEqual(o.consume(self.estimate(),None,10.,None)['status'],'unavailable')
 def test_active_feed_is_bounded_and_one_way(self):
  with tempfile.TemporaryDirectory() as td:
   path=Path(td)/'status.json';f=ActiveFeed(path)
   for i in range(100):f.publish(dict(i=i,controller_state='STOP'))
   f.close();self.assertLessEqual(f.queue.maxsize,1);self.assertEqual(json.loads(path.read_text())['i'],99)
 def test_active_timing_limit_not_extended(self):
  self.assertFalse(active_loop_late(1.1,1.,.3));self.assertTrue(active_loop_late(1.4,1.,.3));self.assertTrue(active_loop_late(float('nan'),1.,.3))
 def test_shadow_cli_cannot_select_neural_active_source(self):
  with self.assertRaises(SystemExit):demo.main(['start','--depth-source','da3','--shadow','da3'])
 def test_realistic_wall_preserves_verified_contact_geometry(self):
  from tello_nav.simulation.shadow_world import build
  import xml.etree.ElementTree as ET
  with tempfile.TemporaryDirectory() as td:
   p=build(Path(td)/'world.sdf');a=ET.parse(p)
   self.assertEqual(a.findtext('.//physics/real_time_factor'),'0.25');self.assertEqual(a.findtext('.//sensor[@type="contact"]/contact/topic'),'/wall_contacts')
   self.assertEqual(a.findtext('.//collision[@name="wall_collision"]/geometry/box/size'),'0.2 30 6')
 def test_monitor_renders_missing_output_without_stale_depth(self):
  im=panel(np.zeros((30,60,3),dtype='u1'),None,np.ones((30,60)),dict(status='unavailable',reason='stale'),{},False)
  self.assertEqual(im.shape,(720,1280,3))
 def test_readiness_requires_real_fresh_outputs_and_connected_telemetry(self):
  base=dict(fresh_samples=3,last_fresh_wall=10.,updated_wall=10.,PX4_telemetry=dict(status='connected'))
  self.assertTrue(demo.shadow_ready(base,10.2))
  self.assertFalse(demo.shadow_ready(dict(base,fresh_samples=0),10.2))
  self.assertFalse(demo.shadow_ready(base,12.))
  self.assertFalse(demo.shadow_ready(dict(base,PX4_telemetry=dict(status='disconnected')),10.2))
 def test_native_telemetry_missing_fields_are_not_zero(self):
  from tello_nav.simulation.shadow_telemetry import fields
  f=fields(' x: 1.25\n y: -2.\n vx: nan\n timestamp: 3000\n')
  self.assertEqual(f['x'],1.25);self.assertNotIn('vx',f);self.assertNotIn('vz',f)
 def test_corridor_world_retains_forward_plane_and_contact_publisher(self):
  from tello_nav.simulation.shadow_world import build
  import xml.etree.ElementTree as ET
  with tempfile.TemporaryDirectory() as td:
   tree=ET.parse(build(Path(td)/'corridor.sdf','corridor'))
   wall=tree.find('.//model[@name="wall_end"]')
   self.assertAlmostEqual(float(wall.findtext('pose').split()[0])-.1,6.)
   self.assertEqual(wall.findtext('.//contact/topic'),'/wall_contacts')
   self.assertIsNotNone(tree.find('.//model[@name="end_door"]'))
 def test_invalid_model_output_is_unavailable(self):
  e=self.estimate();e.depth[:]=np.nan
  from dataclasses import replace
  r=ShadowObserver().consume(replace(e,valid_coverage=0),None,10.1,1.)
  self.assertEqual(r['status'],'unavailable')
 def test_headless_layout_is_optional(self):
  from unittest.mock import patch
  from tello_nav.simulation import shadow_layout
  with patch.dict('os.environ',{'DISPLAY':''}),patch.object(shadow_layout,'place') as place:
   self.assertEqual(shadow_layout.arrange(),{});place.assert_not_called()
 def test_unavailable_timing_is_not_reported_as_zero(self):
  from tello_nav.simulation.shadow import milliseconds
  self.assertEqual(milliseconds(None),'N/A');self.assertEqual(milliseconds(0.),'0.0')
