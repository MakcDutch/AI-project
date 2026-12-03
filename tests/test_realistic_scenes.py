import copy
import json
from pathlib import Path
import unittest
import xml.etree.ElementTree as ET

import numpy as np

from tello_nav.simulation.calibration_audit import project
from tello_nav.simulation.rgb_camera import Intrinsics
from tello_nav.simulation.accuracy import evaluate

ROOT=Path('simulation/worlds/realistic')


class RealismTests(unittest.TestCase):
    def test_material_only_pair_preserves_exact_geometry(self):
        trees=[ET.parse(ROOT/(s+'.sdf')) for s in ('wall_plain','wall_textured')]
        for tree in trees:
            for visual in tree.findall('.//visual'):visual.remove(visual.find('material'))
        self.assertEqual(ET.tostring(trees[0].getroot()),ET.tostring(trees[1].getroot()))

    def test_lighting_only_pair_preserves_geometry_and_materials(self):
        trees=[ET.parse(ROOT/(s+'.sdf')) for s in ('corridor_detailed','corridor_dim')]
        for tree in trees:
            world=tree.find('world')
            for light in world.findall('light'):world.remove(light)
            world.find('scene').remove(world.find('scene/ambient'))
        self.assertEqual(ET.tostring(trees[0].getroot()),ET.tostring(trees[1].getroot()))

    def test_holdout_split_and_collision_geometry(self):
        d=json.loads((ROOT/'study.json').read_text())
        self.assertFalse(set(d['diagnostic'])&set(d['held_out']))
        self.assertEqual(set(d['held_out']),{'warehouse','courtyard'})
        for scene in d['diagnostic']+d['held_out']:
            tree=ET.parse(ROOT/(scene+'.sdf'))
            for link in tree.findall('.//link'):
                self.assertEqual(len(link.findall('visual')),len(link.findall('collision')))
            self.assertFalse(tree.findall('.//include'))

    def test_optical_axes_and_pixel_center_projection(self):
        k=Intrinsics(20,10,(10,0,10,0,10,5,0,0,1))
        uv,_=project([[3,.3,1.3]],(0,0,1),0,k)
        np.testing.assert_allclose(uv,[[8.5,3.5]])
        uv,_=project([[0,3,1]],(0,0,1),np.pi/2,k)
        np.testing.assert_allclose(uv,[[9.5,4.5]])
        with self.assertRaises(ValueError):project([[-1,0,0]],(0,0,0),0,k)

    def test_static_false_stop_is_distinct_from_unknown(self):
        gt=np.full((100,90),3.,dtype='f4')
        self.assertTrue(evaluate(gt/3,gt)['static_sector_diagnostic']['2.15m']['false_stop_frame'])
        m=evaluate(np.full_like(gt,np.nan),gt)['static_sector_diagnostic']['2.15m']
        self.assertFalse(m['false_stop_frame']);self.assertEqual(len(m['unknown_prediction_sectors']),3)
