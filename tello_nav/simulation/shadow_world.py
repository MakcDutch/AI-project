"""Existing realistic wall fixture with verified contact instrumentation restored."""
import copy
from pathlib import Path
import xml.etree.ElementTree as ET
from .demo import PROJECT

def build(path,kind="textured"):
 original=ET.parse(PROJECT/'simulation/worlds/obstacle_world.sdf')
 tree=ET.parse(PROJECT/('simulation/worlds/realistic/corridor_detailed.sdf' if kind=='corridor' else 'simulation/worlds/realistic/wall_textured.sdf'))
 a=original.find(".//model[@name='wall']");b=tree.find(".//model[@name='wall_end']" if kind=='corridor' else ".//model[@name='wall']")
 if abs(float(b.findtext('pose').split()[0])-float(b.findtext('.//collision/geometry/box/size').split()[0])/2-6.)>1e-6:
  raise ValueError('front collision plane must remain x=6m')
 if original.findtext('.//physics/max_step_size')!=tree.findtext('.//physics/max_step_size') or original.findtext('.//physics/real_time_factor')!=tree.findtext('.//physics/real_time_factor'):
  raise ValueError('physics profile differs')
 link=b.find('link');link.find('collision').set('name','wall_collision');link.append(copy.deepcopy(a.find('.//sensor')))
 path=Path(path);tree.write(path,encoding='utf-8',xml_declaration=True);return path.resolve()
