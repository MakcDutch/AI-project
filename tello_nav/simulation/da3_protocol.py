"""New whole-environment validation/test fixtures, frozen before optimization."""
import argparse
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

from .realistic_worlds import base,solid

SCENES=('validation_office','validation_workshop','test_atrium','test_loading_court')


def world(name):
    tree,w=base();solid(w,'floor',(0,0,-.1),(30,20,.2),texture='tiles' if 'office' in name or 'atrium' in name else 'concrete')
    if name=='validation_office':
        solid(w,'back',(9,0,1.7),(.2,8,3.4),texture='plaster')
        for y in (-4,4):solid(w,'side_'+str(y),(0,y,1.7),(18,.2,3.4),texture='plaster')
        for x in (1,4,7):
            for y in (-2.8,2.8):
                solid(w,f'desk_{x}_{y}',(x,y,.78),(1.4,.8,.08),texture='wood')
                for dx in (-.5,.5):solid(w,f'leg_{x}_{y}_{dx}',(x+dx,y,.38),(.08,.6,.76),(.2,.2,.2))
                solid(w,f'screen_{x}_{y}',(x,y,.99),(.5,.1,.35),(.08,.12,.15))
        solid(w,'partition_target',(6.1,0,1.2),(.2,1.8,2.4),texture='plaster')
        solid(w,'notice',(5.98,.2,1.5),(.02,.6,.8),texture='poster')
    elif name=='validation_workshop':
        solid(w,'back',(10,0,2),(.25,10,4),texture='brick')
        solid(w,'machine_target',(6.35,0,.95),(.7,1.6,1.9),(.15,.32,.4))
        solid(w,'control_panel',(5.98,-.25,1.2),(.03,.45,.5),(.12,.12,.14))
        for x in (-4,0,4,8):
            for y in (-3,3):
                solid(w,f'cabinet_{x}_{y}',(x,y,.95),(1.2,.7,1.9),texture='wood')
                solid(w,f'crate_{x}_{y}',(x+1.3,y,.35),(.8,.7,.7),texture='cardboard')
    elif name=='test_atrium':
        solid(w,'back',(11,0,2.8),(.25,12,5.6),texture='plaster')
        for y in (-5,5):
            for x in (-3,2,7):
                solid(w,f'column_{x}_{y}',(x,y,2.4),(.45,.45,4.8),texture='plaster')
                solid(w,f'bench_{x}_{y}',(x,y*.7,.45),(1.6,.55,.15),texture='wood')
        solid(w,'display_target',(6.15,0,1.05),(.3,1.2,2.1),texture='wood')
        solid(w,'display_art',(5.98,0,1.4),(.025,.9,.9),texture='poster')
        solid(w,'balcony',(8,0,3.4),(2,10,.15),(.65,.65,.6))
    elif name=='test_loading_court':
        solid(w,'grass',(0,0,-.2),(35,24,.2),texture='grass')
        solid(w,'building',(11,0,2.4),(2,17,4.8),texture='brick')
        solid(w,'target_planter',(6.5,0,.6),(1,1.5,1.2),(.35,.4,.34))
        solid(w,'target_shrub',(6.5,0,1.2),(.45,),(.18,.28,.13),shape='sphere')
        for x in (-2,2,6):
            for y in (-4,4):
                solid(w,f'tree_{x}_{y}',(x,y,1.1),(.12,2.2),texture='wood',shape='cylinder')
                solid(w,f'leaves_{x}_{y}',(x,y,2.5),(.9,),(.2,.3,.12),shape='sphere')
                solid(w,f'crate_{x}_{y}',(x,y*.55,.45),(1.1,.75,.9),texture='cardboard')
    else:raise ValueError(name)
    return tree


def build(output):
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    hashes={}
    for name in SCENES:
        p=output/(name+'.sdf');tree=world(name);ET.indent(tree,space='  ');tree.write(p,encoding='utf-8',xml_declaration=True)
        hashes[name]=hashlib.sha256(p.read_bytes()).hexdigest()
    (output/'frozen_scenes.json').write_text(json.dumps(dict(seed=20261203,scene_sha256=hashes,
        validation=['validation_office','validation_workshop'],test=['test_atrium','test_loading_court'],
        validation_poses=dict(distances=[.6,1,1.6,2.2,3,5],heights=[.8,1.4],yaws=[-.12,.12]),
        test_poses=dict(distances=[.7,1.3,1.9,2.7,4,6],heights=[.9,1.5],yaws=[-.16,.16])),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True);build(p.parse_args().output)
