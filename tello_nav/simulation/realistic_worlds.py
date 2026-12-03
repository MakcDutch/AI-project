"""Deterministic lightweight scene assets and SDFs; no simulator/flight commands."""
from pathlib import Path
import json
import xml.etree.ElementTree as ET

import cv2
import numpy as np

PROJECT=Path(__file__).resolve().parents[2]
SEED=20261202
SCENES=('wall_plain','wall_textured','corridor_empty','corridor_detailed','corridor_dim','warehouse','courtyard')


def text(parent,tag,value):
    ET.SubElement(parent,tag).text=str(value)


def textures(root):
    """Original procedural albedo assets, not substitutes for rendered frames."""
    root.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(SEED)
    for name,color in [('plaster',(204,202,187)),('concrete',(132,132,127)),('wood',(161,116,67)),
                       ('brick',(162,93,71)),('grass',(88,116,64)),('tiles',(183,182,170)),
                       ('cardboard',(169,132,86)),('poster',(234,234,220))]:
        noise=rng.normal(0,5,(512,512,1))
        im=np.clip(np.array(color)[None,None,:]+noise,0,255).astype('u1')
        if name in ('wood','cardboard'):
            for y in range(0,512,8):im[y:y+1]=np.clip(im[y:y+1].astype(int)-20,0,255)
        if name=='tiles':
            im[::128]=95;im[:,::128]=95
        if name=='brick':
            # One UV unit is one meter: 25cm bricks, ~8.3cm courses.
            for row in range(12):
                y=int(round(row*512/12));bottom=int(round((row+1)*512/12))
                im[y:y+2]=185
                for x in range((row%2)*64,512,128):im[y:bottom,x:x+2]=185
        if name=='poster':
            im[:90]=(33,81,112);cv2.putText(im,'CAMPUS',(25,62),cv2.FONT_HERSHEY_SIMPLEX,1.5,(245,245,235),3)
            for i,line in enumerate(['AI LAB / 204','RESEARCH DAY','SAFETY FIRST','OPEN 09:00 - 18:00']):
                cv2.putText(im,line,(25,155+i*75),cv2.FONT_HERSHEY_SIMPLEX,.7,(35,55,65),2)
            cv2.rectangle(im,(380,360),(480,470),(35,110,160),-1)
        cv2.imwrite(str(root/(name+'.png')),cv2.cvtColor(im,cv2.COLOR_RGB2BGR))


def material(visual,color=(.75,.75,.7),texture=None,emissive=None):
    m=ET.SubElement(visual,'material')
    for tag in ('ambient','diffuse'):text(m,tag,' '.join(map(str,(*color,1))))
    if emissive:text(m,'emissive',' '.join(map(str,(*emissive,1))))
    if texture:
        metal=ET.SubElement(ET.SubElement(m,'pbr'),'metal')
        text(metal,'albedo_map','model://ai_scene_materials/materials/textures/'+texture+'.png')
        text(metal,'roughness',.85);text(metal,'metalness',0)


def box_mesh(size,normalized=False):
    """Box with meter-scaled UVs, same positions for all material variants."""
    folder=PROJECT/'simulation/assets/ai_scene_materials/meshes';folder.mkdir(parents=True,exist_ok=True)
    name='box_'+'_'.join(f'{v:g}' for v in size)+('_poster' if normalized else '')+'.obj'
    path=folder/name
    if not path.exists():
        x,y,z=np.asarray(size)/2
        vertices=[(-x,-y,-z),(x,-y,-z),(x,y,-z),(-x,y,-z),(-x,-y,z),(x,-y,z),(x,y,z),(-x,y,z)]
        faces=[((2,3,7,6),(1,0,0),(size[1],size[2])),((4,1,5,8),(-1,0,0),(size[1],size[2])),
               ((3,4,8,7),(0,1,0),(size[0],size[2])),((1,2,6,5),(0,-1,0),(size[0],size[2])),
               ((5,6,7,8),(0,0,1),(size[0],size[1])),((4,3,2,1),(0,0,-1),(size[0],size[1]))]
        lines=['# AI-project original box mesh; CC0; one UV unit = one meter']
        lines += ['v '+' '.join(map(str,v)) for v in vertices]
        for _,_,dims in faces:
            a,b=(1,1) if normalized else dims
            lines += [f'vt {u} {v}' for u,v in [(0,0),(a,0),(a,b),(0,b)]]
        lines += ['vn '+' '.join(map(str,normal)) for _,normal,_ in faces]
        for i,(indices,_,_) in enumerate(faces):
            for tri in ((0,1,2),(0,2,3)):
                lines.append('f '+' '.join(f'{indices[j]}/{i*4+j+1}/{i+1}' for j in tri))
        path.write_text('\n'.join(lines)+'\n')
    return 'model://ai_scene_materials/meshes/'+name


def solid(world,name,xyz,size,color=(.75,.75,.7),texture=None,collision=True,shape='box',emissive=None):
    model=ET.SubElement(world,'model',name=name);text(model,'static','true')
    text(model,'pose',' '.join(map(str,(*xyz,0,0,0))))
    link=ET.SubElement(model,'link',name='link')
    for kind in (('visual','collision') if collision else ('visual',)):
        part=ET.SubElement(link,kind,name=kind)
        geom=ET.SubElement(part,'geometry')
        obj=ET.SubElement(geom,'mesh' if shape=='box' and kind=='visual' else shape)
        if shape=='box' and kind=='visual':text(obj,'uri',box_mesh(size,texture=='poster'))
        elif shape=='box':text(obj,'size',' '.join(map(str,size)))
        elif shape=='cylinder':text(obj,'radius',size[0]);text(obj,'length',size[1])
        else:text(obj,'radius',size[0])
        if kind=='visual':material(part,color,texture,emissive)
    return model


def base(dim=False):
    # Copy physics/sensor infrastructure, not the baseline's geometry.
    tree=ET.parse(PROJECT/'simulation/worlds/obstacle_world.sdf')
    world=tree.find('world')
    for child in list(world):
        if child.tag in ('model','light'):world.remove(child)
    world.find('scene/ambient').text='.18 .18 .2 1' if dim else '.45 .45 .45 1'
    light=ET.SubElement(world,'light',name='sun',type='directional')
    text(light,'pose','0 0 12 0 0 0');text(light,'direction','-.4 .2 -1')
    text(light,'diffuse','.22 .22 .25 1' if dim else '.8 .8 .75 1');text(light,'cast_shadows','true')
    return tree,world


def corridor(world,detailed):
    solid(world,'wall_end',(6.1,0,1.6),(.2,4.4,3.2),texture='plaster')
    for y in (-2.2,2.2):solid(world,'side_'+str(y),(-1,y,1.6),(14,.2,3.2),texture='plaster')
    solid(world,'ceiling',(-1,0,3.3),(14,4.4,.2))
    for x in range(-8,6,2):
        for y in (-1,1):solid(world,f'floor_{x}_{y}',(x+1,y,-.06),(2,2,.12),texture='tiles')
    if not detailed:return
    for x in (-5,-2,1,4):
        for y in (-2.075,2.075):
            # Closed door panels and frames: physical geometry is the detail variable.
            solid(world,f'door_{x}_{y}',(x,y,1.05),(1,.035,2.1),texture='wood')
            for dx in (-.55,.55):solid(world,f'jamb_{x}_{y}_{dx}',(x+dx,y,1.1),(.08,.09,2.2),(.25,.25,.23))
            solid(world,f'lintel_{x}_{y}',(x,y,2.2),(1.18,.09,.08),(.25,.25,.23))
            solid(world,f'poster_{x}_{y}',(x+1.3,y,1.65),(.6,.035,.85),texture='poster')
        solid(world,'lamp_'+str(x),(x,0,3.16),(1.2,.4,.05),(.95,.95,.9),emissive=(.6,.6,.5))
        lamp=ET.SubElement(world,'light',name='ceiling_'+str(x),type='point')
        text(lamp,'pose',f'{x} 0 2.95 0 0 0');text(lamp,'diffuse','.35 .35 .3 1')
        att=ET.SubElement(lamp,'attenuation');text(att,'range',5);text(att,'constant',1);text(att,'linear',.2);text(att,'quadratic',.1)
    solid(world,'end_door',(5.98,0,1.05),(.035,1,2.1),texture='wood')


def build_scene(name):
    tree,w=base(name=='corridor_dim')
    if name.startswith('wall_'):
        solid(w,'ground',(0,0,-.1),(30,30,.2),(.45,.45,.45))
        solid(w,'wall',(6.1,0,3),(.2,30,6),(.75,.7,.6),texture='brick' if name=='wall_textured' else None)
    elif name.startswith('corridor_'):
        corridor(w,name!='corridor_empty')
    elif name=='warehouse':
        solid(w,'floor',(0,0,-.12),(28,18,.24),texture='concrete')
        solid(w,'backwall',(10,0,3),(.3,18,6),texture='brick')
        for side in (-2.6,2.6):
            for x in (-5,-1,3,7):
                for dx in (-1.7,1.7):
                    for dy in (-.6,.6):solid(w,f'post_{side}_{x}_{dx}_{dy}',(x+dx,side+dy,1.9),(.08,.08,3.8),(.15,.2,.3))
                for z in (.25,1.5,2.75):
                    solid(w,f'shelf_{side}_{x}_{z}',(x,side,z),(3.5,1.3,.08),(.55,.35,.15))
                    for i in (-1,0,1):solid(w,f'box_{side}_{x}_{z}_{i}',(x+i,side,z+.36),(.8,.8,.64),texture='cardboard')
        for y in (-.45,.45):
            solid(w,'pallet_'+str(y),(6.5,y,.1),(1.2,.8,.2),texture='wood')
            solid(w,'load_'+str(y),(6.5,y,.85),(1.,.75,1.3),texture='cardboard')
    elif name=='courtyard':
        solid(w,'grass',(0,0,-.12),(40,30,.2),texture='grass')
        solid(w,'walk',(0,0,-.01),(28,3,.1),texture='concrete')
        solid(w,'campus_building',(7,0,3),(2,16,6),texture='brick')
        for y in range(-7,8,2):
            for z in (1.5,4.):solid(w,f'window_{y}_{z}',(5.985,y,z),(.025,1.1,1.4),(.12,.24,.32))
        for x in (-5,-1,3):
            for y in (-5,5):
                solid(w,f'trunk_{x}_{y}',(x,y,1.1),(.16,2.2),texture='wood',shape='cylinder')
                solid(w,f'foliage_{x}_{y}',(x,y,3.),(1.35,),(.2,.35,.13),shape='sphere')
            solid(w,'bench_seat_'+str(x),(x,2, .5),(1.8,.5,.12),texture='wood')
            solid(w,'bench_back_'+str(x),(x,2.23,.85),(1.8,.1,.7),texture='wood')
            for dx in (-.65,.65):solid(w,f'bench_leg_{x}_{dx}',(x+dx,2,.25),(.12,.4,.5),(.18,.2,.2))
    else:raise ValueError(name)
    return tree


def build():
    assets=PROJECT/'simulation/assets/ai_scene_materials'
    textures(assets/'materials/textures')
    (assets/'model.config').write_text('<model><name>AI scene materials</name><version>1.0</version><sdf version="1.9">model.sdf</sdf></model>\n')
    (assets/'model.sdf').write_text('<sdf version="1.9"><model name="ai_scene_materials"><static>true</static><link name="assets"/></model></sdf>\n')
    (assets/'LICENSE.txt').write_text('Original procedural textures authored for AI-project. Dedicated to the public domain under CC0 1.0. No third-party image assets.\nhttps://creativecommons.org/publicdomain/zero/1.0/\nSeed: '+str(SEED)+'\n')
    target=PROJECT/'simulation/worlds/realistic';target.mkdir(parents=True,exist_ok=True)
    for scene in SCENES:build_scene(scene).write(target/(scene+'.sdf'),encoding='utf-8',xml_declaration=True)
    (target/'study.json').write_text(json.dumps(dict(seed=SEED,diagnostic=list(SCENES[:5]),held_out=list(SCENES[5:]),
        pair_factors=[['wall_plain','wall_textured','wall material only'],['corridor_empty','corridor_detailed','added architectural detail geometry'],['corridor_detailed','corridor_dim','ambient/directional illumination only']],
        distances_m=[.5,.8,1.2,1.8,2.5,3.],heights_m=[.6,1.5],yaws_rad=[-.1,.1],camera_y_m=0.,target_plane_x_m=6.),indent=2))


if __name__=='__main__':build()
