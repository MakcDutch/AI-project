"""Generate an ignored model overlay; never edit upstream PX4 model files."""
from pathlib import Path
import shutil
import json
import xml.etree.ElementTree as ET

from .rgb_camera import rig_contract


def camera_overlay(px4_root, output, width=640, height=360, fps=30.):
    if (type(width) is not int or type(height) is not int or not 64<=width<=1920
            or not 64<=height<=1080 or not 1<=fps<=30):
        raise ValueError('RGB settings must be 64..1920 x 64..1080, 1..30 Hz simulation time')
    root, output = Path(px4_root), Path(output)
    source = root / 'Tools/simulation/gz/models/OakD-Lite'
    tree = ET.parse(source / 'model.sdf')
    rgb = tree.find(".//sensor[@name='IMX214']")
    if rgb is None:
        raise ValueError('missing existing IMX214 RGB sensor')
    rgb.find('camera/image/width').text = str(width)
    rgb.find('camera/image/height').text = str(height)
    rgb.find('update_rate').text = str(fps)
    # Override model URI must still find the ORIGINAL physical-camera mesh assets.
    for uri in tree.findall('.//mesh/uri'):
        if uri.text.startswith('model://OakD-Lite/'):
            uri.text = str((source / uri.text.removeprefix('model://OakD-Lite/')).resolve())
    target = output / 'OakD-Lite'
    target.mkdir(parents=True, exist_ok=True)
    (output / 'mount.json').write_text(json.dumps(rig_contract(root)['camera_link_pose_x500']))
    shutil.copyfile(source / 'model.config', target / 'model.config')
    tree.write(target / 'model.sdf', encoding='utf-8', xml_declaration=True)
    rig_contract(output)  # Must preserve coincident optical poses.
    return str(output.resolve())


def rgb_settings(root):
    root = Path(root)
    path = root / 'OakD-Lite/model.sdf'
    if not path.is_file():
        path = root / 'Tools/simulation/gz/models/OakD-Lite/model.sdf'
    sensor = ET.parse(path).find(".//sensor[@name='IMX214']")
    return (int(sensor.findtext('camera/image/width')), int(sensor.findtext('camera/image/height')),
            float(sensor.findtext('update_rate')))
