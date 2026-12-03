"""Live Gazebo RGB, CameraInfo and bounded, timestamp-paired reference depth.

Registration supports ONLY the verified co-located, co-oriented pinhole rig.
It never calibrates neural predictions using simulator distances.
"""
from collections import deque
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import cv2
import numpy as np

from .gazebo_camera import GazeboCamera


def timestamp(message):
    s = message.header.stamp
    if s.sec < 0 or not 0 <= s.nsec < 1_000_000_000:
        raise ValueError('invalid original simulation timestamp')
    return s.sec + s.nsec * 1e-9


def decode_rgb(message):
    w, h, step = message.width, message.height, message.step
    if not 0 < w <= 4096 or not 0 < h <= 4096:
        raise ValueError('invalid RGB dimensions')
    channels = {3: 3, 8: 3, 4: 4, 5: 4}.get(message.pixel_format_type)
    if channels is None or step < w * channels or len(message.data) != h * step:
        raise ValueError('unsupported RGB encoding or byte length/stride mismatch')
    pixels = np.ndarray((h, w, channels), np.uint8, buffer=message.data,
                        strides=(step, channels, 1))[:, :, :3]
    if message.pixel_format_type in (8, 5):
        pixels = pixels[:, :, ::-1]
    return np.ascontiguousarray(pixels).copy(), timestamp(message)


@dataclass(frozen=True)
class Intrinsics:
    width: int
    height: int
    k: tuple

    def __post_init__(self):
        k = np.asarray(self.k).reshape(3, 3)
        if (self.width <= 0 or self.height <= 0 or not np.isfinite(k).all()
                or k[0, 0] <= 0 or k[1, 1] <= 0 or not np.allclose(k[2], [0, 0, 1])
                or not np.isclose(k[0, 1], 0) or not np.isclose(k[1, 0], 0)):
            raise ValueError('invalid pinhole calibration')

    @classmethod
    def from_message(cls, message):
        if any(not np.isfinite(v) or abs(v) > 1e-12 for v in message.distortion.k):
            raise ValueError('distorted RGB/depth camera requires explicit undistortion')
        return cls(message.width, message.height, tuple(message.intrinsics.k))

    def calibration_json(self):
        return dict(size=[self.width, self.height], K=np.asarray(self.k).reshape(3, 3).tolist(),
                    dist=[0, 0, 0, 0, 0], camera='Gazebo simulated pinhole; NOT DJI Tello')

    @property
    def fingerprint(self):
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class RGBFrame:
    index: int
    timestamp: float
    received: float
    rgb: np.ndarray
    decoded: float | None = None  # Python delivery; received remains ORIGINAL native receipt.


def rig_contract(root):
    """Verify SDF extrinsics before allowing pixel-wise reference metrics."""
    root = Path(root)
    oak = root / 'Tools/simulation/gz/models/OakD-Lite/model.sdf'
    # Optional locally generated camera overlay, identical pose but configurable RGB settings.
    if (root / 'OakD-Lite/model.sdf').is_file():
        oak = root / 'OakD-Lite/model.sdf'
    tree = ET.parse(oak)
    rgb = tree.find(".//link[@name='camera_link']/sensor[@name='IMX214']")
    depth = tree.find(".//link[@name='camera_link']/sensor[@name='StereoOV7251']")
    if rgb is None or depth is None:
        raise ValueError('expected pinned OakD-Lite RGB and depth sensors')
    poses = [np.fromstring(s.findtext('pose', '0 0 0 0 0 0'), sep=' ') for s in (rgb, depth)]
    if any(p.size != 6 for p in poses) or not np.allclose(*poses, atol=1e-10):
        raise ValueError('RGB/depth extrinsics differ; simple pinhole registration is invalid')
    mount = None
    x500 = root / 'Tools/simulation/gz/models/x500_depth/model.sdf'
    if x500.is_file():
        included = [v for v in ET.parse(x500).findall('.//include')
                    if v.findtext('uri') == 'model://OakD-Lite']
        if len(included) != 1:
            raise ValueError('cannot verify camera mount in X500 model')
        mount = np.fromstring(included[0].findtext('pose'), sep=' ').tolist()
        if len(mount) != 6:
            raise ValueError('invalid X500 camera mount')
    elif (root / 'mount.json').is_file():
        mount = json.loads((root / 'mount.json').read_text())
    return dict(sdf_sha256=hashlib.sha256(oak.read_bytes()).hexdigest(),
                sensor_pose_camera_link=poses[0].tolist(),
                camera_link_pose_x500=mount,
                registration='coincident optical centers and orientations; intrinsics ray mapping',
                rgb_hfov_rad=float(rgb.findtext('camera/horizontal_fov')),
                depth_hfov_rad=float(depth.findtext('camera/horizontal_fov')))


def sdf_intrinsics(root):
    """Exact virtual pinhole calibration, independent of GT depth values.

    CameraInfo delivery is intermittent on late subscriptions in this host.
    Use the inspected SDF as canonical, and cross-check live CameraInfo when it
    arrives. Reject special lenses/distortion instead of guessing their optics.
    """
    root = Path(root)
    path = root / 'OakD-Lite/model.sdf'
    if not path.is_file():
        path = root / 'Tools/simulation/gz/models/OakD-Lite/model.sdf'
    tree = ET.parse(path)
    result = []
    for name in ('IMX214', 'StereoOV7251'):
        camera = tree.find(f".//link[@name='camera_link']/sensor[@name='{name}']/camera")
        if camera is None or camera.find('lens') is not None or camera.find('distortion') is not None:
            raise ValueError('SDF calibration supports the pinned undistorted pinhole cameras only')
        w, h = int(camera.findtext('image/width')), int(camera.findtext('image/height'))
        fov = float(camera.findtext('horizontal_fov'))
        if not 0<fov<math.pi:
            raise ValueError('invalid horizontal FOV')
        f = w/(2*math.tan(fov/2))
        result.append(Intrinsics(w,h,(f,0,w/2,0,f,h/2,0,0,1)))
    return tuple(result)


def aligned_reference(depth, depth_k, rgb_k):
    """Project RGB rays into co-located depth; no range/Z or scale conversion.

    Nearest neighbor avoids averaging across depth discontinuities. Pixels
    outside reference FOV remain unknown; no extrapolation or hole filling.
    """
    if depth.shape != (depth_k.height, depth_k.width):
        raise ValueError('reference depth dimensions disagree with CameraInfo')
    r, d = np.array(rgb_k.k).reshape(3, 3), np.array(depth_k.k).reshape(3, 3)
    # Gazebo CameraInfo uses image-edge coordinates (cx = width/2), while
    # cv2.remap addresses pixel centers with integer indices. Ogre samples
    # rays at (u+.5, v+.5): verified against analytic wall/floor intersections.
    # Convert into edge coordinates before projection, then back to indices.
    u, v = np.meshgrid(np.arange(rgb_k.width)+.5, np.arange(rgb_k.height)+.5)
    x = (u - r[0, 2]) / r[0, 0] * d[0, 0] + d[0, 2] - .5
    y = (v - r[1, 2]) / r[1, 1] * d[1, 1] + d[1, 2] - .5
    return cv2.remap(depth, x.astype('f4'), y.astype('f4'), cv2.INTER_NEAREST,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=float('nan'))


class GazeboRGBDCamera(GazeboCamera):
    def __init__(self, *, calibration=None, transport="native", **kwargs):
        super().__init__(**kwargs)
        self.rgb_frames = deque(maxlen=8)
        self.depth_frames = deque(maxlen=16)
        self.from_sdf = calibration is not None
        self.rgb_info, self.depth_info = calibration if calibration is not None else (None,None)
        self.rgb_info_received = self.depth_info_received = False
        self.rgb_topic = self.rgb_info_topic = self.depth_info_topic = None
        self.rgb_callbacks = []
        self.rgb_nodes = []
        self.transport = transport
        self.native_reader = None
        self.rgb_count = 0
        self.rgb_error = None

    def _image(self, message):
        super()._image(message)
        with self.lock:
            if self.frame:
                self.depth_frames.append(self.frame)

    def _rgb(self, message, received=None):
        try:
            rgb, stamp = decode_rgb(message)
            with self.lock:
                if self.rgb_frames and (stamp <= self.rgb_frames[-1].timestamp
                        or rgb.shape != self.rgb_frames[-1].rgb.shape):
                    raise ValueError('RGB dimensions changed or timestamp reset/reordered')
                self.rgb_count += 1
                self.rgb_frames.append(RGBFrame(self.rgb_count, stamp, time.monotonic() if received is None else received, rgb,time.monotonic()))
        except Exception as exc:
            with self.lock:
                self.rgb_error = str(exc)  # Latched: never continue on a changed camera epoch.
                self.rgb_frames.clear()

    def _info(self, message, rgb):
        try:
            value = Intrinsics.from_message(message)
            with self.lock:
                old = self.rgb_info if rgb else self.depth_info
                if old is not None and (old.width != value.width or old.height != value.height
                        or not np.allclose(old.k,value.k,rtol=1e-5,atol=1e-5)):
                    raise ValueError('camera intrinsics differ from the frozen SDF/runtime calibration')
                if rgb:
                    self.rgb_info_received = True
                    if not self.from_sdf:
                        self.rgb_info = value
                else:
                    self.depth_info_received = True
                    if not self.from_sdf:
                        self.depth_info = value
        except Exception as exc:
            with self.lock:
                self.rgb_error = str(exc)

    def _rgb_info(self, message):
        self._info(message, True)

    def _depth_info(self, message):
        self._info(message, False)

    def discover_rgb(self):
        from gz.msgs10.image_pb2 import Image
        from gz.msgs10.camera_info_pb2 import CameraInfo
        if self.topic is None:
            self.discover()
        images, infos = [], []
        for topic in self.node.topic_list():
            pubs, _ = self.node.topic_info(topic)
            if not pubs:
                continue
            if 'IMX214' in topic and all(p.msg_type_name == 'gz.msgs.Image' for p in pubs):
                images.append(topic)
            if all(p.msg_type_name == 'gz.msgs.CameraInfo' for p in pubs):
                infos.append(topic)
        rgb_info = [t for t in infos if 'IMX214' in t]
        depth_info = [t for t in infos if 'StereoOV7251' in t or t.startswith('/depth_camera') or t == '/camera_info']
        if len(images) != 1 or len(rgb_info) != 1 or len(depth_info) != 1:
            raise RuntimeError(f'need unique RGB / RGB CameraInfo / depth CameraInfo: {images}, {infos}')
        self.rgb_topic, self.rgb_info_topic, self.depth_info_topic = images[0], rgb_info[0], depth_info[0]
        self.rgb_callbacks = [(Image, self.rgb_topic, self._rgb),
                (CameraInfo, self.rgb_info_topic, self._rgb_info),
                (CameraInfo, self.depth_info_topic, self._depth_info)]
        if self.transport == 'native':
            from .native_camera import NativeCameraReader
            self.native_reader = NativeCameraReader((self.rgb_topic, self.rgb_info_topic, self.depth_info_topic),
                self._native_message, self._native_error)
            return
        # Separate native nodes avoid competing same-message-type Python callbacks
        # (observed as missing CameraInfo on the actual PX4-spawned rig).
        from gz.transport13 import Node
        for kind, topic, callback in self.rgb_callbacks:
            node = Node()
            self.rgb_nodes.append(node)
            if not node.subscribe(kind, topic, callback):
                raise RuntimeError('RGB/CameraInfo subscription rejected')

    def _native_message(self, tag, payload, received):
        from gz.msgs10.image_pb2 import Image
        from gz.msgs10.camera_info_pb2 import CameraInfo
        message = Image() if tag == 1 else CameraInfo()
        message.ParseFromString(payload)
        if tag == 1:
            self._rgb(message, received=received)
        else:
            self._info(message, tag == 2)

    def _native_error(self, error):
        with self.lock:
            self.rgb_error = error

    def close(self):
        if self.native_reader is not None:
            self.native_reader.close()
        nodes, self.rgb_nodes = self.rgb_nodes, []
        for node in nodes:
            for topic in node.subscribed_topics():
                node.unsubscribe(topic)
        nodes.clear()
        self.rgb_callbacks.clear()
        super().close()

    def rgb_snapshot(self):
        with self.lock:
            return dict(frame=self.rgb_frames[-1] if self.rgb_frames else None,
                        calibration=self.rgb_info, depth_calibration=self.depth_info, error=self.rgb_error,
                        calibration_source='verified_sdf_pinhole' if self.from_sdf else 'live_camera_info',
                        rgb_info_received=self.rgb_info_received, depth_info_received=self.depth_info_received,
                        transport=self.transport, transport_dropped=(self.native_reader.dropped if self.native_reader else 0))

    def pair(self, tolerance=.021, at=None):
        with self.lock:
            if self.rgb_error or self.fault:
                raise ValueError(self.rgb_error or self.fault)
            if self.rgb_info is None or self.depth_info is None:
                return None
            for rgb in reversed(self.rgb_frames):
                if at is not None and abs(rgb.timestamp-at) > 1e-8:
                    continue
                if self.depth_frames:
                    gt = min(self.depth_frames, key=lambda f: abs(f.timestamp-rgb.timestamp))
                    if abs(gt.timestamp-rgb.timestamp) <= tolerance:
                        if rgb.rgb.shape[:2] != (self.rgb_info.height, self.rgb_info.width):
                            raise ValueError('RGB dimensions disagree with CameraInfo')
                        return rgb, gt, self.rgb_info, self.depth_info
        return None
