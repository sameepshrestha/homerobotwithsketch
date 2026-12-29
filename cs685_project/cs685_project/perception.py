import time

import numpy as np
from geometry_msgs.msg import PointStamped
from rclpy.duration import Duration
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
import tf2_geometry_msgs  # registers PointStamped with tf2

from . import detector
from .geometry import quat_to_matrix


def _decode_depth(msg):
    dtype = np.float32 if msg.encoding == '32FC1' else np.uint16
    dep = np.frombuffer(msg.data, dtype).reshape(msg.height, msg.width).astype(np.float32)
    if msg.encoding != '32FC1':
        dep = dep / 1000.0
    return dep


class MarkerLocator:

    def __init__(self, node, tf_buffer):
        from visualization_msgs.msg import MarkerArray
        self.node = node
        self.tf = tf_buffer
        self.latest = {}
        node.create_subscription(MarkerArray, '/aruco/marker_array', self._markers, 10)

    def _markers(self, msg):
        for m in msg.markers:
            self.latest[m.text] = (time.time(), m)

    def position(self, name, below=0.028, max_age=1.0, samples=5, timeout=5.0):
        points = []
        end = time.time() + timeout
        seen_at = 0
        while len(points) < samples and time.time() < end:
            entry = self.latest.get(name)
            if entry and entry[0] > seen_at and time.time() - entry[0] < max_age:
                seen_at = entry[0]
                p = PointStamped()
                p.header = entry[1].header
                p.header.stamp = Time().to_msg()
                p.point = entry[1].pose.position
                try:
                    q = self.tf.transform(p, 'map', timeout=Duration(seconds=0.5)).point
                    points.append((q.x, q.y, q.z - below))
                except Exception:
                    pass
            time.sleep(0.05)
        if not points:
            return None
        return np.median(points, axis=0).tolist()


class Camera:

    def __init__(self, node, tf_buffer, model, rgb_topic, depth_topic, info_topic, rotate, min_depth, device=0,
                 imgsz=None, views=None):
        self.node = node
        self.imgsz = imgsz
        self.views = views
        self.tf = tf_buffer
        self.model = model
        self.rotate = rotate
        self.min_depth = min_depth
        self.device = device
        self.rgb = None
        self.depth = None
        self.info = None
        node.create_subscription(Image, rgb_topic, self._rgb, qos_profile_sensor_data)
        node.create_subscription(Image, depth_topic, self._depth, qos_profile_sensor_data)
        node.create_subscription(CameraInfo, info_topic, self._info, qos_profile_sensor_data)

    def _rgb(self, msg):
        self.rgb = msg

    def _depth(self, msg):
        self.depth = msg

    def _info(self, msg):
        self.info = msg

    def fresh_frames(self, after, timeout=5.0):
        end = time.time() + timeout
        while time.time() < end:
            if self.rgb is not None and self.depth is not None and self.info is not None:
                t_rgb = Time.from_msg(self.rgb.header.stamp).nanoseconds * 1e-9
                if t_rgb > after:
                    return self.rgb, self.depth
            time.sleep(0.05)
        return None, None

    def detect(self, labels=None, min_confidence=detector.MIN_CONFIDENCE, settle=0.5, with_points=False):
        rgb, depth = self.fresh_frames(time.time() + settle)
        if rgb is None:
            self.node.get_logger().warning('no camera frames')
            return []
        img = np.frombuffer(rgb.data, np.uint8).reshape(rgb.height, rgb.width, -1)[:, :, :3]
        if rgb.encoding != 'bgr8':
            img = img[:, :, ::-1]
        dep = _decode_depth(depth)
        k = self.info.k
        K = [[k[0], 0.0, k[2]], [0.0, k[4], k[5]], [0.0, 0.0, 1.0]]
        T = self._map_from(rgb.header)
        if T is None:
            return []
        return detector.locate(self.model, img, dep, K, T, self.rotate, self.min_depth, labels, min_confidence,
                               self.device, with_points, self.imgsz, self.views)

    def _map_from(self, header):
        try:
            t = self.tf.lookup_transform('map', header.frame_id, Time.from_msg(header.stamp),
                                         timeout=Duration(seconds=0.5)).transform
        except Exception as e:
            self.node.get_logger().warning('no tf for detection: %s' % e)
            return None
        q, p = t.rotation, t.translation
        T = np.eye(4)
        T[:3, :3] = quat_to_matrix(q.x, q.y, q.z, q.w)
        T[:3, 3] = [p.x, p.y, p.z]
        return T


def head_camera(node, tf_buffer, model):
    return Camera(node, tf_buffer, model, '/camera/color/image_raw', '/camera/depth/image_rect_raw',
                  '/camera/color/camera_info', rotate=True, min_depth=detector.HEAD_MIN_DEPTH,
                  views=detector.HEAD_VIEWS)


def gripper_camera(node, tf_buffer, model):
    return Camera(node, tf_buffer, model, '/gripper_camera/image_raw', '/gripper_camera/depth/image_rect_raw',
                  '/gripper_camera/camera_info', rotate=False, min_depth=detector.GRIPPER_MIN_DEPTH,
                  imgsz=detector.GRIPPER_IMGSZ, views=detector.GRIPPER_VIEWS)


def depth_points(camera, after, timeout=3.0):
    end = time.time() + timeout
    while time.time() < end:
        depth, info = camera.depth, camera.info
        if depth is not None and info is not None and Time.from_msg(depth.header.stamp).nanoseconds * 1e-9 > after:
            dep = _decode_depth(depth)
            v, u = np.nonzero(np.isfinite(dep) & (dep > 0.05))
            d, k = dep[v, u], info.k
            return np.stack([(u - k[2]) * d / k[0], (v - k[5]) * d / k[4], d], 1), depth.header
        time.sleep(0.05)
    return None, None


def between_fingers(camera, max_depth, rows=(0.6, 0.95), cols=(0.4, 0.6)):
    _, depth = camera.fresh_frames(time.time() + 0.3)
    if depth is None:
        return None, None
    dep = _decode_depth(depth)
    h, w = dep.shape
    patch = dep[int(h * rows[0]):int(h * rows[1]), int(w * cols[0]):int(w * cols[1])]
    valid = np.isfinite(patch) & (patch > 0.005)
    near = valid & (patch < max_depth)
    return float(near.mean()), (float(np.median(patch[valid])) if valid.any() else float('nan'))
