import json
import os
import threading
import time

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from rclpy.duration import Duration
from rclpy.executors import MultiThreadedExecutor
from rclpy.time import Time

from .geometry import quat_to_matrix
from .perception import head_camera
from .task import Task


def save_view(t, cam, path, **extra):
    rgb, depth = cam.fresh_frames(time.time() + 0.5)
    if rgb is None:
        return False
    # Wait briefly in case camera TF arrives slightly after the image
    try:
        tf = t.tf.lookup_transform('map', rgb.header.frame_id, Time.from_msg(rgb.header.stamp),
                                   timeout=Duration(seconds=1.0)).transform
    except Exception as e:
        t.get_logger().warning('save_view: no camera pose for this image (%s), skipping' % e)
        return False
    q = tf.rotation
    T = np.eye(4)
    T[:3, :3] = quat_to_matrix(q.x, q.y, q.z, q.w)
    T[:3, 3] = [tf.translation.x, tf.translation.y, tf.translation.z]
    img = np.frombuffer(rgb.data, np.uint8).reshape(rgb.height, rgb.width, -1)[:, :, :3]
    if rgb.encoding == 'bgr8':
        img = img[:, :, ::-1]
    dep = np.frombuffer(depth.data, np.float32).reshape(depth.height, depth.width)
    np.savez_compressed(path, rgb=img, depth=dep, K=np.array(cam.info.k).reshape(3, 3), T_map_cam=T, **extra)
    return True


def collect_poses(t, poses_path, out):
    log = t.get_logger()
    with open(poses_path) as f:
        vps = json.load(f)['viewpoints']
    prog_path = os.path.join(out, 'progress.json')
    progress = {'viewpoints': {}, 'views': 0}
    if os.path.isfile(prog_path):
        with open(prog_path) as f:
            progress = json.load(f)
    cam = head_camera(t, t.tf, None)
    for v in vps:
        if v['id'] in progress['viewpoints']:
            continue
        start = time.time()
        ok = t.robot.go_to(v['x'], v['y'], v['yaw'])
        n = 0
        if ok:
            for k, (pan, tilt) in enumerate(v['looks']):
                t.robot.send({'joint_head_pan': pan, 'joint_head_tilt': tilt}, duration=1.5)
                t.robot.wait_until_still('joint_head_pan', quiet=1.0)
                if save_view(t, cam, os.path.join(out, 'view_%s_%02d.npz' % (v['id'], k)),
                             waypoint=v['id'], pan=pan, tilt=tilt):
                    n += 1
        else:
            log.warning('could not reach %s (%.2f, %.2f)' % (v['id'], v['x'], v['y']))
        px, py, _ = t.robot.pose()
        progress['viewpoints'][v['id']] = {'reached': bool(ok), 'views': n, 'seconds': int(time.time() - start),
                                           'pose': [round(px, 3), round(py, 3)]}
        progress['views'] += n
        with open(prog_path, 'w') as f:
            json.dump(progress, f, indent=1)
        log.info('%s: %s, %d views (%d of %d viewpoints done, %d views in all)' % (
            v['id'], 'reached' if ok else 'NOT reached', n, len(progress['viewpoints']), len(vps), progress['views']))
    with open(os.path.join(out, 'COMPLETE'), 'w') as f:
        f.write('%d views\n' % progress['views'])
    log.info('saved %d views to %s' % (progress['views'], out))


def main():
    rclpy.init()
    t = Task()
    t.declare_parameter('out', os.path.expanduser('~/cs685_views'))
    t.declare_parameter('poses', '')
    out = t.get_parameter('out').value
    poses = t.get_parameter('poses').value
    os.makedirs(out, exist_ok=True)
    ex = MultiThreadedExecutor()
    ex.add_node(t)
    threading.Thread(target=ex.spin, daemon=True).start()
    time.sleep(6)
    try:
        if not poses:
            t.get_logger().error('collect_views requires -p poses:=<viewpoints.json>')
            return
        collect_poses(t, poses, out)
    finally:
        t.robot.cmd.publish(Twist())
        rclpy.shutdown()
