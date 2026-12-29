import math
import threading
import time

import rclpy
from geometry_msgs.msg import Twist
from rclpy.executors import MultiThreadedExecutor

from .task import Task


def main():
    rclpy.init()
    t = Task()
    t.declare_parameter('out', '')
    t.declare_parameter('stop_when_all_found', True)
    ex = MultiThreadedExecutor()
    ex.add_node(t)
    threading.Thread(target=ex.spin, daemon=True).start()
    time.sleep(3)
    log = t.get_logger()
    kb = t.kb
    types = {i.type for i in kb.items.values()}
    todo = [w for w in kb.waypoints.values()
            if any(kb.furniture[f].kind == 'surface' for f in w.serves)]
    rx, ry, _ = t.robot.pose()
    found = set()
    while todo:
        w = min(todo, key=lambda w: math.hypot(w.x - rx, w.y - ry))
        todo.remove(w)
        if not t.go(w.id):
            log.warning('could not reach %s' % w.id)
            continue
        rx, ry, _ = t.robot.pose()
        for fid in w.serves:
            f = kb.furniture[fid]
            if f.kind != 'surface':
                continue
            spot = t.place_point(fid, w.id)
            for d in (0.0, -0.4, 0.4):
                t.robot.look_at((spot[0] + d * math.cos(w.yaw), spot[1] + d * math.sin(w.yaw), f.top_height))
                for det in t.camera.detect(sorted(types)):
                    if det.position is None:
                        continue
                    item = kb.items_of_type(det.label)[0]  # one item of each type for now
                    if item.id in found:
                        continue
                    kb.observe_item(item.id, det.position, time.time())
                    if item.relation:
                        found.add(item.id)
                        log.info('found %s at (%.2f, %.2f, %.2f): %s (%.2f)'
                                 % ((item.id,) + tuple(det.position) + (item.relation, det.confidence)))
        if t.get_parameter('stop_when_all_found').value and len(found) == len(kb.items):
            break
    missing = [i for i in kb.items if i not in found]
    log.info('scan done: found %s, not found %s' % (sorted(found), missing))
    out = t.get_parameter('out').value
    if out:
        kb.save(out)
        log.info('saved %s' % out)
    t.robot.cmd.publish(Twist())
    rclpy.shutdown()
