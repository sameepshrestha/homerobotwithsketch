import math
import os
import threading
import time

import rclpy
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import Twist
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from tf2_ros import Buffer, TransformListener

from . import llm_goals
from .kb import KnowledgeBase, centroid, point_in_polygon
from .perception import MarkerLocator
from .planner import plan as make_plan
from .skills import Robot
from .waypoints import reaches

MAX_ATTEMPTS = 3
APPROACH = 0.35  # Nav2 stops short of the waypoint; Robot.go_to drives straight in
ITEM_HEIGHT = {'jam_jar': 0.08, 'water_bottle': 0.22, 'milk_carton': 0.17}
ITEM_DEPTH = {'jam_jar': 0.065, 'water_bottle': 0.07, 'milk_carton': 0.06}
FOOD = {'jam_jar', 'milk_carton', 'water_bottle'}

DRAWER_OPEN = 0.40
DRAWER_INSIDE = 0.06  # handle center to inside face of drawer front
DRAWER_FRONT = 0.07  # front wall + handle thickness along pull direction
PLACE_MARGIN = 0.01
IN_HAND_SHARE = 0.28  # min fraction of depth pixels between fingers to count as holding
IN_HAND_MARGIN = 0.015


class Task(Node):

    def __init__(self):
        super().__init__('task')
        share = get_package_share_directory('cs685_project')
        self.declare_parameter('kb', '')
        self.declare_parameter('command', '')
        self.declare_parameter('domain', os.path.join(share, 'config', 'domain.pddl'))
        self.declare_parameter('save_kb', '')
        self.declare_parameter('trace_dir', '')
        self.declare_parameter('item_prompts', os.path.join(share, 'config', 'item_prompts', 'prompts.yaml'))
        if self.get_parameter('command').value:
            llm_goals.warm_up()
        self.tf = Buffer()
        TransformListener(self.tf, self)
        self.robot = Robot(self, self.tf)
        self.markers = MarkerLocator(self, self.tf)
        self._camera = None
        self._gripper_camera = None
        self._handle_camera = None
        self._grasp_depth = None
        if not self.get_parameter('kb').value:
            raise ValueError('set -p kb:=<kb.json> (built by tools/prepare_house.sh)')
        self.kb = KnowledgeBase.load(self.get_parameter('kb').value)
        self.at = None
        self.next_step = None
        self.trace = None
        if self.get_parameter('trace_dir').value:
            from .trace import Trace
            self.trace = Trace(self.get_parameter('trace_dir').value)

    @property
    def camera(self):
        if self._camera is None:
            from . import detector, perception
            model = detector.load(prompts_yaml=self.get_parameter('item_prompts').value)
            self._camera = perception.head_camera(self, self.tf, model)
            self._gripper_camera = perception.gripper_camera(self, self.tf, model)
        return self._camera

    @property
    def gripper_camera(self):
        self.camera
        return self._gripper_camera

    def in_hand(self):
        if self.robot.grip_lost:
            return False
        from .perception import between_fingers
        if self._grasp_depth is None:
            tr = self.robot.tf.lookup_transform('gripper_camera_depth_optical_frame', 'link_grasp_center',
                                                rclpy.time.Time()).transform.translation
            self._grasp_depth = tr.z
        share, median = between_fingers(self.gripper_camera, self._grasp_depth + IN_HAND_MARGIN)
        fingers = self.robot.holding()
        self.get_logger().info(f'in_hand: fingers={fingers} fill={share or 0:.2f} '
                               f'median={median or 0:.3f} limit={self._grasp_depth + IN_HAND_MARGIN:.3f}')
        return fingers and share is not None and share > IN_HAND_SHARE

    def see_close(self, item_id, tries=6, agree=0.006, gap=0.7):
        item_type = self.kb.items[item_id].type
        last = None
        for _ in range(tries):
            hits = [d for d in self.gripper_camera.detect([item_type], settle=0.3, with_points=True) if d.position]
            if hits:
                g = self.robot.frame_origin('link_grasp_center')
                hits.sort(key=lambda d: math.dist(self.robot.in_base(d.position), g))
                d = hits[0]
            else:
                d = None
            if d is None:
                last = None
            elif last is not None and math.dist(d.position, last.position) < agree:
                return d
            last = d
            time.sleep(gap)
        return last

    def locate(self, item_id, near=None):
        item = self.kb.items[item_id]
        if item.type == 'jam_jar':
            # Try the lid ArUco marker first, then fall back to the detector at longer range.
            pos = self.markers.position('jam_jar', timeout=2.0)
            if pos is not None:
                return pos
        hits = [d for d in self.camera.detect([item.type]) if d.position]
        if not hits:
            return None
        ref = near or item.position
        if ref:
            hits.sort(key=lambda d: math.dist(d.position[:2], ref[:2]))
        else:
            hits.sort(key=lambda d: -d.confidence)
        return hits[0].position

    def look_for(self, item_id, fid, wid=None, first=None):
        item = self.kb.items[item_id]
        top = self.kb.furniture[fid].top_height
        views = [list(first)] if first is not None else []
        if item.position and item.relation and item.relation[1] == fid:
            views.append(list(item.position))
        if wid is not None:
            spot = self.place_point(fid, wid)
            yaw = self.kb.waypoints[wid].yaw
            views += [(spot[0] + d * math.cos(yaw), spot[1] + d * math.sin(yaw), top) for d in (0.0, -0.3, 0.3)]
        else:
            cx, cy = centroid(self.kb.furniture[fid].footprint)
            views.append((cx, cy, top))
        pos = None
        for view in views:
            self.robot.look_at(view)
            pos = self.locate(item_id, near=view)
            if pos is not None:
                break
        if pos is not None:
            self.kb.observe_item(item_id, pos, time.time())
            self.get_logger().info(f'saw {item_id} at ({pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f}): '
                                   f'{self.kb.items[item_id].relation}')
        return pos

    def go(self, wid):
        w = self.kb.waypoints[wid]
        self.get_logger().info(f'moving to {wid} ({w.x:.2f}, {w.y:.2f})')
        ok = self.robot.go_to(w.x, w.y, w.yaw, approach=APPROACH, arm_height=self.arm_height(wid))
        self.at = wid if ok else None
        return ok

    def rim(self, fid):
        f = self.kb.furniture[fid]
        if f.kind == 'container' and f.height_range:
            return f.height_range[1] + 0.02
        return f.top_height

    def arm_height(self, wid):
        top = max(self.rim(f) for f in self.kb.waypoints[wid].serves)
        if self.kb.holding:
            grip = self.robot.held_above_bottom
            if grip is None:
                grip = ITEM_HEIGHT.get(self.kb.items[self.kb.holding].type, 0.12) / 2
            return top + grip + 0.10
        return top + 0.10

    def search(self, item_id):
        item = self.kb.items[item_id]
        rx, ry, _ = self.robot.pose()
        surfaces = [f for f in self.kb.furniture.values() if f.kind == 'surface' and self.kb.waypoints_for(f.id)]

        def order(f):
            near = min(math.hypot(w.x - rx, w.y - ry) for w in self.kb.waypoints_for(f.id))
            last_place = 0 if f.id == item.last_place else 1
            kitchen_first = 0 if (item.type in FOOD and f.room == 'kitchen') else 1
            return (last_place, kitchen_first, near)

        for f in sorted(surfaces, key=order):
            todo = list(self.kb.waypoints_for(f.id))
            while todo:
                w = min(todo, key=lambda w: math.hypot(w.x - rx, w.y - ry))
                todo.remove(w)
                if not self.go(w.id):
                    continue
                if self.look_for(item_id, f.id, w.id) is not None:
                    return True
                rx, ry, _ = self.robot.pose()
        return False

    def place_point(self, fid, wid):
        f = self.kb.furniture[fid]
        if f.handle and f.pull:
            depth = ITEM_DEPTH.get(self.kb.items[self.kb.holding].type, 0.07) if self.kb.holding else 0.07
            return self.drawer_place(fid, depth)[0]
        w = self.kb.waypoints[wid]
        cx, cy = centroid(f.footprint)
        arm = w.yaw - math.pi / 2  # direction the arm extends
        best = None
        for k in range(5, 60):
            d = k * 0.02
            x, y = w.x + d * math.cos(arm), w.y + d * math.sin(arm)
            if point_in_polygon(x, y, f.footprint):
                best = (x, y)
                break
        if best is None:
            best = (cx, cy)
        x, y = best[0] + 0.15 * math.cos(arm), best[1] + 0.15 * math.sin(arm)
        if not point_in_polygon(x, y, f.footprint):
            x, y = best
        return [x, y, f.top_height]

    def drawer_place(self, fid, item_depth):
        f = self.kb.furniture[fid]
        hx, hy, _ = f.handle
        px, py = f.pull
        edge = max((x - hx) * px + (y - hy) * py for x, y in f.footprint)
        inside = f.open_distance - DRAWER_INSIDE
        if inside - edge < item_depth + 2 * PLACE_MARGIN:
            return None, None
        d = (edge + inside) / 2
        spot = [hx + px * d, hy + py * d, f.top_height]
        return spot, (inside - d, inside + DRAWER_FRONT - d)

    def nearest_equivalent(self, wid):
        serves = set(self.kb.waypoints[wid].serves)
        same = [w for w in self.kb.waypoints.values() if set(w.serves) & serves]
        nxt = self.next_step
        if nxt and nxt[0] in ('grab_from_surface', 'grab_from_container'):
            it = self.kb.items.get(nxt[1][0])
            if it is not None and it.position is not None:
                ix, iy = it.position[0], it.position[1]
                ok = [w for w in same if reaches(w, ix, iy)]
                if not ok:
                    self.get_logger().warning(f'no waypoint for {sorted(serves)} reaches {it.id} '
                                              f'at ({ix:.2f}, {iy:.2f}); using nearest')
                return min(ok or same, key=lambda w: math.hypot(w.x - ix, w.y - iy)).id
        rx, ry, _ = self.robot.pose()
        return min(same, key=lambda w: math.hypot(w.x - rx, w.y - ry)).id

    def step(self, name, args):
        log = self.get_logger()
        log.info(f"step: {name} {' '.join(args)}")
        if name == 'move_to':
            ok = self.go(self.nearest_equivalent(args[1]))
            if self.kb.holding and not self.in_hand():
                log.warning(f'{self.kb.holding} dropped on the way')
                dropped = self.kb.items[self.kb.holding]
                dropped.status, dropped.relation, dropped.position = 'not_seen', None, None
                self.kb.holding = None
                self.robot.forget_grip()
                return False
            return ok
        if name in ('grab_from_surface', 'grab_from_container', 'put_on', 'put_in'):
            args = list(args)
            if self.at and args[1] in self.kb.waypoints[self.at].serves:
                args[2] = self.at
        if name in ('open', 'close'):
            fid = args[0]
            f = self.kb.furniture[fid]
            if not (f.handle and f.pull):
                log.error(f'no handle known for {fid}')
                return False
            if name == 'open':
                cam = self._gripper_camera
                if cam is None:
                    if self._handle_camera is None:
                        from . import perception
                        self._handle_camera = perception.gripper_camera(self, self.tf, None)
                    cam = self._handle_camera
                pulled = self.robot.open_drawer(f.handle, DRAWER_OPEN, cam)
                if pulled is None:
                    return False
                f.open_distance = pulled
                self.kb.set_container_state(fid, 'open')
                return True
            ok = self.robot.close_drawer(f.handle)
            if ok:
                f.open_distance = 0.0
                self.kb.set_container_state(fid, 'closed')
            return ok
        if name in ('grab_from_surface', 'grab_from_container'):
            item_id, fid, wid = args
            top = self.kb.furniture[fid].top_height
            if self.look_for(item_id, fid, wid) is None:
                log.warning(f'{item_id} not found where expected; will search again')
                it = self.kb.items[item_id]
                it.status, it.relation, it.position = 'not_seen', None, None
                return False
            ok = self.robot.grab(lambda: self.locate(item_id), top, lambda: self.see_close(item_id),
                                 ITEM_DEPTH.get(self.kb.items[item_id].type, 0.06), self.in_hand,
                                 rim=self.rim(fid), turn=self.kb.furniture[fid].kind == 'surface')
            if ok:
                self.kb.set_holding(item_id)
            else:
                log.warning('grab failed')
                self.look_for(item_id, fid, wid)
            return ok
        if name in ('put_on', 'put_in'):
            item_id, fid, wid = args
            f = self.kb.furniture[fid]
            if not self.in_hand():
                log.warning(f'{item_id} no longer in gripper')
                it = self.kb.items[item_id]
                it.status, it.relation, it.position = 'not_seen', None, None
                self.kb.holding = None
                self.robot.forget_grip()
                return False
            front = None
            if f.handle and f.pull:
                spot, front = self.drawer_place(fid, ITEM_DEPTH.get(self.kb.items[item_id].type, 0.07))
                if front is None:
                    log.warning(f'{fid} only open {f.open_distance:.2f} m: {item_id} does not fit')
                    return False
            else:
                spot = self.place_point(fid, wid)
            seen = self.robot.put(spot, f.top_height, ITEM_HEIGHT.get(self.kb.items[item_id].type, 0.12),
                                  lambda: self.see_close(item_id), rim=self.rim(fid), front=front,
                                  turn=f.kind == 'surface')
            self.kb.holding = None
            if seen is None:
                self.robot.clear_view()
                seen = self.look_for(item_id, fid, wid, first=spot)
            if seen is None:
                log.warning(f'cannot see {item_id} after placing')
                self.kb.items[item_id].status = 'not_seen'
                self.kb.items[item_id].relation = None
                self.kb.items[item_id].last_place = fid
                return False
            self.kb.observe_item(item_id, seen, time.time())
            rel = self.kb.items[item_id].relation
            log.info(f'placed {item_id} at ({seen[0]:.2f}, {seen[1]:.2f}, {seen[2]:.2f}): {rel}')
            return rel == ['on' if name == 'put_on' else 'in', fid]
        log.error(f'unknown step {name}')
        return False

    def run(self):
        log = self.get_logger()
        command = self.get_parameter('command').value
        tr = self.trace
        if tr:
            tr.text('command.txt', command + '\n')
            tr.json('kb_start.json', self.kb.to_dict())
        parsed = llm_goals.translate(command, self.kb, log=log.info)
        if tr:
            if isinstance(parsed, llm_goals.Question):
                tr.json('translation.json', {'command': command, 'goals': None,
                                             'question': {'text': parsed.text, 'options': parsed.options}})
            else:
                tr.json('translation.json', {'command': command, 'goals': parsed, 'question': None})
            tr.end()
        if isinstance(parsed, llm_goals.Question):
            log.error(f'need clarification: {parsed.text} {parsed.options}')
            return False
        goals = parsed
        log.info(f'goals: {goals}')
        domain = self.get_parameter('domain').value
        for attempt in range(1, MAX_ATTEMPTS + 1):
            for _, iid, _ in goals:
                if self.kb.items[iid].status != 'seen':
                    if tr:
                        tr.stage(f'search_{iid}')
                        tr.json('kb_before.json', self.kb.to_dict())
                    found = self.search(iid)
                    if tr:
                        tr.json('kb_after.json', self.kb.to_dict())
                        tr.end(ok=found)
                    if not found:
                        log.error(f'could not find {iid}')
                        return False
            problem = self.kb.pddl_problem(goals, robot_at=self.at)
            t0 = time.time()
            steps = make_plan(domain, problem)
            if tr:
                tr.stage(f'plan_attempt_{attempt}')
                tr.json('plan.json', {'attempt': attempt, 'seconds': round(time.time() - t0, 2),
                                      'steps': None if steps is None else [[n, list(a)] for n, a in steps]})
                tr.end(ok=steps is not None)
            if steps is None:
                log.error(f'no plan found for {goals}')
                return False
            log.info(f"plan (attempt {attempt}): {[f'{n}({chr(44).join(a)})' for n, a in steps]}")
            ok = True
            for i, (n, a) in enumerate(steps):
                self.next_step = steps[i + 1] if i + 1 < len(steps) else None
                if tr:
                    tr.stage(f"{n}_{'_'.join(a)}")
                    tr.json('kb_before.json', self.kb.to_dict())
                done = self.step(n, a)
                if tr:
                    tr.json('kb_after.json', self.kb.to_dict())
                    tr.end(ok=bool(done), step=n, args=list(a))
                if not done:
                    ok = False
                    break
            if ok and all(self.kb.items[iid].relation == [rel, fid] for rel, iid, fid in goals):
                log.info('done: all goals confirmed')
                if tr:
                    tr.stage('done')
                    tr.json('result.json', {'ok': True, 'goals': goals, 'relations': {
                        iid: self.kb.items[iid].relation for _, iid, _ in goals}})
                    tr.end(ok=True)
                return True
            log.warning('step failed or goal not confirmed; replanning')
        log.error(f'gave up after {MAX_ATTEMPTS} attempts')
        if tr:
            tr.stage('gave_up')
            tr.end(ok=False)
        return False


def main():
    rclpy.init()
    node = Task()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    threading.Thread(target=executor.spin, daemon=True).start()
    time.sleep(2.0)  # let tf populate
    try:
        node.run()
    finally:
        node.robot.cmd.publish(Twist())
        save_path = node.get_parameter('save_kb').value
        if save_path:
            node.kb.save(save_path)
        rclpy.shutdown()
