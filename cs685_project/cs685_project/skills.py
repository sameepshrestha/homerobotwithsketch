import math
import time

import numpy as np

from control_msgs.action import FollowJointTrajectory
from geometry_msgs.msg import PointStamped, PoseStamped, Twist
from nav2_msgs.action import NavigateToPose
from rclpy.action import ActionClient
from rclpy.duration import Duration
from rclpy.time import Time
from sensor_msgs.msg import JointState
from std_srvs.srv import Empty
from trajectory_msgs.msg import JointTrajectoryPoint
import tf2_geometry_msgs  # registers PointStamped TF transforms

from .geometry import (
    fit_handle, grasp_past_center, grasp_plan, measure_item, quat_to_matrix,
    release_grasp_z, rotate_about, wrist_yaw_for_shift,
)

GRIPPER_OPEN = 0.5
GRIPPER_CLOSED = -0.376
GRIPPER_STEP = 0.04
SQUEEZE = 0.1
TEST_LIFT = 0.03
GRIP_LOSS_TIME = 0.4
GRIP_STOP = -0.22
GRIP_GAP = 0.015  # min gap above command to count as finger resistance
HOLDING = -0.04
LIFT_CLEARANCE = 0.10

HELD_TURN_ACC = 0.8

HANDLE_OPEN = 0.25  # finger opening around a drawer handle (rolled 90 deg)
HANDLE_SEAT = 0.02
HANDLE_PUSH_PAST = 0.06
HANDLE_HELD = -0.215  # above this when closed means fingers are on the bar
HANDLE_FIRM = -0.17  # below this is a shallow grip, so regrip further in
HANDLE_REGRIP_PUSH = 0.03
HANDLE_FRAMES = 3
HANDLE_AGREE = 0.008
HANDLE_RELEASE = -0.05  # opening wider pushes the drawer back in
HANDLE_RELEASE_PUSH = 0.015
ARM_MAX = 0.52
PUSH_SIDE = 0.15  # offset beside handle when pushing drawer shut
PUSH_PAST = 0.05

WRIST_TO_GRASP = 0.27
FINGERS_ABOVE_TOP = 0.06
RELEASE_GAP = 0.01
MAX_WRIST_SHIFT = 0.07  # sideways error corrected by wrist yaw; larger realigns base
MAX_WRIST_YAW = 0.45
FINE_TOLERANCE = 0.008
WRIST_YAW_AXIS = (0.0, 0.0, -1.0)

CLEAR_VIEW_LIFT = 1.0
CLEAR_VIEW_LOW = 0.5
POSE_TOLERANCE = 0.03
ARM_TAKES_UP = (0.05, 0.15)  # allowable approach error toward/away from furniture
HOVER = 0.08
APPROACH_GAP = 0.12
SHORT_HOP = 0.6


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def angle_diff(a, b):
    return math.atan2(math.sin(a - b), math.cos(a - b))


class Robot:

    def __init__(self, node, tf_buffer):
        self.node = node
        self.log = node.get_logger()
        self.tf = tf_buffer
        self.nav = ActionClient(node, NavigateToPose, 'navigate_to_pose')
        self.traj = ActionClient(node, FollowJointTrajectory, '/stretch_controller/follow_joint_trajectory')
        self.cmd = node.create_publisher(Twist, '/stretch/cmd_vel', 10)
        self.nomotion = node.create_client(Empty, '/request_nomotion_update')
        self.joints = {}
        self.grip_target = None
        self.grip_lost = False
        self.grip_since = None
        self._empty_after_loss = False
        self.handle_fix = {}  # closed handle -> measured map position
        self.leave = None
        self.held_pitch = 0.0
        self.held_above_bottom = None
        self.held_past_center = 0.0
        node.create_subscription(JointState, '/stretch/joint_states', self._joints, 10)

    def _joints(self, msg):
        readings = dict(zip(msg.name, msg.position))
        self.joints.update(readings)
        finger = readings.get('joint_gripper_finger_left')
        if finger is not None and self.grip_target is not None and not self.grip_lost:
            now = time.monotonic()
            if finger > GRIP_STOP and finger - self.grip_target > GRIP_GAP:
                self.grip_since = None
            elif self.grip_since is None:
                self.grip_since = now
            elif now - self.grip_since >= GRIP_LOSS_TIME:
                self.grip_lost = True
                self.log.warning(f'grip lost: finger={finger:.3f} target={self.grip_target:.3f}')

    def _wait(self, future, timeout):
        end = time.time() + timeout
        while not future.done() and time.time() < end:
            time.sleep(0.05)
        return future.done()

    def _wait_making_progress(self, future, x, y, timeout, stall=240.0, step=0.05):
        best, best_at = math.inf, time.time()
        end = time.time() + timeout
        near_stall = 20.0
        while not future.done() and time.time() < end:
            if self.grip_lost:
                return False
            time.sleep(0.5)
            px, py, _ = self.pose()
            dist = math.hypot(x - px, y - py)
            if dist < best - step:
                best, best_at = dist, time.time()
            elif time.time() - best_at > (near_stall if dist < SHORT_HOP else stall):
                self.log.warning(f'nav2 stalled for {time.time() - best_at:.0f} s, {dist:.2f} m from goal')
                return False
        return future.done()

    def relocalize(self, times=5):
        if not self.nomotion.service_is_ready():
            return
        for _ in range(times):
            self.nomotion.call_async(Empty.Request())
            time.sleep(0.4)

    def pose(self, timeout=60.0):
        end = time.time() + timeout
        while True:
            try:
                t = self.tf.lookup_transform('map', 'base_link', Time()).transform
                break
            except Exception:
                if time.time() > end:
                    raise
                time.sleep(0.5)
        return t.translation.x, t.translation.y, yaw_of(t.rotation)

    def in_frame(self, xyz_base, frame):
        p = PointStamped()
        p.header.frame_id = 'base_link'
        p.point.x, p.point.y, p.point.z = xyz_base
        q = self.tf.transform(p, frame, timeout=Duration(seconds=1.0)).point
        return q.x, q.y, q.z

    def points_in_base(self, points, frame='map', stamp=None):
        t = self.tf.lookup_transform('base_link', frame, stamp or Time(), timeout=Duration(seconds=1.0)).transform
        q, p = t.rotation, t.translation
        R = quat_to_matrix(q.x, q.y, q.z, q.w)
        return np.asarray(points) @ R.T + np.array([p.x, p.y, p.z])

    def in_base(self, xyz, frame='map'):
        p = PointStamped()
        p.header.frame_id = frame
        p.point.x, p.point.y, p.point.z = xyz
        q = self.tf.transform(p, 'base_link', timeout=Duration(seconds=1.0)).point
        return q.x, q.y, q.z

    def frame_origin(self, frame):
        t = self.tf.lookup_transform('base_link', frame, Time()).transform.translation
        return t.x, t.y, t.z

    def go_to(self, x, y, yaw, approach=0.0, timeout=540.0, arm_height=None, retry=True):
        if self.grip_lost:
            return False
        if abs(self.joints.get('joint_wrist_yaw', 0.0)) <= 1.0:
            if not self.holding():
                self.clear_view()
            elif self.leave is not None:
                self.stow_arm()
        self.back_out()
        if approach <= 0:
            return self._nav_to(x, y, yaw, timeout)
        toward = yaw - math.pi / 2  # direction from waypoint toward furniture
        sx, sy = x - approach * math.cos(toward), y - approach * math.sin(toward)
        if not self._nav_to(sx, sy, toward, timeout):
            return False
        if arm_height is not None:
            self.stow_arm()
            self._lift_to(arm_height)
        # Drive straight in while facing the furniture before turning parallel to it.
        self.leave = (toward, approach)
        for _ in range(3):
            self.relocalize()
            px, py, _ = self.pose()
            short = (x - px) * math.cos(toward) + (y - py) * math.sin(toward)
            if abs(short) <= POSE_TOLERANCE:
                break
            self.drive(short)
        self.turn_to(yaw)
        self.relocalize()
        px, py, heading = self.pose()
        along = (x - px) * math.cos(heading) + (y - py) * math.sin(heading)
        if abs(along) > 0.03:
            self.drive(along)
        px, py, pyaw = self.pose()
        if abs(angle_diff(yaw, pyaw)) > 0.05:
            self.log.warning(f'go_to: heading {math.degrees(angle_diff(yaw, pyaw)):.1f} deg off; turning again')
            self.turn_to(yaw)
            px, py, pyaw = self.pose()
        along = (x - px) * math.cos(pyaw) + (y - py) * math.sin(pyaw)
        short = (x - px) * math.cos(toward) + (y - py) * math.sin(toward)
        self.log.info(f'go_to: at ({px:.3f}, {py:.3f}, {math.degrees(pyaw):.1f} deg), err along={along:.3f} m, short={short:.3f} m')
        if not -ARM_TAKES_UP[0] <= short <= ARM_TAKES_UP[1]:
            self.log.warning(f'go_to: {short:.3f} m short of furniture exceeds arm reach margin')
        ok = (not self.grip_lost and abs(angle_diff(yaw, pyaw)) < 0.1 and abs(along) <= 2 * POSE_TOLERANCE
              and -ARM_TAKES_UP[0] <= short <= ARM_TAKES_UP[1])
        if not ok and retry and not self.grip_lost:
            self.log.warning('go_to: backing out and retrying approach')
            return self.go_to(x, y, yaw, approach, timeout, arm_height, retry=False)
        return ok

    def back_out(self):
        if self.leave is None:
            return
        toward, distance = self.leave
        self.leave = None
        self.turn_to(toward)
        self.drive(-distance)

    def _hop(self, x, y, yaw):
        px, py, _ = self.pose()
        d = math.hypot(x - px, y - py)
        if d > 0.02:
            self.turn_to(math.atan2(y - py, x - px), tolerance=0.05)
            self.drive(d)
        self.turn_to(yaw)
        return not self.grip_lost

    def _nav_to(self, x, y, yaw, timeout):
        px, py, _ = self.pose()
        dist = math.hypot(x - px, y - py)
        if dist < SHORT_HOP:
            return self._hop(x, y, yaw)
        heading = math.atan2(y - py, x - px)
        timeout = max(timeout, 360.0 + 120.0 * dist)
        self.turn_to(heading, tolerance=0.15)
        if self.grip_lost:
            return False
        self.nav.wait_for_server()
        goal = NavigateToPose.Goal()
        goal.pose = PoseStamped()
        goal.pose.header.frame_id = 'map'
        goal.pose.pose.position.x = float(x)
        goal.pose.pose.position.y = float(y)
        goal.pose.pose.orientation.z = math.sin(heading / 2)
        goal.pose.pose.orientation.w = math.cos(heading / 2)
        sent = self.nav.send_goal_async(goal)
        if not self._wait(sent, 30) or not sent.result().accepted:
            self.log.warning('nav2 rejected goal')
            return False
        result = sent.result().get_result_async()
        ok = self._wait_making_progress(result, x, y, timeout)
        if not ok or self.grip_lost:
            self.log.warning('cancelling nav2 goal')
            sent.result().cancel_goal_async()
            time.sleep(1.0)
        elif result.result().status != 4:  # GoalStatus.STATUS_SUCCEEDED
            self.log.warning(f'nav2 finished with status {result.result().status}')
            ok = False
        px, py, _ = self.pose()
        if self.grip_lost or (not ok and math.hypot(x - px, y - py) > SHORT_HOP):
            return False
        return self._hop(x, y, yaw)

    def turn_to(self, yaw, tolerance=0.03, timeout=360.0):
        end = time.time() + timeout
        err = angle_diff(yaw, self.pose()[2])
        best, best_at = abs(err), time.time()
        held = self.holding()
        rate = 0.0
        while time.time() < end and not self.grip_lost:
            err = angle_diff(yaw, self.pose()[2])
            if abs(err) < tolerance:
                break
            if abs(err) < best - math.radians(1.0):
                best, best_at = abs(err), time.time()
            elif time.time() - best_at > 20.0:
                self.log.warning(f'turn_to stalled, {math.degrees(err):.1f} deg off')
                break
            t = Twist()
            want = max(-0.8, min(0.8, 2.0 * err))
            step = HELD_TURN_ACC * 0.1
            rate = max(rate - step, min(rate + step, want)) if held else want
            t.angular.z = rate
            self.cmd.publish(t)
            time.sleep(0.1)
        self.cmd.publish(Twist())
        time.sleep(0.5)
        err = angle_diff(yaw, self.pose()[2])
        if abs(err) >= tolerance:
            self.log.warning(f'turn_to {yaw:.2f}: still {math.degrees(err):.1f} deg off')
        return not self.grip_lost and abs(err) < tolerance

    def drive(self, distance, tolerance=0.01, timeout=120.0, stall=10.0):
        x0, y0, yaw = self.pose()
        end = time.time() + timeout
        err = distance
        best, best_at = abs(err), time.time()
        while time.time() < end and not self.grip_lost:
            x, y, _ = self.pose()
            done = (x - x0) * math.cos(yaw) + (y - y0) * math.sin(yaw)
            err = distance - done
            if abs(err) < tolerance:
                break
            if abs(err) < best - 0.002:
                best, best_at = abs(err), time.time()
            elif time.time() - best_at > stall:
                break
            t = Twist()
            t.linear.x = max(-0.25, min(0.25, 2.0 * err))
            if abs(t.linear.x) < 0.05:
                t.linear.x = math.copysign(0.05, err)
            self.cmd.publish(t)
            time.sleep(0.1)
        self.cmd.publish(Twist())
        time.sleep(0.5)
        if abs(err) >= tolerance:
            self.log.warning(f'drive {distance:.3f}: stopped {err:.3f} m short')
        return not self.grip_lost and abs(err) < tolerance

    def send(self, positions, duration=2.0):
        self.traj.wait_for_server()
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = list(positions)
        point = JointTrajectoryPoint()
        point.positions = [float(v) for v in positions.values()]
        point.time_from_start = Duration(seconds=duration).to_msg()
        goal.trajectory.points = [point]
        sent = self.traj.send_goal_async(goal)
        if not self._wait(sent, 20) or not sent.result().accepted:
            self.log.warning(f'trajectory for {list(positions)} rejected')
            return
        self._wait(sent.result().get_result_async(), 60)

    def wait_until_still(self, joint, quiet=2.0, timeout=30.0, threshold=0.003):
        end = time.time() + timeout
        ref, since = self.joints[joint], time.time()
        while time.time() < end:
            now, v = time.time(), self.joints[joint]
            if abs(v - ref) >= threshold:
                ref, since = v, now
            elif now - since >= quiet:
                return True
            time.sleep(0.05)
        return False

    def move(self, joint, target, tolerance=0.005, tries=3):
        command = target
        corrections = resends = 0
        while True:
            before = self.joints[joint]
            self.send({joint: command})
            self.wait_until_still(joint)
            error = target - self.joints[joint]
            if abs(error) < tolerance:
                break
            if abs(self.joints[joint] - before) < tolerance:
                resends += 1  # joint blocked or command dropped
                if resends > 3:
                    break
                continue
            corrections += 1
            if corrections >= tries:
                break
            command = target if abs(error) > 0.03 else command + error
        error = target - self.joints[joint]
        if tries > 1 and abs(error) >= tolerance:
            self.log.warning(f'move {joint} to {target:.3f}: stopped at {self.joints[joint]:.3f} ({error:.3f} short)')
        return self.joints[joint]

    def gripper_position(self):
        return self.frame_origin('link_grasp_center')

    def _lift_to(self, z):
        self.move('joint_lift', self.joints['joint_lift'] + z - self.gripper_position()[2])

    def _extend_to(self, y, tries=3, max_ext=None):
        ext = max(0.0, self.joints['wrist_extension'] + self.gripper_position()[1] - y)
        if max_ext is not None:
            ext = min(max_ext, ext)
        self.move('wrist_extension', ext, tries=tries)

    def holding(self):
        finger = self.joints.get('joint_gripper_finger_left', 1.0)
        if self.grip_target is not None:
            return not self.grip_lost and finger < GRIPPER_OPEN - 0.1
        return not self._empty_after_loss and HOLDING < finger < GRIPPER_OPEN - 0.1

    def forget_grip(self):
        # Keep the hand treated as empty if a dropped item left the fingers partially closed.
        self._empty_after_loss = self.grip_lost
        self.grip_target = None
        self.grip_lost = False
        self.grip_since = None
        self.held_above_bottom = None
        self.held_pitch = self.held_past_center = 0.0

    def stow_arm(self):
        self.move('wrist_extension', 0.0)
        if abs(self.joints.get('joint_wrist_yaw', 0.0)) > 1.0 and self.joints.get('joint_lift', 1.0) < CLEAR_VIEW_LIFT - 0.02:
            # Lift back up before unfolding from clear_view so the gripper clears nearby furniture.
            self.move('joint_lift', CLEAR_VIEW_LIFT)
        self.move('joint_wrist_yaw', 0.0, tolerance=0.02)
        if abs(self.joints.get('joint_wrist_pitch', 0.0)) > 0.02 and not self.holding():
            self.move('joint_wrist_pitch', 0.0, tolerance=0.02)

    def look_at(self, xyz, frame='map'):
        px, py, pz = self.in_base(xyz, frame)
        hx, hy, hz = self.frame_origin('link_head_tilt')
        pan = max(-3.9, min(1.5, math.atan2(py - hy, px - hx)))
        tilt = max(-1.5, min(0.5, math.atan2(pz - hz, math.hypot(px - hx, py - hy))))
        self.send({'joint_head_pan': pan, 'joint_head_tilt': tilt}, duration=1.5)
        self.wait_until_still('joint_head_pan', quiet=1.0)

    def raise_gripper_to(self, z):
        if z - self.gripper_position()[2] > 0.05:
            self.log.warning(f'raise_gripper_to: raising {z - self.gripper_position()[2]:.2f} m next to furniture')
            self.move('wrist_extension', 0.0)
        self._lift_to(z)

    def align_with(self, target_base):
        dx = target_base[0] - self.gripper_position()[0]
        if abs(dx) > 0.01:
            self.drive(dx)

    def aim_at(self, xyz, tries=3):
        for _ in range(tries):
            tx, ty = self.in_base(xyz)[:2]
            gx = self.gripper_position()[0]
            r = math.hypot(tx, ty)
            if r <= abs(gx):
                return False
            turn = angle_diff(math.atan2(ty, tx) + math.acos(gx / r), 0.0)
            if abs(turn) * r < 0.02:
                return True
            self.turn_to(angle_diff(self.pose()[2] + turn, 0.0), tolerance=0.02)
        left = self.in_base(xyz)[0] - self.gripper_position()[0]
        self.log.info(f'aim_at: {left:.3f} m sideways after {tries} turns')
        return abs(left) <= MAX_WRIST_SHIFT

    def grab(self, locate, surface_top, see_close=None, item_depth=0.06, in_hand=None, rim=None, turn=False):
        target = locate()
        if target is None:
            return False
        self.stow_arm()
        tb = self.in_base(target)
        rim = surface_top if rim is None else rim
        if turn:
            self.raise_gripper_to(max(tb[2], rim + HOVER))
            self.aim_at(target)
        else:
            self.align_with(tb)

        tb = self.in_base(locate() or target)
        self.raise_gripper_to(max(tb[2], rim + HOVER))
        if self.move('joint_gripper_finger_left', GRIPPER_OPEN, tolerance=0.05) < 0.3:
            self.log.warning('gripper did not open')
            return False
        self._extend_to(tb[1] + APPROACH_GAP)

        det = see_close() if see_close is not None else None
        dx = self.in_base(det.position)[0] - self.gripper_position()[0] if det is not None else 0.0
        if abs(dx) > MAX_WRIST_SHIFT:
            self.log.info(f'grab: item {dx:.3f} m sideways; realigning base')
            self.move('wrist_extension', 0.0)
            if turn:
                self.aim_at(det.position)
            else:
                self.align_with(self.in_base(det.position))
            self._extend_to(self.in_base(det.position)[1] + APPROACH_GAP)
            det = see_close()
        if det is None:
            self.log.warning('grab: gripper camera missed item; falling back to head estimate')
            front = (tb[0], tb[1] + item_depth / 2, tb[2])
            top = tb[2] + 0.03
        else:
            for _ in range(2):
                front = self.in_base(det.position)
                dx = front[0] - self.gripper_position()[0]
                self.log.info(f'grab: item base ({front[0]:.3f} {front[1]:.3f} {front[2]:.3f}), dx={dx:.3f} m')
                if abs(dx) <= FINE_TOLERANCE:
                    break
                self.shift_gripper_sideways(dx)
                det = see_close() or det
            front = self.in_base(det.position)
            top = front[2] + (det.top - det.position[2]) if det.top is not None else front[2] + 0.03

        size = None
        if det is not None and det.points is not None:
            size = measure_item(self.points_in_base(det.points), surface_top)
        if size is not None:
            center_y = size['center_y']
            top = max(top, size['top'])
            c_map = self.in_frame((size['center_x'], center_y, front[2]), 'map')
            self.log.info(f"grab: measured w={size['width']:.3f} d={size['depth']:.3f} top={size['top']:.3f} "
                          f'center_map=({c_map[0]:.3f} {c_map[1]:.3f})')
        else:
            center_y = front[1] - item_depth / 2
            self.log.warning(f'grab: no item depth points; using depth {item_depth:.3f}')

        # Estimate item center from the supporting surface since a rim can occlude the bottom.
        center_z = (surface_top + top) / 2
        grasp_z, pitch = grasp_plan(center_z, top, surface_top, rim)
        self.log.info(f'grab: grasp_z={grasp_z:.3f} pitch={pitch:.2f} (top={top:.3f} surface={surface_top:.3f} rim={rim:.3f})')

        aim_y = center_y - grasp_past_center(pitch)
        if pitch == 0.0:
            self._lift_grasp_to(grasp_z)
            self._extend_to(aim_y)
        else:
            self._reach_down(pitch, top, aim_y, front[0])
            self._lift_grasp_to(grasp_z)
        g = self.gripper_position()
        self.log.info(f"grab: closing at base ({g[0]:.3f} {g[1]:.3f} {g[2]:.3f}), aim_y={aim_y:.3f}, "
                      f"ext={self.joints['wrist_extension']:.3f}")
        self._close_on_item()
        if not self.holding():
            self.log.warning(f"grab: closed on nothing ({self.joints['joint_gripper_finger_left']:.3f})")
            return self._give_up_grab()

        up = max(LIFT_CLEARANCE, rim + LIFT_CLEARANCE / 2 - surface_top)
        start = self.joints['joint_lift']
        if self.grip_target is not None:
            self.move('joint_lift', start + TEST_LIFT)
            lifted = self.joints['joint_lift'] - start
            if self.grip_lost or lifted < TEST_LIFT / 2:
                self.log.warning(f'grab: test lift failed after {lifted:.3f} m')
                return self._give_up_grab(lower=max(0.0, lifted))
        self.move('joint_lift', start + up)
        if self.grip_lost:
            return self._give_up_grab(lower=max(0.0, self.joints['joint_lift'] - start))
        if in_hand is not None and not in_hand():
            self.log.warning('grab: nothing detected between fingers')
            return self._give_up_grab(lower=up)
        self.stow_arm()
        if self.grip_lost:
            self.forget_grip()
            return False
        self.held_above_bottom = grasp_z - surface_top
        self.held_pitch = pitch
        self.held_past_center = center_y - aim_y
        return True

    def _lift_grasp_to(self, z, tries=3):
        for _ in range(tries):
            dz = z - self.gripper_position()[2]
            if abs(dz) < 0.004:
                break
            self.move('joint_lift', self.joints['joint_lift'] + dz)

    def _reach_down(self, pitch, top, y, x):
        drop = WRIST_TO_GRASP * math.sin(-pitch)
        self.move('joint_lift', self.joints['joint_lift'] + drop + 0.02)
        self.move('joint_wrist_pitch', pitch, tolerance=0.02)
        self._lift_grasp_to(top + FINGERS_ABOVE_TOP)
        self._extend_to(y)
        dx = x - self.gripper_position()[0]
        if abs(dx) > FINE_TOLERANCE:
            self.shift_gripper_sideways(dx)
        self.log.info(f"grab: pitched {self.joints['joint_wrist_pitch']:.2f}, dx={x - self.gripper_position()[0]:.3f} m")

    def _close_on_item(self):
        self.forget_grip()
        finger = self.joints['joint_gripper_finger_left']
        while finger > GRIPPER_CLOSED + 0.005:
            before = finger
            finger = self.move('joint_gripper_finger_left', max(finger - GRIPPER_STEP, GRIPPER_CLOSED),
                               tolerance=0.01, tries=1)
            if before - finger < 0.01:  # stalled on item
                target = max(GRIPPER_CLOSED, finger - SQUEEZE)
                measured = self.move('joint_gripper_finger_left', target, tolerance=0.01, tries=1)
                self.grip_target = target
                self.grip_since = None
                self.grip_lost = measured <= GRIP_STOP or measured - target <= GRIP_GAP
                self.log.info(f'grip: contact={finger:.3f} target={target:.3f} settled={measured:.3f}')
                break

    def _open_slowly(self):
        self.forget_grip()
        finger = self.joints['joint_gripper_finger_left']
        while finger < GRIPPER_OPEN - 0.01:
            before = finger
            finger = self.move('joint_gripper_finger_left', min(finger + GRIPPER_STEP, GRIPPER_OPEN),
                               tolerance=0.01, tries=1)
            if finger - before < 0.005:
                break

    def _give_up_grab(self, lower=0.0):
        if lower > 0:
            self.move('joint_lift', self.joints['joint_lift'] - lower, tries=1)
            self._open_slowly()
        else:
            self.release()
        self.move('wrist_extension', 0.0)
        self.move('joint_wrist_yaw', 0.0, tolerance=0.02)
        return False

    def shift_gripper_sideways(self, dx):
        t = self.tf.lookup_transform('base_link', 'link_wrist_yaw', Time()).transform
        r = quat_to_matrix(t.rotation.x, t.rotation.y, t.rotation.z, t.rotation.w)
        pivot = (t.translation.x, t.translation.y, t.translation.z)
        axis = r @ WRIST_YAW_AXIS
        g0 = self.gripper_position()
        angle = wrist_yaw_for_shift(g0, pivot, axis, dx, limit=MAX_WRIST_YAW)
        if angle is None:
            self.log.warning(f'shift_gripper_sideways: {dx:.3f} m beyond wrist limit')
            plus = rotate_about(g0, pivot, axis, MAX_WRIST_YAW)[0] - g0[0]
            angle = MAX_WRIST_YAW if plus * dx > 0 else -MAX_WRIST_YAW
        self.move('joint_wrist_yaw', self.joints['joint_wrist_yaw'] + angle, tolerance=0.01)
        g1 = self.gripper_position()
        self.log.info(f'shift_gripper_sideways: asked={dx:.3f} moved={g1[0] - g0[0]:.3f} (yaw {math.degrees(angle):+.1f} deg)')
        return g1[0] - g0[0]

    def put(self, place_xyz, surface_top, item_height=0.10, see_close=None, rim=None, front=None, turn=False):
        rim = surface_top if rim is None else rim
        grip = self.held_above_bottom if self.held_above_bottom is not None else item_height / 2
        carry_z = rim + grip + LIFT_CLEARANCE
        release_z = surface_top + grip
        pitch = self.held_pitch
        past = self.held_past_center
        on_surface = rim <= surface_top + 0.01
        if not on_surface:
            f = front or (-0.05, math.inf)
            release_z, drop = release_grasp_z(-pitch, surface_top, grip, (f[0] + past, f[1] + past), rim, gap=0.0)
            self.log.info(f'put: container release_z={release_z:.3f} drop={drop:.3f} m')
        self.log.info(f"put: holding={self.holding()} finger={self.joints['joint_gripper_finger_left']:.3f}")
        if turn:
            self.raise_gripper_to(carry_z)
            self.aim_at(place_xyz)
        else:
            self.align_with(self.in_base(place_xyz))
        tb = self.in_base(place_xyz)
        self.raise_gripper_to(carry_z)
        self._extend_to(tb[1] - past)
        above = release_z + RELEASE_GAP
        self._lift_to(above)
        g = self.gripper_position()
        if g[2] > above + 0.004:
            # Lift was blocked on the way down; back off slightly before opening.
            self.log.warning(f'put: blocked {g[2] - above:.3f} m above release height; easing off')
            self.move('joint_lift', self.joints['joint_lift'] + 0.005)
            g = self.gripper_position()
        self.log.info(f'put: target=({tb[0]:.2f} {tb[1]:.2f} {tb[2]:.2f}) '
                      f'gripper=({g[0]:.2f} {g[1]:.2f} {g[2]:.2f}) release={above:.3f}')
        self._open_slowly()

        seen = None
        if pitch != 0.0:
            self._lift_grasp_to(release_z + LIFT_CLEARANCE + 0.02 if on_surface else carry_z)
            self.move('joint_wrist_pitch', 0.0, tolerance=0.02)
            if on_surface:
                self._extend_to(tb[1] + APPROACH_GAP + 0.03)
                self._lift_grasp_to(release_z)
        elif on_surface:
            self._extend_to(tb[1] + APPROACH_GAP + 0.03)
        else:
            self._lift_to(carry_z)
        if see_close is not None and on_surface:
            det = see_close()
            seen = None if det is None else det.position
            self.log.info('put: gripper camera saw %s' % (None if seen is None else f'({seen[0]:.3f} {seen[1]:.3f} {seen[2]:.3f})'))
        if on_surface:
            self._lift_to(carry_z)
        self.stow_arm()
        return seen

    def clear_view(self):
        self.stow_arm()
        self.move('joint_lift', CLEAR_VIEW_LIFT)
        self.move('joint_wrist_yaw', math.pi, tolerance=0.05)
        self.move('joint_lift', CLEAR_VIEW_LOW)

    def see_handle(self, handle, camera):
        if camera is None:
            return None
        from .perception import depth_points
        try:
            found, after = [], time.time()
            for _ in range(HANDLE_FRAMES):
                points, header = depth_points(camera, after)
                if points is None:
                    self.log.warning('open_drawer: no depth image; using stored handle')
                    return None
                after = Time.from_msg(header.stamp).nanoseconds * 1e-9
                points = self.points_in_base(points, frame=header.frame_id, stamp=Time.from_msg(header.stamp))
                expected = self.in_base(handle)
                seen, why = fit_handle(points, expected)
                if seen is None:
                    self.log.warning(f'open_drawer: handle not measured ({why}); using stored handle')
                    return None
                found.append(seen)
            if np.ptp(found, axis=0).max() > HANDLE_AGREE:
                self.log.warning('open_drawer: depth frames disagree on handle; using stored handle')
                return None
            seen = np.median(found, axis=0)
            corr = seen - np.asarray(expected)
            self.log.info(f'open_drawer: handle correction ({corr[0]:.3f}, {corr[1]:.3f}, {corr[2]:.3f}) m')
            return tuple(float(v) for v in seen)
        except Exception as e:
            self.log.warning(f'open_drawer: handle check failed ({e}); using stored handle')
            return None

    def _close_on_handle(self):
        self.send({'joint_gripper_finger_left': GRIPPER_CLOSED}, duration=1.5)
        self.wait_until_still('joint_gripper_finger_left')
        return self.joints['joint_gripper_finger_left']

    def open_drawer(self, handle, distance, camera=None):
        self.stow_arm()
        self.align_with(self.in_base(handle))
        hb = self.in_base(handle)
        need = self.joints['wrist_extension'] + self.gripper_position()[1] - hb[1] + HANDLE_SEAT
        if need > ARM_MAX:
            self.log.error(f'open_drawer: handle needs extension {need:.3f} > {ARM_MAX:.2f}')
            return None
        self._lift_to(hb[2])
        self.move('joint_wrist_roll', math.pi / 2, tolerance=0.05)
        self.move('joint_gripper_finger_left', HANDLE_OPEN, tolerance=0.05)
        self._extend_to(hb[1] + 0.08)
        self._lift_to(hb[2])
        seen = self.see_handle(handle, camera)
        aim, frame = handle, 'map'
        if seen is not None:
            aim, frame = self.in_frame(seen, 'odom'), 'odom'
        # Only save the first closed-drawer handle measurement for closing later.
        self.handle_fix.setdefault(tuple(handle), None if seen is None else self.in_frame(seen, 'map'))
        self.align_with(self.in_base(aim, frame))
        hb = self.in_base(aim, frame)
        if seen is not None:
            self._lift_to(hb[2])
        self._extend_to(hb[1] - HANDLE_PUSH_PAST, tries=1, max_ext=ARM_MAX)
        finger = self._close_on_handle()
        if finger < HANDLE_FIRM:
            self.log.info(f'open_drawer: shallow grip ({finger:.3f}); regripping {HANDLE_REGRIP_PUSH:.2f} m further in')
            self.move('joint_gripper_finger_left', HANDLE_OPEN, tolerance=0.05)
            self.move('wrist_extension', min(ARM_MAX, self.joints['wrist_extension'] + HANDLE_REGRIP_PUSH), tries=1)
            self._close_on_handle()
        on_handle = self.joints['joint_gripper_finger_left'] > HANDLE_HELD
        self.log.info(f"open_drawer: finger={self.joints['joint_gripper_finger_left']:.3f} on_handle={on_handle}")
        pulled = None
        if on_handle:
            start = self.joints['wrist_extension']
            if start - distance < 0.02:
                self.log.warning(f'open_drawer: extension {start:.3f} allows only {start - 0.02:.3f} of {distance:.3f} m pull')
            self.move('wrist_extension', max(0.02, start - distance), tries=1)
            on_handle = self.joints['joint_gripper_finger_left'] > HANDLE_HELD
            travel = start - self.joints['wrist_extension']
            self.log.info(f"open_drawer: pulled {travel:.3f} m, finger={self.joints['joint_gripper_finger_left']:.3f}, "
                          f'on_handle={on_handle}')
            if on_handle:
                pulled = max(0.0, travel - HANDLE_RELEASE_PUSH)
            else:
                self.log.warning(f'open_drawer: lost handle during pull (< {travel:.3f} m)')
        self.move('joint_gripper_finger_left', HANDLE_RELEASE, tolerance=0.03)
        self.move('wrist_extension', max(0.0, self.joints['wrist_extension'] - 0.06))
        self.move('joint_wrist_roll', 0.0, tolerance=0.05)
        self.stow_arm()
        return pulled

    def close_drawer(self, handle):
        key = tuple(handle)
        seen = self.handle_fix.get(key)
        if seen is not None:
            handle = seen
        hb = self.in_base(handle)
        self.stow_arm()
        self.move('joint_gripper_finger_left', GRIPPER_CLOSED, tolerance=0.05)
        self.align_with((hb[0] + PUSH_SIDE, hb[1], hb[2]))
        hb = self.in_base(handle)
        self._lift_to(hb[2] - 0.04)
        self._extend_to(hb[1] - PUSH_PAST, tries=1)
        pushed_to = self.gripper_position()[1]
        self.log.info(f'close_drawer: gripper_y={pushed_to:.3f} closed_handle_y={hb[1]:.3f}')
        self.move('wrist_extension', max(0.0, self.joints['wrist_extension'] - 0.10))
        self.stow_arm()
        closed = pushed_to <= hb[1] + 0.01
        if closed:
            self.handle_fix.pop(key, None)
        return closed

    def release(self):
        self.forget_grip()
        self.move('joint_gripper_finger_left', GRIPPER_OPEN, tolerance=0.05)
