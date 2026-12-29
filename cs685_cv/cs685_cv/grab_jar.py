#!/usr/bin/env python3
import threading
import time

import numpy as np
import rclpy
from control_msgs.action import FollowJointTrajectory
from geometry_msgs.msg import Twist
from rclpy.action import ActionClient
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import JointState
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformListener
from trajectory_msgs.msg import JointTrajectoryPoint

GRIPPER_OPEN = 0.5
GRIPPER_CLOSED = -0.15


class GrabJar(Node):
    def __init__(self):
        super().__init__("grab_jar")
        self.tf_buffer = Buffer()
        TransformListener(self.tf_buffer, self)
        self.joints = {}
        self.create_subscription(JointState, "/stretch/joint_states",lambda msg: self.joints.update(zip(msg.name, msg.position)), 10)
        self.cmd_vel = self.create_publisher(Twist, "/stretch/cmd_vel", 10)
        self.arm = ActionClient(self, FollowJointTrajectory, "/stretch_controller/follow_joint_trajectory")
        self.nav_mode = self.create_client(Trigger, "/switch_to_navigation_mode")

    def position(self, frame):
        tf = self.tf_buffer.lookup_transform("odom", frame, Time())
        t = tf.transform.translation
        return np.array([t.x, t.y, t.z]), Time.from_msg(tf.header.stamp)

    def detect_jar(self):
        start = self.get_clock().now()
        for _ in range(300):
            try:
                jar, stamp = self.position("jam_jar")
                if stamp > start:
                    self.get_logger().info(f"Jam jar detected at {np.round(jar, 3)}")
                    return jar
            except Exception:
                pass
            time.sleep(0.1)
        raise RuntimeError("Jam jar marker not seen")

    def gripper_to_jar(self,  jar):
        d = jar - self.position("link_grasp_center")[0]
        q = self.tf_buffer.lookup_transform("odom", "base_link", Time()).transform.rotation
        yaw = np.arctan2(2 * (q.w * q.z + q.x *  q.y), 1 - 2 * (q.y  ** 2 + q.z  ** 2))
        forward = d[0] * np.cos(yaw) + d[1] * np.sin(yaw)
        out = d[0] *  np.sin(yaw) - d[1]  *  np.cos(yaw)
        return forward, out, d[2]

    def move(self,  **targets):
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = list(targets)
        positions = []
        for value in targets.values():
            positions.append(float(value))
        goal.trajectory.points = [JointTrajectoryPoint(positions=positions)]
        for _ in range(3):
            handle = self.arm.send_goal_async(goal)
            while rclpy.ok() and not handle.done():
                time.sleep(0.05)
            result = handle.result().get_result_async()
            while rclpy.ok() and not result.done():
                time.sleep(0.05)
            self.wait_until_still()
            reached = True
            for name, target in targets.items():
                if name in self.joints and abs(self.joints[name] - target) > 0.02:
                    reached = False
            if reached:
                return

    def wait_until_still(self):
        time.sleep(0.5)
        previous = dict(self.joints)
        for _ in range(40):
            time.sleep(0.25)
            still = True
            for name, value in self.joints.items():
                if name in previous and abs(value - previous[name]) > 1e-3:
                    still = False
            if still:
                return
            previous = dict(self.joints)

    def align_base(self, jar):
        for _ in range(3):
            for _ in range(400):
                error = self.gripper_to_jar(jar)[0]
                if abs(error) < 0.01:
                    break
                twist = Twist()
                twist.linear.x = float(np.copysign(max(min(abs(error), 0.1), 0.04), error))
                self.cmd_vel.publish(twist)
                time.sleep(0.05)
            self.cmd_vel.publish(Twist())
            time.sleep(1.0)
            if abs(self.gripper_to_jar(jar)[0]) < 0.01:
                return

    def run(self):
        log = self.get_logger().info
        self.arm.wait_for_server()
        self.nav_mode.wait_for_service()
        while "joint_lift" not in self.joints or not self.tf_buffer.can_transform("odom", "link_grasp_center", Time()):
            time.sleep(0.1)
        self.nav_mode.call_async(Trigger.Request())
        jar = self.detect_jar()
        self.align_base(jar)
        jar = self.detect_jar()
        self.align_base(jar)
        up = self.gripper_to_jar(jar)[2]
        self.move(joint_lift=self.joints["joint_lift"] + up + 0.1)
        self.move(joint_wrist_yaw=0.0, joint_wrist_pitch=-0.2, joint_wrist_roll=0.0, gripper_aperture=GRIPPER_OPEN)
        up = self.gripper_to_jar(jar)[2]
        self.move(joint_lift=self.joints["joint_lift"] + up - 0.02)
        self.align_base(jar)
        out = self.gripper_to_jar(jar)[1]
        self.move(wrist_extension=min(self.joints["wrist_extension"] + out, 0.52))
        log("Closing gripper")
        self.move(gripper_aperture=GRIPPER_CLOSED)
        log("Lifting the jar")
        self.move(joint_lift=self.joints["joint_lift"] + 0.15)
        finger = self.joints["joint_gripper_finger_left"]
        if finger > GRIPPER_CLOSED + 0.1:
            log(f"Done: jam jar grabbed! (finger {finger:.3f})")
        else:
            self.get_logger().warn(f"Gripper closed on nothing (finger {finger:.3f})")


def main():
    rclpy.init()
    node = GrabJar()
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    spinner = threading.Thread(target=executor.spin, daemon=True)
    spinner.start()
    try:
        node.run()
    except Exception as error:
        node.get_logger().error(str(error))
    finally:
        executor.shutdown()
        spinner.join()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
