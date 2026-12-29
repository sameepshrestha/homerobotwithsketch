import math
import os
import subprocess
import time

import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from rclpy.time import Time
from std_msgs.msg import String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformListener


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


class MapHouse(Node):

    def __init__(self):
        super().__init__('map_house')
        self.declare_parameter('map_path', os.path.expanduser('~/ament_ws/src/cs685_project/maps/house'))
        self.declare_parameter('spin_speed', 0.6)
        self.declare_parameter('timeout_min', 90.0)
        self.tf = Buffer()
        TransformListener(self.tf, self)
        self.cmd = self.create_publisher(Twist, '/stretch/cmd_vel', 10)
        self.status = ''
        self.create_subscription(String, '/exploration/status_text', self.got_status, 10)
        self.start = self.create_client(Trigger, '/exploration/start')

    def got_status(self, msg):
        self.status = msg.data

    def wait(self, seconds):
        end = time.time() + seconds
        while time.time() < end:
            rclpy.spin_once(self, timeout_sec=0.05)

    def robot_yaw(self):
        t = self.tf.lookup_transform('odom', 'base_link', Time())
        return yaw_of(t.transform.rotation)

    def spin_once_around(self):
        while True:
            try:
                last = self.robot_yaw()
                break
            except Exception:
                self.wait(0.5)
        turned = 0.0
        twist = Twist()
        twist.angular.z = float(self.get_parameter('spin_speed').value)
        self.get_logger().info('spinning once to seed the map')
        give_up = time.time() + 300
        while turned < 2 * math.pi + 0.3 and time.time() < give_up:
            self.cmd.publish(twist)
            self.wait(0.1)
            yaw = self.robot_yaw()
            turned += abs(math.atan2(math.sin(yaw - last), math.cos(yaw - last)))
            last = yaw
        self.cmd.publish(Twist())
        self.get_logger().info('spun %.0f degrees' % math.degrees(turned))

    def shuffle(self, distance=0.3):
        for sign in (1.0, -1.0):
            start = self.tf.lookup_transform('odom', 'base_link', Time()).transform.translation
            twist = Twist()
            twist.linear.x = 0.2 * sign
            give_up = time.time() + 60
            while time.time() < give_up:
                self.cmd.publish(twist)
                self.wait(0.1)
                now = self.tf.lookup_transform('odom', 'base_link', Time()).transform.translation
                if math.hypot(now.x - start.x, now.y - start.y) >= distance:
                    break
            self.cmd.publish(Twist())
            self.wait(1.0)
        self.get_logger().info('shuffled forward and back to seed the map')

    def explore(self):
        self.start.wait_for_service()
        while True:
            future = self.start.call_async(Trigger.Request())
            rclpy.spin_until_future_complete(self, future)
            r = future.result()
            if r.success:
                break
            self.get_logger().info('explorer not ready yet: %s' % r.message)
            self.wait(3.0)
        self.get_logger().info('exploring')
        deadline = time.time() + 60 * float(self.get_parameter('timeout_min').value)
        last_report = 0
        while time.time() < deadline:
            self.wait(2.0)
            if 'state=complete' in self.status:
                self.get_logger().info('explorer finished: %s' % self.status)
                return True
            if time.time() - last_report > 60:
                self.get_logger().info(self.status[:160])
                last_report = time.time()
        self.get_logger().warning('exploration timed out, saving what we have')
        return False

    def save(self):
        path = os.path.expanduser(str(self.get_parameter('map_path').value))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        subprocess.run(['ros2', 'run', 'nav2_map_server', 'map_saver_cli', '-f', path,
                        '--ros-args', '-p', 'save_map_timeout:=10.0'], check=False)
        self.get_logger().info('map saved to %s.yaml' % path)


def main():
    rclpy.init()
    node = MapHouse()
    node.spin_once_around()
    node.shuffle()
    node.explore()
    node.save()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
