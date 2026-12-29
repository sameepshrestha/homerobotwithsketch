import rclpy
from rclpy.node import Node
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from tf2_ros import TransformBroadcaster

# the simulator can publish odom -> base_link itself, but then it also puts a fixed
# map -> odom on /tf_static, which fights with the map -> odom from SLAM / AMCL.
# so the simulator's tf is turned off in the launch file and this node publishes
# odom -> base_link from the /odom topic instead


class OdomTf(Node):

    def __init__(self):
        super().__init__('odom_tf')
        self.broadcaster = TransformBroadcaster(self)
        self.create_subscription(Odometry, 'odom', self.got_odom, 10)

    def got_odom(self, msg):
        t = TransformStamped()
        t.header = msg.header
        t.child_frame_id = msg.child_frame_id
        t.transform.translation.x = msg.pose.pose.position.x
        t.transform.translation.y = msg.pose.pose.position.y
        t.transform.rotation = msg.pose.pose.orientation
        self.broadcaster.sendTransform(t)


def main():
    rclpy.init()
    rclpy.spin(OdomTf())
    rclpy.shutdown()


if __name__ == '__main__':
    main()
