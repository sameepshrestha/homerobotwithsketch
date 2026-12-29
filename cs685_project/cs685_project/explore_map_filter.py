import numpy as np
import rclpy
from nav_msgs.msg import OccupancyGrid
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from tf2_ros import Buffer, TransformListener


class ExploreMapFilter(Node):

    def __init__(self):
        super().__init__('explore_map_filter')
        self.declare_parameter('radius', 0.5)
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pub = self.create_publisher(OccupancyGrid, '/map_explore', qos)
        self.create_subscription(OccupancyGrid, '/map', self.got_map, qos)
        self.tf = Buffer()
        TransformListener(self.tf, self)

    def got_map(self, msg):
        try:
            t = self.tf.lookup_transform(msg.header.frame_id, 'base_link', Time()).transform.translation
        except Exception:
            self.pub.publish(msg)
            return
        info = msg.info
        grid = np.array(msg.data, dtype=np.int8).reshape(info.height, info.width)
        col = (t.x - info.origin.position.x) / info.resolution
        row = (t.y - info.origin.position.y) / info.resolution
        r = float(self.get_parameter('radius').value) / info.resolution
        rows, cols = np.ogrid[:info.height, :info.width]
        ring = ((rows - row) ** 2 + (cols - col) ** 2 <= r * r) & (grid == -1)
        grid[ring] = 0
        out = OccupancyGrid()
        out.header = msg.header
        out.info = info
        out.data = grid.flatten().tolist()
        self.pub.publish(out)


def main():
    rclpy.init()
    rclpy.spin(ExploreMapFilter())
    rclpy.shutdown()
