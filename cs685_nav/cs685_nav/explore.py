import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import FollowWaypoints
from std_srvs.srv import Trigger

# hard-coded places to drive to, in the map frame (the robot starts at 0, 0)
# room 1 is x = -2..2, the hallway is x = 2..4, room 2 is x = 4..8
WAYPOINTS = [
    (-1.0, 1.0),
    (-1.0, -1.0),
    (3.0, 0.0),
    (6.0, 1.2),
    (6.0, -1.2),
    (3.0, 0.0),
    (0.0, 0.0),
]


class Explore(Node):

    def __init__(self):
        super().__init__('explore')
        self.client = ActionClient(self, FollowWaypoints, 'follow_waypoints')
        self.create_service(Trigger, 'trigger_explore', self.explore)

    def explore(self, request, response):
        if not self.client.wait_for_server(timeout_sec=5.0):
            response.success = False
            response.message = 'nav2 is not running yet'
            return response

        goal = FollowWaypoints.Goal()
        for x, y in WAYPOINTS:
            pose = PoseStamped()
            pose.header.frame_id = 'map'
            pose.pose.position.x = x
            pose.pose.position.y = y
            pose.pose.orientation.w = 1.0
            goal.poses.append(pose)

        # don't wait here, the service has to answer right away
        future = self.client.send_goal_async(goal)
        future.add_done_callback(self.goal_sent)

        response.success = True
        response.message = 'exploring'
        return response

    def goal_sent(self, future):
        handle = future.result()
        if not handle.accepted:
            self.get_logger().info('nav2 rejected the waypoints')
            return
        self.get_logger().info('exploring...')
        handle.get_result_async().add_done_callback(self.done)

    def done(self, future):
        self.get_logger().info('done exploring, the map can be saved now')


def main():
    rclpy.init()
    rclpy.spin(Explore())
    rclpy.shutdown()


if __name__ == '__main__':
    main()
