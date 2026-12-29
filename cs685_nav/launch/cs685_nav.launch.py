import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

# note: use_sim_time stays false everywhere, the simulator stamps scans and tf with the wall clock


def slam_or_map(context):
    cs685_nav = get_package_share_directory('cs685_nav')
    stretch_nav2 = get_package_share_directory('stretch_nav2')
    nav2_bringup = get_package_share_directory('nav2_bringup')

    # copies of the stretch_nav2 configs, the lines marked "changed" are tuned for the simulator
    nav2_params = os.path.join(cs685_nav, 'config', 'nav2_params.yaml')
    slam_params = os.path.join(cs685_nav, 'config', 'mapper_params_online_async.yaml')

    map_file = os.path.expanduser(LaunchConfiguration('map').perform(context))

    if os.path.isfile(map_file):
        # use the saved map: localize on it, no SLAM
        return [
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    os.path.join(nav2_bringup, 'launch', 'localization_launch.py')),
                launch_arguments={
                    'map': map_file,
                    'params_file': nav2_params,
                    'use_composition': 'False',
                }.items(),
            ),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    os.path.join(stretch_nav2, 'launch', 'navigation_launch.py')),
                launch_arguments={'map': map_file, 'params_file': nav2_params}.items(),
            ),
        ]

    # no map given (or the file doesn't exist), so build one with SLAM
    return [
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(stretch_nav2, 'launch', 'online_async_launch.py')),
            launch_arguments={'slam_params_file': slam_params}.items(),
        ),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(stretch_nav2, 'launch', 'navigation_launch.py')),
            launch_arguments={'params_file': nav2_params}.items(),
        ),
        Node(package='cs685_nav', executable='explore', output='screen'),
    ]


def generate_launch_description():
    materials = get_package_share_directory('cs685_fall26_materials')
    nav2_bringup = get_package_share_directory('nav2_bringup')

    return LaunchDescription([
        DeclareLaunchArgument('map', default_value='', description='path to a saved map yaml'),

        # stretch in mujoco, in navigation mode so it drives with cmd_vel.
        # its odom tf is off because it comes with a fixed map -> odom (see odom_tf.py)
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(materials, 'launch', 'two_rooms.launch.py')),
            launch_arguments={'mode': 'navigation', 'broadcast_odom_tf': 'False'}.items(),
        ),
        Node(package='cs685_nav', executable='odom_tf', output='screen'),
        Node(
            package='tf2_ros',
            executable='static_transform_publisher',
            arguments=['--frame-id', 'base_link', '--child-frame-id', 'base_footprint'],
        ),

        OpaqueFunction(function=slam_or_map),

        # rviz with the nav2 panel so we can drop Nav2 goals
        Node(
            package='rviz2',
            executable='rviz2',
            arguments=['-d', os.path.join(nav2_bringup, 'rviz', 'nav2_default_view.rviz')],
            output='screen',
        ),
    ])
