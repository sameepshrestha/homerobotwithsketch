import math
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription, OpaqueFunction, TimerAction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from nav2_common.launch import RewrittenYaml


def simulator(context, own_odom_tf):
    project = get_package_share_directory('cs685_project')
    actions = [
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(project, 'launch', 'large_house_lowmem.launch.py')),
            launch_arguments={
                'start_x': LaunchConfiguration('start_x'),
                'start_y': LaunchConfiguration('start_y'),
                'start_yaw': LaunchConfiguration('start_yaw'),
                'mode': 'navigation',
                'use_cameras': 'true',
                'broadcast_odom_tf': 'True' if own_odom_tf else 'False',
                'use_mujoco_viewer': LaunchConfiguration('use_mujoco_viewer'),
            }.items(),
        ),
        Node(package='tf2_ros', executable='static_transform_publisher',
             arguments=['--frame-id', 'base_link', '--child-frame-id', 'base_footprint']),
    ]
    if not own_odom_tf:
        actions.append(Node(package='cs685_nav', executable='odom_tf', output='screen'))
    return actions


def navigation(context):
    cs685_nav = get_package_share_directory('cs685_nav')
    stretch_nav2 = get_package_share_directory('stretch_nav2')
    nav2_bringup = get_package_share_directory('nav2_bringup')
    project = get_package_share_directory('cs685_project')

    # Increase progress_checker timeout since the sim base turns slowly
    nav2_params = RewrittenYaml(
        source_file=os.path.join(project, 'config', 'nav2_params_rpp.yaml'), root_key='', convert_types=True,
        param_rewrites={'controller_server.ros__parameters.progress_checker.movement_time_allowance': '180.0'},
    ).perform(context)
    slam_params = os.path.join(project, 'config', 'mapper_params_large_house.yaml')
    map_file = os.path.expanduser(LaunchConfiguration('map').perform(context))
    localization = LaunchConfiguration('localization').perform(context)

    nav2 = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(stretch_nav2, 'launch', 'navigation_launch.py')),
        launch_arguments={'params_file': nav2_params, 'use_sim_time': 'false'}.items(),
    )

    if map_file and localization == 'sim':
        if not os.path.isfile(map_file):
            raise RuntimeError('map file not found: %s' % map_file)
        return simulator(context, own_odom_tf=True) + [
            Node(package='nav2_map_server', executable='map_server', name='map_server', output='screen',
                 parameters=[{'yaml_filename': map_file, 'use_sim_time': False}]),
            Node(package='nav2_lifecycle_manager', executable='lifecycle_manager', name='lifecycle_manager_map',
                 output='screen',
                 parameters=[{'autostart': True, 'node_names': ['map_server'], 'bond_timeout': 0.0,
                              'use_sim_time': False}]),
            # Retry activating map_server in case lifecycle_manager misses it under load
            TimerAction(period=25.0, actions=[ExecuteProcess(
                cmd=['ros2', 'lifecycle', 'set', '/map_server', 'activate'], output='screen')]),
            nav2,
        ]

    if map_file:
        if not os.path.isfile(map_file):
            raise RuntimeError('map file not found: %s' % map_file)
        # AMCL starts at the launch pose
        yaw = LaunchConfiguration('start_yaw').perform(context)
        yaw = math.pi / 2 if yaw == 'model' else float(yaw)
        amcl_params = RewrittenYaml(
            source_file=nav2_params, root_key='', convert_types=True,
            param_rewrites={
                'amcl.ros__parameters.initial_pose.x': LaunchConfiguration('start_x').perform(context),
                'amcl.ros__parameters.initial_pose.y': LaunchConfiguration('start_y').perform(context),
                'amcl.ros__parameters.initial_pose.yaw': str(yaw),
            },
        )
        return simulator(context, own_odom_tf=False) + [
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(os.path.join(nav2_bringup, 'launch', 'localization_launch.py')),
                launch_arguments={'map': map_file, 'params_file': amcl_params,
                                  'use_sim_time': 'false', 'use_composition': 'False'}.items(),
            ),
            nav2,
        ]

    return simulator(context, own_odom_tf=False) + [
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(stretch_nav2, 'launch', 'online_async_launch.py')),
            launch_arguments={'slam_params_file': slam_params, 'use_sim_time': 'false'}.items(),
        ),
        nav2,
        # Fill the robot's blind ring in a copy of /map so the explorer doesn't chase it
        Node(package='cs685_project', executable='explore_map_filter', output='screen'),
        Node(
            package='cs685_fall26_materials',
            executable='autonomous_explorer.py',
            output='screen',
            parameters=[os.path.join(project, 'config', 'explorer_large_house.yaml'),
                        {'use_sim_time': False}],
        ),
    ]


def generate_launch_description():
    materials = get_package_share_directory('cs685_fall26_materials')
    nav2_bringup = get_package_share_directory('nav2_bringup')

    return LaunchDescription([
        DeclareLaunchArgument('map', default_value='', description='Path to saved map yaml (leave empty to run SLAM)'),
        DeclareLaunchArgument('localization', default_value='sim', choices=['sim', 'amcl']),
        DeclareLaunchArgument('start_x', default_value='3.04'),
        DeclareLaunchArgument('start_y', default_value='-3.0'),
        DeclareLaunchArgument('start_yaw', default_value='model'),
        DeclareLaunchArgument('use_mujoco_viewer', default_value='false'),
        DeclareLaunchArgument('rviz', default_value='false'),

        OpaqueFunction(function=navigation),

        # ArUco detector for the jam jar marker (sim uses raw depth instead of aligned depth)
        Node(
            package='cs685_fall26_materials',
            executable='detect_aruco_sim.py',
            parameters=[
                os.path.join(get_package_share_directory('stretch_core'), 'config', 'stretch_marker_dict.yaml'),
                os.path.join(materials, 'config', 'jam_jar_marker.yaml'),
            ],
            remappings=[('/camera/aligned_depth_to_color/image_raw', '/camera/depth/image_rect_raw')],
        ),

        Node(
            package='rviz2', executable='rviz2',
            arguments=['-d', os.path.join(nav2_bringup, 'rviz', 'nav2_default_view.rviz')],
            condition=IfCondition(LaunchConfiguration('rviz')),
        ),
    ])
