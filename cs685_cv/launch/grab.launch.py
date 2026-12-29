from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, SetEnvironmentVariable, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    materials = FindPackageShare("cs685_fall26_materials")

    milestone_v = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution([materials, "launch", "milestoneV.launch.py"])),
        launch_arguments={"use_cameras": "true"}.items(),
    )

    aruco_detector = Node(
        package="cs685_fall26_materials",
        executable="detect_aruco_sim.py",
        parameters=[
            PathJoinSubstitution([FindPackageShare("stretch_core"), "config", "stretch_marker_dict.yaml"]),
            PathJoinSubstitution([materials, "config", "jam_jar_marker.yaml"]),
        ],
        remappings=[("/camera/aligned_depth_to_color/image_raw", "/camera/depth/image_rect_raw")],
    )

    grab_jar = Node(package="cs685_cv", executable="grab_jar", output="screen")

    return LaunchDescription([
        SetEnvironmentVariable("RMW_IMPLEMENTATION", "rmw_cyclonedds_cpp"),
        milestone_v,
        aruco_detector,
        TimerAction(period=10.0, actions=[grab_jar]),
    ])
