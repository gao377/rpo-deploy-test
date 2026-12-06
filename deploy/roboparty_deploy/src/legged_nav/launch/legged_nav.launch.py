"""Launch legged odometry EKF node and SE(2) local planner node."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    pkg_share = get_package_share_directory("roboparty_legged_nav")
    default_params = os.path.join(pkg_share, "config", "legged_nav.yaml")

    params_file = LaunchConfiguration("params_file")
    use_sim_time = LaunchConfiguration("use_sim_time")

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "params_file",
                default_value=default_params,
                description="Path to ROS 2 parameter YAML for legged_nav.",
            ),
            DeclareLaunchArgument(
                "use_sim_time",
                default_value="false",
                description="Use simulation clock if true.",
            ),
            Node(
                package="roboparty_legged_nav",
                executable="legged_odom_node",
                name="legged_odom_node",
                parameters=[params_file, {"use_sim_time": use_sim_time}],
                output="screen",
            ),
            Node(
                package="roboparty_legged_nav",
                executable="se2_planner_node",
                name="se2_planner_node",
                parameters=[params_file, {"use_sim_time": use_sim_time}],
                output="screen",
            ),
        ]
    )
