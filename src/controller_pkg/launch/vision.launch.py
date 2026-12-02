from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    team_id_arg = DeclareLaunchArgument("team_id", default_value="FizzBot")
    password_arg = DeclareLaunchArgument("password", default_value="pw123")
    max_sim_sec_arg = DeclareLaunchArgument("max_sim_sec", default_value="236.0")

    vision_node = Node(
        package="controller_pkg",
        executable="signboard_vision_node",
        name="signboard_vision_node",
        output="screen",
        parameters=[
            {
                "team_id": LaunchConfiguration("team_id"),
                "password": LaunchConfiguration("password"),
                "max_sim_sec": LaunchConfiguration("max_sim_sec"),
            }
        ],
    )

    return LaunchDescription([
        team_id_arg,
        password_arg,
        max_sim_sec_arg,
        vision_node,
    ])
