from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, Shutdown
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    team_id_arg = DeclareLaunchArgument("team_id", default_value="Team6ix")
    password_arg = DeclareLaunchArgument("password", default_value="multi21")
    fixed_steps_arg = DeclareLaunchArgument("fixed_steps", default_value="false")
    mountain_only_arg = DeclareLaunchArgument("mountain_only", default_value="false")
    bridge_vision_arg = DeclareLaunchArgument("bridge_vision", default_value="true")
    stop_at_tunnel_arg = DeclareLaunchArgument("stop_at_tunnel", default_value="false")

    replay_bridge = Node(
        condition=IfCondition(LaunchConfiguration("fixed_steps")),
        package="ros_gz_bridge",
        executable="parameter_bridge",
        name="course_replay_bridge",
        output="screen",
        arguments=[
            "/world/fast_world/control@ros_gz_interfaces/srv/ControlWorld",
            "/world/fast_world/stats@ros_gz_interfaces/msg/WorldStatistics[gz.msgs.WorldStatistics",
            "/model/my_robot/cmd_vel@geometry_msgs/msg/Twist[gz.msgs.Twist",
        ],
    )

    vision_node = Node(
        package="controller_pkg",
        executable="signboard_vision_node",
        name="signboard_vision_node",
        output="screen",
        emulate_tty=True,
        parameters=[
            {
                "team_id": LaunchConfiguration("team_id"),
                "password": LaunchConfiguration("password"),
                "manage_timer": False,
            }
        ],
    )

    driver_node = Node(
        package="controller_pkg",
        executable="controller",
        name="driver_node",
        output="screen",
        emulate_tty=True,
        on_exit=Shutdown(),
        parameters=[
            {
                "team_name": LaunchConfiguration("team_id"),
                "team_password": LaunchConfiguration("password"),
                "fixed_steps": LaunchConfiguration("fixed_steps"),
                "mountain_only": LaunchConfiguration("mountain_only"),
                "bridge_vision": LaunchConfiguration("bridge_vision"),
                "stop_at_tunnel": LaunchConfiguration("stop_at_tunnel"),
            }
        ],
    )

    return LaunchDescription([
        team_id_arg,
        password_arg,
        fixed_steps_arg,
        mountain_only_arg,
        bridge_vision_arg,
        stop_at_tunnel_arg,
        replay_bridge,
        vision_node,
        driver_node,
    ])
