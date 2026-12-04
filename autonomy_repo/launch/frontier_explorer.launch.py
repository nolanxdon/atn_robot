#!/usr/bin/env python3

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare
from launch.actions import IncludeLaunchDescription
from launch.actions import TimerAction
from launch_ros.parameter_descriptions import ParameterValue
from launch.conditions import IfCondition


def generate_launch_description():

    use_sim_time = LaunchConfiguration("use_sim_time")
    clock = {"use_sim_time": use_sim_time}
    enable_recovery = LaunchConfiguration("enable_recovery")
    require_detector = LaunchConfiguration("require_detector")
    enable_detector = LaunchConfiguration("enable_detector")

    return LaunchDescription([

        DeclareLaunchArgument(
            "use_sim_time",
            default_value="true"
        ),

        DeclareLaunchArgument(
            "enable_recovery",
            default_value="false"
        ),

        DeclareLaunchArgument(
            "require_detector",
            default_value="false"
        ),

        DeclareLaunchArgument(
            "enable_detector",
            default_value="false"
        ),

        # Launch RViz
        IncludeLaunchDescription(
            PathJoinSubstitution([
                FindPackageShare("asl_tb3_sim"),
                "launch",
                "rviz.launch.py"
            ]),
            launch_arguments={
                "config": PathJoinSubstitution([
                    FindPackageShare("section5"),
                    "rviz",
                    "default.rviz"
                ]),
                "use_sim_time": use_sim_time,
            }.items(),
        ),

        # Publish robot state
        Node(
            package="asl_tb3_lib",
            executable="state_publisher.py",
            parameters=[clock],
        ),

        # Start navigator
        Node(
            package="section5",
            executable="navigator.py",
            parameters=[
                clock,
                {
                    "enable_recovery": ParameterValue(
                        enable_recovery,
                        value_type=bool
                    )
                }
            ],
            output="screen",
        ),

        # Start multiclass object detector
        Node(
            package="autonomy_repo",
            executable="multiclass_detector.py",
            condition=IfCondition(enable_detector),
            parameters=[
                clock,
                {"republish_img": False}
            ],
            output="screen",
        ),

        # Start frontier explorer
        TimerAction(
            period=5.0,
            actions=[
                Node(
                    package="autonomy_repo",
                    executable="frontier_explorer.py",
                    output="screen",
                    parameters=[
                        clock,
                        {
                            "require_detector": ParameterValue(
                                require_detector,
                                value_type=bool
                            )
                        }
                    ],
                ),
            ],
        ),
    ])

