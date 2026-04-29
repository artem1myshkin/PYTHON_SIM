"""
display.launch.py — Запуск только RViz2 (без Gazebo).

Запускает:
  1. xacro → robot_description
  2. robot_state_publisher  (публикует TF для звеньев URDF)
  3. physics_node           (читает sim_result.npz, публикует /joint_states /odom /tf)
  4. rviz2                  (предварительно настроенный конфиг)

Использование:
  ros2 launch car_physics display.launch.py
  ros2 launch car_physics display.launch.py npz_path:=/path/to/sim_result.npz
  ros2 launch car_physics display.launch.py loop:=false speed:=0.5
"""

import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, Command, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    pkg_share = get_package_share_directory('car_physics')

    # ── Аргументы ──────────────────────────────────────────────────────────────
    declare_npz = DeclareLaunchArgument(
        'npz_path', default_value='',
        description='Path to sim_result.npz (empty = auto-detect in PYTHON_SIM)'
    )
    declare_loop = DeclareLaunchArgument(
        'loop', default_value='true',
        description='Loop simulation playback'
    )
    declare_speed = DeclareLaunchArgument(
        'speed', default_value='1.0',
        description='Playback speed multiplier'
    )
    declare_rviz = DeclareLaunchArgument(
        'rviz_config',
        default_value=os.path.join(pkg_share, 'rviz', 'car.rviz'),
        description='Path to RViz2 config'
    )

    # ── URDF через xacro ───────────────────────────────────────────────────────
    urdf_path = os.path.join(pkg_share, 'urdf', 'car.urdf.xacro')
    robot_description = ParameterValue(Command(['xacro ', urdf_path]), value_type=str)

    # ── Узлы ───────────────────────────────────────────────────────────────────
    robot_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        name='robot_state_publisher',
        output='screen',
        parameters=[{
            'robot_description': robot_description,
            'use_sim_time': False,
        }]
    )

    physics_node = Node(
        package='car_physics',
        executable='physics_node',
        name='car_physics_node',
        output='screen',
        parameters=[{
            'npz_path': LaunchConfiguration('npz_path'),
            'loop':     LaunchConfiguration('loop'),
            'speed':    LaunchConfiguration('speed'),
        }]
    )

    rviz_node = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        output='screen',
        arguments=['-d', LaunchConfiguration('rviz_config')],
        parameters=[{'use_sim_time': False}]
    )

    return LaunchDescription([
        declare_npz,
        declare_loop,
        declare_speed,
        declare_rviz,
        robot_state_publisher,
        physics_node,
        rviz_node,
    ])
