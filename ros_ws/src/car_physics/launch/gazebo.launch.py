"""
gazebo.launch.py — Полный запуск: Gazebo + physics_node + RViz2.

Запускает:
  1. Gazebo Classic (gzserver + gzclient) с car_world.world
  2. xacro → robot_description
  3. robot_state_publisher
  4. spawn_entity  — появление модели в Gazebo
  5. physics_node  — публикует /joint_states /odom /tf
  6. rviz2         — опциональный

Использование:
  ros2 launch car_physics gazebo.launch.py
  ros2 launch car_physics gazebo.launch.py gui:=false   # без окна Gazebo
  ros2 launch car_physics gazebo.launch.py speed:=2.0   # 2x быстрее
"""

import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument, IncludeLaunchDescription,
    ExecuteProcess, TimerAction
)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, Command, FindExecutable
from launch.conditions import IfCondition
from launch_ros.actions import Node


def generate_launch_description():
    pkg_share    = get_package_share_directory('car_physics')
    gazebo_ros   = get_package_share_directory('gazebo_ros')

    world_file = os.path.join(pkg_share, 'worlds', 'car_world.world')
    urdf_path  = os.path.join(pkg_share, 'urdf', 'car.urdf.xacro')
    rviz_cfg   = os.path.join(pkg_share, 'rviz', 'car.rviz')

    # ── Аргументы ──────────────────────────────────────────────────────────────
    args = [
        DeclareLaunchArgument('gui',      default_value='true',
                              description='Launch Gazebo GUI (gzclient)'),
        DeclareLaunchArgument('rviz',     default_value='true',
                              description='Launch RViz2'),
        DeclareLaunchArgument('npz_path', default_value='',
                              description='Path to sim_result.npz'),
        DeclareLaunchArgument('loop',     default_value='true',
                              description='Loop simulation'),
        DeclareLaunchArgument('speed',    default_value='1.0',
                              description='Playback speed multiplier'),
    ]

    # ── URDF ───────────────────────────────────────────────────────────────────
    robot_description = Command(['xacro ', urdf_path])

    # ── Gazebo (gzserver всегда, gzclient по флагу) ────────────────────────────
    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(gazebo_ros, 'launch', 'gazebo.launch.py')
        ),
        launch_arguments={
            'world':  world_file,
            'gui':    LaunchConfiguration('gui'),
            'pause':  'false',
            'verbose':'false',
        }.items()
    )

    # ── robot_state_publisher ─────────────────────────────────────────────────
    rsp = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        output='screen',
        parameters=[{
            'robot_description': robot_description,
            'use_sim_time': False,
        }]
    )

    # ── Появление модели в Gazebo (через spawn_entity.py) ─────────────────────
    # Ждём 3 с, чтобы gzserver успел запуститься
    spawn = TimerAction(
        period=3.0,
        actions=[
            Node(
                package='gazebo_ros',
                executable='spawn_entity.py',
                name='spawn_car',
                output='screen',
                arguments=[
                    '-entity', 'car',
                    '-topic',  '/robot_description',
                    '-x', '0', '-y', '0', '-z', '0.55',  # z = h_cg
                    '-Y', '0',  # yaw=0
                ]
            )
        ]
    )

    # ── physics_node ──────────────────────────────────────────────────────────
    physics = Node(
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

    # ── RViz2 (опционально) ───────────────────────────────────────────────────
    rviz = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        output='screen',
        arguments=['-d', rviz_cfg],
        condition=IfCondition(LaunchConfiguration('rviz'))
    )

    return LaunchDescription(args + [gazebo, rsp, spawn, physics, rviz])
