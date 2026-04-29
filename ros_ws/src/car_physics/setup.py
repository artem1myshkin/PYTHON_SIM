from setuptools import setup, find_packages
import os
from glob import glob

package_name = 'car_physics'

setup(
    name=package_name,
    version='1.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        # Launch files
        (os.path.join('share', package_name, 'launch'),
            glob('launch/*.py')),
        # URDF / xacro
        (os.path.join('share', package_name, 'urdf'),
            glob('urdf/*')),
        # Gazebo worlds
        (os.path.join('share', package_name, 'worlds'),
            glob('worlds/*')),
        # RViz configs
        (os.path.join('share', package_name, 'rviz'),
            glob('rviz/*')),
        # Scripts (heightmap generator etc.)
        (os.path.join('share', package_name, 'scripts'),
            glob('scripts/*')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Artem',
    maintainer_email='user@example.com',
    description='Car DAE physics + ROS 2 / Gazebo visualization',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            # Main ROS node — reads NPZ and replays at real-time
            'physics_node = car_physics.physics_node:main',
            # Pre-compute simulation → save NPZ
            'precompute_sim = car_physics.precompute_sim:main',
        ],
    },
)
