import sys
if sys.prefix == '/usr':
    sys.real_prefix = sys.prefix
    sys.prefix = sys.exec_prefix = '/mnt/c/Users/Артём/PycharmProjects/PYTHON_SIM/ros_ws/install/car_physics'
