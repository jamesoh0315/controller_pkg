"""Teleport the robot from the command line.

Usage:
    ros2 run controller_pkg teleport X Y [YAW_DEG] [Z]

Example (back to the start position, facing up the road):
    ros2 run controller_pkg teleport -5.5 -2.5 90
"""
import math
import sys

import rclpy
from rclpy.node import Node

from controller_pkg.data_collection.common import Teleporter


def main():
    rclpy.init()
    args = rclpy.utilities.remove_ros_args(sys.argv)[1:]
    if len(args) < 2:
        print(__doc__)
        rclpy.shutdown()
        return 1

    x, y = float(args[0]), float(args[1])
    yaw = math.radians(float(args[2])) if len(args) > 2 else 0.0
    z = float(args[3]) if len(args) > 3 else 0.1

    node = Node('robot_teleporter')
    ok = Teleporter(node).teleport(x, y, z, yaw)
    node.get_logger().info(
        f'Teleport to ({x:.2f}, {y:.2f}, {z:.2f}, yaw={math.degrees(yaw):.0f}'
        f' deg): {"OK" if ok else "FAILED"}')
    node.destroy_node()
    rclpy.shutdown()
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
