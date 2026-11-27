"""Shared helpers for the CNN data-collection tools.

NOTE: these tools use the /world/fast_world/set_pose service and the
/robot/pose topic. Both are ground-truth "cheats" that are fine for collecting
training data but must NOT be used by the competition controller.
"""
import csv
import math
import re
import subprocess
from pathlib import Path

import rclpy
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import Pose
from ros_gz_interfaces.msg import Entity
from ros_gz_interfaces.srv import SetEntityPose

WORLD_NAME = 'fast_world'
ROBOT_NAME = 'my_robot'
SET_POSE_SERVICE = f'/world/{WORLD_NAME}/set_pose'

DEFAULT_OUT_DIR = Path.home() / 'cnn_trainer' / 'raw_images'
DEFAULT_VIEWPOINTS = Path.home() / 'cnn_trainer' / 'viewpoints.csv'

LABEL_FIELDS = ['filename', 'clue_id', 'clue_type', 'clue_value',
                'x', 'y', 'z', 'yaw', 'source',
                'bbox_x', 'bbox_y', 'bbox_w', 'bbox_h']
NUM_SIGNS = 8
VIEWPOINT_FIELDS = ['clue_id', 'x', 'y', 'z', 'yaw']


def yaw_to_quat(yaw):
    """Return (qx, qy, qz, qw) for a rotation of `yaw` radians about z."""
    return 0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0)


def quat_to_yaw(q):
    """Extract yaw (radians) from a geometry_msgs Quaternion."""
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                      1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class Teleporter:
    """Wraps the bridged Gazebo set_pose service for a given node."""

    def __init__(self, node, model_name=ROBOT_NAME):
        self.node = node
        self.model_name = model_name
        self.client = node.create_client(SetEntityPose, SET_POSE_SERVICE)
        while not self.client.wait_for_service(timeout_sec=1.0):
            node.get_logger().info(
                f'Waiting for {SET_POSE_SERVICE} (sim started with '
                'data_collection.launch.py?)...')

    def teleport(self, x, y, z=0.1, yaw=0.0, timeout_sec=5.0):
        req = SetEntityPose.Request()
        req.entity = Entity(name=self.model_name, type=Entity.MODEL)
        req.pose = Pose()
        req.pose.position.x = float(x)
        req.pose.position.y = float(y)
        req.pose.position.z = float(z)
        (req.pose.orientation.x, req.pose.orientation.y,
         req.pose.orientation.z, req.pose.orientation.w) = yaw_to_quat(yaw)

        future = self.client.call_async(req)
        rclpy.spin_until_future_complete(self.node, future,
                                         timeout_sec=timeout_sec)
        result = future.result()
        return bool(result and result.success)


def quat_to_roll_pitch(q):
    roll = math.atan2(2.0 * (q.w * q.x + q.y * q.z),
                      1.0 - 2.0 * (q.x * q.x + q.y * q.y))
    pitch = math.asin(max(-1.0, min(1.0, 2.0 * (q.w * q.y - q.z * q.x))))
    return roll, pitch


def get_sign_poses():
    """Ask Gazebo where each sign is this launch.

    Returns {clue_id: (x, y, z, yaw)}. Uses the `gz` CLI, so it sees the
    randomised sign positions too. Data collection only.
    """
    poses = {}
    for i in range(NUM_SIGNS):
        out = subprocess.run(['gz', 'model', '-m', f'sign_{i}', '-p'],
                             capture_output=True, text=True, timeout=10
                             ).stdout
        rows = re.findall(r'\[([-\d.e ]+)\]', out)
        if len(rows) >= 2:
            x, y, z = (float(v) for v in rows[-2].split())
            yaw = float(rows[-1].split()[2])
            poses[i + 1] = (x, y, z, yaw)
    return poses


def load_clues():
    """Return {clue_id (1-8): (clue_type, clue_value)} for the current launch.

    The launch file regenerates world/clues.csv every time the sim starts, and
    sign_{i} shows row i, which is scored as clue id i + 1.
    """
    path = (Path(get_package_share_directory('world_pkg'))
            / 'world' / 'clues.csv')
    clues = {}
    with open(path) as f:
        for i, row in enumerate(csv.reader(f)):
            if len(row) >= 2:
                clues[i + 1] = (row[0], row[1])
    return clues


def append_row(csv_path, fields, row):
    """Append a dict row to a CSV, writing the header if the file is new."""
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    new = not csv_path.exists()
    with open(csv_path, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields, restval='')
        if new:
            writer.writeheader()
        writer.writerow(row)


def read_viewpoints(csv_path):
    with open(csv_path) as f:
        return [{'clue_id': int(r['clue_id']), 'x': float(r['x']),
                 'y': float(r['y']), 'z': float(r['z']),
                 'yaw': float(r['yaw'])}
                for r in csv.DictReader(f)]
