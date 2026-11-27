"""Automatic data collection around every clue board.

    ros2 run controller_pkg auto_collector

For each sign (live pose read from Gazebo, so randomised signs are handled)
the robot is teleported to random spots in an arc in front of the board -
random distance, random side angle, aimed at the board with a little yaw
jitter. After each teleport it waits for the robot to settle and throws the
shot away if the robot tipped over or the board is not clearly in view.

Output: <out_dir>/<run_name>/ with the PNGs, labels.csv (incl. a bounding
box of the board's blue frame) and a copy of this launch's clues.csv.

Parameters (--ros-args -p name:=value):
    out_dir          default ~/cnn_trainer/raw_images
    run_name         default run_<timestamp>
    samples_per_sign images per board (default 40)
    min_dist/max_dist   distance from board, m (default 0.4 / 2.0)
    max_side_deg     max angle off the board's facing direction (default 65)
    yaw_jitter_deg   aim error, keeps the board off-centre (default 15)
    clues            only these clue ids, e.g. "2,4" (default all)
"""
import math
import random
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from cv_bridge import CvBridge
from geometry_msgs.msg import PoseStamped, Twist
from rclpy.node import Node
from sensor_msgs.msg import Image

from rcl_interfaces.msg import ParameterDescriptor

from controller_pkg.data_collection.common import (
    DEFAULT_OUT_DIR, LABEL_FIELDS, Teleporter, append_row, get_sign_poses,
    load_clues, quat_to_roll_pitch, quat_to_yaw)
from controller_pkg.data_collection.terrain import ArenaMap

HFOV = math.radians(60.0)        # my_robot_pkg camera
MAX_TILT = math.radians(20.0)    # reject if robot rolled/pitched more
MAX_TRIES = 6                    # attempts per accepted image
MAX_SLOPE = math.radians(15.0)   # don't drop the robot on steep ground
DROP = 0.06                      # drop height above the ground, m


def find_board(img, expected_u):
    """Return (x, y, w, h) of the clue board nearest expected_u, or None.

    A board = blue frame blob whose box is mostly filled by the pale banner.
    """
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    blue = cv2.inRange(hsv, (100, 70, 40), (135, 255, 255))
    pale = cv2.inRange(hsv, (0, 0, 70), (180, 60, 255))
    contours, _ = cv2.findContours(blue, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    best = None
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if w * h < 600 or not 0.6 < w / h < 3.0:
            continue
        inner = pale[y + h // 6:y + h - h // 6, x + w // 6:x + w - w // 6]
        if inner.size == 0 or np.count_nonzero(inner) < 0.3 * inner.size:
            continue
        off = abs(x + w / 2 - expected_u)
        if off < 0.25 * img.shape[1] and (best is None or off < best[0]):
            best = (off, (x, y, w, h))
    return best[1] if best else None


class AutoCollector(Node):

    def __init__(self):
        super().__init__('auto_collector')
        p = self.declare_parameter
        out_dir = Path(p('out_dir', str(DEFAULT_OUT_DIR)).value).expanduser()
        run = p('run_name', time.strftime('run_%Y%m%d_%H%M%S')).value
        self.out_dir = out_dir / run
        self.samples = p('samples_per_sign', 40).value
        self.min_d = p('min_dist', 0.4).value
        self.max_d = p('max_dist', 2.0).value
        self.max_side = math.radians(p('max_side_deg', 65.0).value)
        self.yaw_jit = math.radians(p('yaw_jitter_deg', 15.0).value)
        f = str(p('clues', '', ParameterDescriptor(dynamic_typing=True)).value)
        self.only = {int(c) for c in f.split(',') if c} if f else None
        self.arena = ArenaMap()
        self.keep_out = []
        self.dead = 0

        self.bridge = CvBridge()
        self.frame, self.frames = None, 0
        self.pose, self.poses = None, 0
        self.create_subscription(Image, '/camera/image_raw', self.on_image, 1)
        self.create_subscription(PoseStamped, '/robot/pose', self.on_pose, 1)
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 1)
        self.teleporter = Teleporter(self)

    def on_image(self, msg):
        self.frame, self.frames = msg, self.frames + 1

    def on_pose(self, msg):
        self.pose, self.poses = msg.pose, self.poses + 1

    def spin_for(self, cond, timeout):
        end = time.monotonic() + timeout
        while not cond() and time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.02)
        return cond()

    def settle(self):
        """Wait until the robot stops moving. Returns the settled pose."""
        last, still = None, 0
        end = time.monotonic() + 4.0
        while time.monotonic() < end:
            n = self.poses
            if not self.spin_for(lambda: self.poses > n + 4, 1.0):
                return None
            z = self.pose.position.z
            still = still + 1 if last is not None and abs(z - last) < 1e-3 \
                else 0
            last = z
            if still >= 3:
                return self.pose
        return None

    def try_shot(self, sign):
        sx, sy, sz, syaw = sign
        nx, ny = -math.sin(syaw), math.cos(syaw)        # board normal
        for _ in range(200):                            # find a safe spot
            d = random.uniform(self.min_d, self.max_d)
            a = math.atan2(ny, nx) + random.uniform(-self.max_side,
                                                    self.max_side)
            x, y = sx + d * math.cos(a), sy + d * math.sin(a)
            if (self.arena.free(x, y, self.keep_out) and
                    self.arena.slope(x, y) < MAX_SLOPE):
                break
        else:
            return None, 'no safe spot'
        yaw = math.atan2(sy - y, sx - x) + random.uniform(-self.yaw_jit,
                                                          self.yaw_jit)
        z = self.arena.ground_z(x, y) + DROP
        if not self.teleporter.teleport(x, y, z, yaw):
            self.dead += 1
            return None, 'teleport failed'
        pose = self.settle()
        if pose is None:
            self.dead += 1
            return None, 'did not settle'
        self.dead = 0
        roll, pitch = quat_to_roll_pitch(pose.orientation)
        if max(abs(roll), abs(pitch)) > MAX_TILT:
            return None, 'tipped over'

        # where should the board be in the image?
        px, py = pose.position.x, pose.position.y
        ryaw = quat_to_yaw(pose.orientation)
        err = math.atan2(math.sin(math.atan2(sy - py, sx - px) - ryaw),
                         math.cos(math.atan2(sy - py, sx - px) - ryaw))
        if abs(err) > HFOV / 2 * 0.85:
            return None, 'board out of view'

        n = self.frames
        if not self.spin_for(lambda: self.frames >= n + 2, 2.0):
            return None, 'no camera frame'
        img = self.bridge.imgmsg_to_cv2(self.frame, 'bgr8')
        w = img.shape[1]
        expected_u = w / 2 - (w / 2) / math.tan(HFOV / 2) * math.tan(err)
        box = find_board(img, expected_u)
        if box is None:
            self.last_reject = img
            return None, 'board not detected'
        return (img, box, (px, py, pose.position.z, ryaw)), 'ok'

    def run(self):
        self.out_dir.mkdir(parents=True, exist_ok=True)
        clues_csv = (Path(get_package_share_directory('world_pkg'))
                     / 'world' / 'clues.csv')
        shutil.copy(clues_csv, self.out_dir / 'clues.csv')
        clues = load_clues()
        signs = get_sign_poses()
        if len(signs) == 0:
            self.get_logger().error('Could not read sign poses from gz')
            return
        self.keep_out = [(x, y, 0.25) for x, y, _, _ in signs.values()]
        self.cmd_pub.publish(Twist())
        self.get_logger().info(f'Clues this launch: {clues}')

        for cid, sign in sorted(signs.items()):
            if self.only and cid not in self.only:
                continue
            ctype, cval = clues.get(cid, ('', ''))
            saved, rejects = 0, {}
            for _ in range(self.samples * MAX_TRIES):
                if saved >= self.samples:
                    break
                if self.dead >= 5:
                    self.get_logger().error(
                        'Gazebo stopped responding - aborting')
                    return False
                shot, why = self.try_shot(sign)
                if shot is None:
                    rejects[why] = rejects.get(why, 0) + 1
                    if why == 'board not detected' and \
                            rejects[why] <= 3:          # keep a few to check
                        rej = self.out_dir / 'rejected'
                        rej.mkdir(exist_ok=True)
                        cv2.imwrite(str(rej / f'clue{cid}_{rejects[why]}.png'),
                                    self.last_reject)
                    continue
                img, (bx, by, bw, bh), (x, y, z, yaw) = shot
                name = f'clue{cid}_{time.time_ns()}.png'
                cv2.imwrite(str(self.out_dir / name), img)
                append_row(self.out_dir / 'labels.csv', LABEL_FIELDS, {
                    'filename': name, 'clue_id': cid, 'clue_type': ctype,
                    'clue_value': cval, 'x': f'{x:.3f}', 'y': f'{y:.3f}',
                    'z': f'{z:.3f}', 'yaw': f'{yaw:.3f}', 'source': 'auto',
                    'bbox_x': bx, 'bbox_y': by, 'bbox_w': bw, 'bbox_h': bh})
                saved += 1
            self.get_logger().info(
                f'clue {cid} ({ctype}={cval}): saved {saved}, '
                f'rejected {rejects}')
        self.get_logger().info(f'Done -> {self.out_dir}')
        return True


def main():
    rclpy.init()
    node = AutoCollector()
    try:
        ok = node.run()
    except KeyboardInterrupt:
        ok = False
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
