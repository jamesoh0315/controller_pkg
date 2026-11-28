"""How well can the drone's camera read the clue boards?

    ros2 launch controller_pkg drone_sim.launch.py static_test:=true   # terminal 1
    ros2 run controller_pkg vision_study                               # terminal 2

Teleports the (gravity-free test) drone to many poses and runs the
competition reader + trained CNN from controller_pkg, unchanged, on its
camera image. Ground truth (sign poses, clue text) is only used to score the
result. Two experiments:

  A  per board: distance x side angle x height above the board, camera aimed
     at the board  -> where does reading work?
  B  wall loop: fly 0.45 m inside the walls at a few heights, camera looking
     inward and down -> which boards get read from a simple perimeter path?

Output: ~/cnn_trainer/drone_study/<run>/ with results_A.csv, results_B.csv,
summary.txt and a few annotated example frames.
"""
import csv
import math
import time
from pathlib import Path

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import Pose
from rclpy.node import Node
from ros_gz_interfaces.msg import Entity
from ros_gz_interfaces.srv import SetEntityPose
from sensor_msgs.msg import Image

from controller_pkg import clue_reader as R
from controller_pkg.data_collection.common import (SET_POSE_SERVICE,
                                                   get_sign_poses, load_clues)
from controller_pkg.data_collection.terrain import ArenaMap

DISTS = [0.6, 1.0, 1.5, 2.0, 3.0, 4.0]
SIDE_DEG = [0, 35, 60]
HEIGHTS = [0.15, 0.5, 1.0, 1.5, 2.5]          # above the board centre
LOOP_ALTS = [0.5, 1.2, 2.2]                    # above the local ground
LOOP_INSET = 0.45
LOOP_STEP = 0.3
LOOK_AHEAD = 2.5                               # loop camera aims this far in
CLEARANCE = 0.15                               # drone body above ground


def quat(roll, pitch, yaw):
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return (sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy, cr * cp * cy + sr * sp * sy)


def norm(s):
    # the board only has room for 11 slots (spaces count); a 12th character
    # is cut off by the sim's own banner, so it can never be read
    return s[:11].replace(' ', '')


class Study(Node):

    def __init__(self):
        super().__init__('drone_vision_study')
        tag = self.declare_parameter('tag', '').value
        self.out = (Path.home() / 'cnn_trainer' / 'drone_study' /
                    (time.strftime('run_%Y%m%d_%H%M%S') +
                     (f'_{tag}' if tag else '')))
        (self.out / 'examples').mkdir(parents=True)
        self.bridge = CvBridge()
        self.frame, self.n = None, 0
        self.create_subscription(Image, '/drone/camera/image_raw',
                                 self.on_img, 1)
        self.cli = self.create_client(SetEntityPose, SET_POSE_SERVICE)
        while not self.cli.wait_for_service(timeout_sec=1.0):
            self.get_logger().info('waiting for set_pose (launch '
                                   'drone_sim.launch.py static_test:=true)')
        self.arena = ArenaMap()
        self.clf = R.CharClassifier()
        self.signs = get_sign_poses()
        if len(self.signs) != 8:
            raise RuntimeError(
                f'only {len(self.signs)}/8 signs found - is exactly one sim '
                'running? (check: ps -eo cmd | grep "gz sim")')
        self.clues = load_clues()
        self.keep_out = [(x, y, 0.3) for x, y, _, _ in self.signs.values()]
        self.examples = 0

    def on_img(self, m):
        self.frame, self.n = m, self.n + 1

    def place(self, x, y, z, pitch, yaw):
        req = SetEntityPose.Request()
        req.entity = Entity(name='drone', type=Entity.MODEL)
        req.pose = Pose()
        req.pose.position.x, req.pose.position.y = float(x), float(y)
        req.pose.position.z = float(z)
        (req.pose.orientation.x, req.pose.orientation.y,
         req.pose.orientation.z, req.pose.orientation.w) = quat(0, pitch, yaw)
        f = self.cli.call_async(req)
        rclpy.spin_until_future_complete(self, f, timeout_sec=5)
        n = self.n
        end = time.monotonic() + 3
        while self.n < n + 3 and time.monotonic() < end:   # fresh frames
            rclpy.spin_once(self, timeout_sec=0.05)
        return self.bridge.imgmsg_to_cv2(self.frame, 'bgr8')

    def safe(self, x, y, z):
        g = self.arena.ground_z(x, y)
        return (g is not None and self.arena.free(x, y, self.keep_out) and
                z > g + CLEARANCE)

    def read(self, img):
        """{clue_id: (text, banner_h px)} for every readable board."""
        out = {}
        for b in R.read_frame(img):
            text = self.clf.read(b, min_conf=0.6)
            if b.clue_id not in out or b.metrics['banner_h'] > out[
                    b.clue_id][1]:
                out[b.clue_id] = (text, b.metrics['banner_h'])
        return out

    def example(self, img, tag):
        if self.examples < 40:
            boards = R.read_frame(img, only_readable=False)
            cv2.imwrite(str(self.out / 'examples' / f'{tag}.jpg'),
                        R.debug_view(img, boards))
            self.examples += 1

    # ------------------------------------------------------------- A
    def experiment_a(self):
        rows = []
        for cid, (sx, sy, sz, syaw) in sorted(self.signs.items()):
            truth = norm(self.clues[cid][1])
            nrm = math.atan2(math.cos(syaw), -math.sin(syaw))
            cz = sz + 0.04                               # board centre
            for d in DISTS:
                for side in SIDE_DEG:
                    a = nrm + math.radians(side)
                    x, y = sx + d * math.cos(a), sy + d * math.sin(a)
                    for h in HEIGHTS:
                        z = cz + h
                        row = dict(clue_id=cid, dist=d, side=side, height=h,
                                   x=round(x, 2), y=round(y, 2),
                                   z=round(z, 2))
                        if not self.safe(x, y, z):
                            rows.append(dict(row, result='skipped'))
                            continue
                        pitch = math.atan2(h, d)
                        yaw = math.atan2(sy - y, sx - x)
                        img = self.place(x, y, z, pitch, yaw)
                        seen = self.read(img)
                        text, bh = seen.get(cid, ('', 0))
                        res = ('correct' if text == truth else
                               'misread' if cid in seen else 'not read')
                        rows.append(dict(row, result=res, read=text,
                                         truth=truth, banner_h=bh))
                        if side == 0 and d in (1.0, 3.0) and h in (0.5,
                                                                   1.5):
                            self.example(img, f'A_clue{cid}_d{d}_h{h}_{res}')
            ok = sum(r['clue_id'] == cid and r['result'] == 'correct'
                     for r in rows)
            self.get_logger().info(f'A: clue {cid} done, {ok} correct poses')
        return rows

    # ------------------------------------------------------------- B
    def loop_points(self):
        x0, x1 = -6 + LOOP_INSET, 6 - LOOP_INSET
        y0, y1 = -2.75 + LOOP_INSET, 2.75 - LOOP_INSET
        # anticlockwise from the start corner; heading = direction of travel,
        # camera looks inward = heading + 90 deg
        legs = [((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)),
                ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))]
        pts = []
        for (ax, ay), (bx, by) in legs:
            L = math.hypot(bx - ax, by - ay)
            head = math.atan2(by - ay, bx - ax)
            for k in range(int(L / LOOP_STEP)):
                t = k * LOOP_STEP / L
                pts.append((ax + t * (bx - ax), ay + t * (by - ay),
                            head + math.pi / 2))
        return pts

    def experiment_b(self):
        rows = []
        pts = self.loop_points()
        for alt in LOOP_ALTS:
            for i, (x, y, yaw) in enumerate(pts):
                g = self.arena.ground_z(x, y) or 0.0
                z = g + alt
                pitch = math.atan2(alt, LOOK_AHEAD)
                img = self.place(x, y, z, pitch, yaw)
                seen = self.read(img)
                for cid, (text, bh) in seen.items():
                    truth = norm(self.clues[cid][1])
                    rows.append(dict(alt=alt, i=i, x=round(x, 2),
                                     y=round(y, 2), z=round(z, 2),
                                     yaw_deg=round(math.degrees(yaw)),
                                     clue_id=cid, read=text, truth=truth,
                                     correct=int(text == truth),
                                     banner_h=bh))
                    if text == truth and self.examples < 40:
                        self.example(img, f'B_alt{alt}_i{i}_clue{cid}')
            got = {r['clue_id'] for r in rows
                   if r['alt'] == alt and r['correct']}
            self.get_logger().info(f'B: altitude {alt} m done, boards read '
                                   f'correctly: {sorted(got)}')
        return rows, len(pts)

    # ------------------------------------------------------------- run
    def run(self):
        self.get_logger().info(f'clues: {self.clues}')
        a = self.experiment_a()
        b, npts = self.experiment_b()
        for name, rows in (('results_A.csv', a), ('results_B.csv', b)):
            if rows:
                keys = sorted({k for r in rows for k in r})
                with open(self.out / name, 'w', newline='') as f:
                    w = csv.DictWriter(f, fieldnames=keys, restval='')
                    w.writeheader()
                    w.writerows(rows)
        s = self.summary(a, b, npts)
        (self.out / 'summary.txt').write_text(s)
        print(s, flush=True)
        self.get_logger().info(f'results in {self.out}')

    def summary(self, a, b, npts):
        L = []
        done = [r for r in a if r['result'] != 'skipped']
        L.append(f'A: {len(done)} poses tested ({len(a) - len(done)} '
                 'skipped: inside obstacles/ground)')
        L.append('A: % read correctly, by height above board (rows) and '
                 'distance (cols), all side angles + boards pooled')
        L.append('   height ' + ''.join(f'{d:>7}m' for d in DISTS))
        for h in HEIGHTS:
            cells = []
            for d in DISTS:
                rs = [r for r in done if r['height'] == h and r['dist'] == d]
                cells.append(f'{100 * np.mean([r["result"] == "correct" for r in rs]):7.0f}%'
                             if rs else '      -')
            L.append(f'   {h:>5} m ' + ''.join(cells))
        L.append('A: by side angle: ' + ', '.join(
            f'{s} deg {100 * np.mean([r["result"] == "correct" for r in done if r["side"] == s]):.0f}%'
            for s in SIDE_DEG))
        L.append('A: per board (correct poses / tested): ' + ', '.join(
            f'{c}: {sum(r["result"] == "correct" for r in done if r["clue_id"] == c)}'
            f'/{sum(r["clue_id"] == c for r in done)}'
            for c in sorted(self.signs)))
        mis = [r for r in done if r['result'] == 'misread']
        L.append(f'A: misreads (board found, wrong text): {len(mis)}' +
                 ('  e.g. ' + ', '.join(f'{r["truth"]}->{r["read"]}'
                                        for r in mis[:8]) if mis else ''))
        L.append('')
        L.append(f'B: wall loop, {npts} positions per altitude')
        for alt in LOOP_ALTS:
            rs = [r for r in b if r['alt'] == alt]
            per = {c: (sum(r['correct'] for r in rs if r['clue_id'] == c),
                       sum(1 for r in rs if r['clue_id'] == c and
                           not r['correct']))
                   for c in sorted(self.signs)}
            L.append(f'   {alt} m: ' + ', '.join(
                f'{c}: {ok} ok' + (f'/{bad} wrong' if bad else '')
                for c, (ok, bad) in per.items()))
        return '\n'.join(L) + '\n'


def main():
    rclpy.init()
    node = Study()
    try:
        node.run()
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
