"""Can the drone read the boards from next to the walls?

    ros2 launch controller_pkg drone_sim.launch.py static_test:=true hfov_deg:=20 \
        width:=1920 height:=1440                                  # terminal 1
    ros2 run controller_pkg snipe_study --ros-args -p tag:=fov20       # terminal 2

Positions: a loop WALL_INSET m inside the walls, every STEP m, at several
heights above the local ground. From every position two modes are tried:

  snipe    aim straight at each board that is within MAX_RANGE m and in
           front of its face (camera pitched to the board centre)
  driveby  camera pointed along the wall, turned 15 or 35 deg towards the
           arena, for both directions of travel - catches boards while
           flying past without aiming

The competition reader + CNN (controller_pkg, unchanged) decide what was
read; ground truth is only used for scoring. Also measures the real-time
factor while the camera is streaming.

Output: ~/cnn_trainer/drone_study/snipe_<time>_<tag>/
  results.csv     every shot
  summary.txt     per board: best spots, success by mode / height
  map_clue<N>.png arena map with every position that read board N
"""
import csv
import math
import time
from pathlib import Path

import cv2
import rclpy
from rosgraph_msgs.msg import Clock

from controller_pkg.drone.vision_study import Study, norm

WALL_INSET = 0.35
STEP = 0.35
ALTS = [0.3, 0.9, 1.6, 2.3]          # above local ground
MAX_RANGE = 10.0
MAX_OFF_NORMAL = math.radians(75)    # board must face the camera this much
DRIVEBY_TURN = [15, 35]              # deg towards the arena
DRIVEBY_PITCH = math.radians(8)
TEXTURE = (Path.home() / '2026_competition_ws/src/2026_competition/src/'
           'world_pkg/world/models/terrain/assets/'
           '2023_Competition_Driving_Surface_v0.2.png')


class SnipeStudy(Study):

    def __init__(self):
        super().__init__()
        tag = self.get_parameter('tag').value
        new = self.out.parent / time.strftime(f'snipe_%Y%m%d_%H%M%S_{tag}')
        self.out.rename(new)
        self.out = new
        self.sim_t = None
        self.create_subscription(Clock, '/clock', self.on_clock, 10)

    def on_clock(self, m):
        self.sim_t = m.clock.sec + m.clock.nanosec * 1e-9

    def measure_rtf(self, secs=10.0):
        while self.sim_t is None:
            rclpy.spin_once(self, timeout_sec=0.1)
        s0, w0 = self.sim_t, time.monotonic()
        while time.monotonic() - w0 < secs:
            rclpy.spin_once(self, timeout_sec=0.05)
        return (self.sim_t - s0) / (time.monotonic() - w0)

    def wall_points(self):
        x0, x1 = -6 + WALL_INSET, 6 - WALL_INSET
        y0, y1 = -2.75 + WALL_INSET, 2.75 - WALL_INSET
        legs = [((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)),
                ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))]
        pts = []
        for (ax, ay), (bx, by) in legs:
            L = math.hypot(bx - ax, by - ay)
            head = math.atan2(by - ay, bx - ax)   # anticlockwise travel
            for k in range(int(L / STEP)):
                t = k * STEP / L
                pts.append((ax + t * (bx - ax), ay + t * (by - ay), head))
        return pts

    def run(self):
        rtf_idle = self.measure_rtf()
        self.get_logger().info(f'clues: {self.clues}  RTF {rtf_idle:.2f}')
        pts = self.wall_points()
        rows = []
        t0 = time.monotonic()
        for alt in ALTS:
            for i, (x, y, head) in enumerate(pts):
                g = self.arena.ground_z(x, y)
                if g is None:
                    continue
                z = g + alt
                if not self.safe(x, y, z):
                    continue
                base = dict(alt=alt, i=i, x=round(x, 2), y=round(y, 2),
                            z=round(z, 2))
                # ---- snipe: aim at every board in front of its face
                for cid, (sx, sy, sz, syaw) in self.signs.items():
                    d = math.hypot(sx - x, sy - y)
                    nrm = math.atan2(math.cos(syaw), -math.sin(syaw))
                    off = abs(math.atan2(math.sin(math.atan2(y - sy, x - sx)
                                                  - nrm),
                                         math.cos(math.atan2(y - sy, x - sx)
                                                  - nrm)))
                    if d > MAX_RANGE or off > MAX_OFF_NORMAL:
                        continue
                    cz = sz + 0.04
                    img = self.place(x, y, z, math.atan2(z - cz, d),
                                     math.atan2(sy - y, sx - x))
                    seen = self.read(img)
                    text, bh = seen.get(cid, ('', 0))
                    truth = norm(self.clues[cid][1])
                    rows.append(dict(base, mode='snipe', heading=None,
                                     clue_id=cid, dist=round(d, 2),
                                     off_deg=round(math.degrees(off)),
                                     read=text, truth=truth,
                                     correct=int(text == truth),
                                     wrong=int(cid in seen and text != truth),
                                     banner_h=bh))
                    if text == truth and self.examples < 40:
                        self.example(img, f'snipe_clue{cid}_alt{alt}_i{i}')
                # ---- drive-by: look along the wall, turned inward
                for direction in (0, math.pi):            # both ways
                    for turn in DRIVEBY_TURN:
                        side = 1 if direction == 0 else -1  # inward = left
                        yaw = head + direction + side * math.radians(turn)
                        img = self.place(x, y, z, DRIVEBY_PITCH, yaw)
                        for cid, (text, bh) in self.read(img).items():
                            truth = norm(self.clues[cid][1])
                            sx, sy = self.signs[cid][:2]
                            rows.append(dict(
                                base, mode='driveby',
                                heading=f"{'ccw' if direction == 0 else 'cw'}"
                                        f'+{turn}',
                                clue_id=cid,
                                dist=round(math.hypot(sx - x, sy - y), 2),
                                read=text, truth=truth,
                                correct=int(text == truth),
                                wrong=int(text != truth), banner_h=bh))
                            if text == truth and self.examples < 40:
                                self.example(img, f'driveby_clue{cid}_alt'
                                                  f'{alt}_i{i}')
            self.get_logger().info(
                f'altitude {alt} m done ({time.monotonic() - t0:.0f} s), '
                'boards read: ' + str(sorted({r['clue_id'] for r in rows
                                              if r['correct']})))
        rtf_end = self.measure_rtf(5.0)
        with open(self.out / 'results.csv', 'w', newline='') as f:
            keys = sorted({k for r in rows for k in r})
            w = csv.DictWriter(f, fieldnames=keys, restval='')
            w.writeheader()
            w.writerows(rows)
        s = self.summary(rows, rtf_idle, rtf_end)
        (self.out / 'summary.txt').write_text(s)
        for cid in sorted(self.signs):
            self.draw_map(rows, cid)
        print(s, flush=True)
        self.get_logger().info(f'results in {self.out}')

    def summary(self, rows, rtf_idle, rtf_end):
        L = [f'clues: {self.clues}',
             f'real-time factor: {rtf_idle:.2f} (streaming, idle), '
             f'{rtf_end:.2f} (after the run)', '']
        L.append('board | snipe: spots that read it (best: dist, height, px) '
                 '| drive-by: spots that read it | wrong reads')
        for cid in sorted(self.signs):
            sn = [r for r in rows if r['clue_id'] == cid and
                  r['mode'] == 'snipe']
            ok = [r for r in sn if r['correct']]
            db = [r for r in rows if r['clue_id'] == cid and
                  r['mode'] == 'driveby' and r['correct']]
            wrong = sum(r['wrong'] for r in rows if r['clue_id'] == cid)
            best = max(ok, key=lambda r: r['banner_h']) if ok else None
            far = max(ok, key=lambda r: r['dist']) if ok else None
            L.append(
                f'  {cid} {self.clues[cid][0]:<7}| snipe {len(ok):3d}/'
                f'{len(sn):<4d}' +
                (f'(sharpest at ({best["x"]},{best["y"]}) alt {best["alt"]}'
                 f' {best["banner_h"]}px; farthest {far["dist"]} m) '
                 if best else '(none) ') +
                f'| drive-by {len(db):3d}' +
                (' (' + ', '.join(sorted({r['heading'] for r in db})) + ')'
                 if db else '') + f' | wrong {wrong}')
        L.append('')
        L.append('snipe success by height (all boards): ' + ', '.join(
            f'{a} m: {sum(r["correct"] for r in rows if r["mode"] == "snipe" and r["alt"] == a)}'
            f'/{sum(1 for r in rows if r["mode"] == "snipe" and r["alt"] == a)}'
            for a in ALTS))
        return '\n'.join(L) + '\n'

    def draw_map(self, rows, cid):
        """Top-down arena (x right, y up) with the spots that read `cid`."""
        tex = cv2.imread(str(TEXTURE))
        H = tex.shape[0]
        mpp = 12.0 / H
        tex = cv2.rotate(tex, cv2.ROTATE_90_COUNTERCLOCKWISE)
        s = 1200 / tex.shape[1]
        img = cv2.resize(tex, None, fx=s, fy=s)
        h = img.shape[0]

        def px(x, y):
            return (int((x + 6) / mpp * s), int(h - (y + 3) / mpp * s))
        sx, sy, _, syaw = self.signs[cid]
        nx, ny = -math.sin(syaw), math.cos(syaw)
        colors = {0.3: (255, 255, 0), 0.9: (0, 200, 255), 1.6: (255, 0, 255),
                  2.3: (255, 255, 255)}
        tried = {(r['x'], r['y']) for r in rows if r['mode'] == 'snipe' and
                 r['clue_id'] == cid}
        for x, y in tried:
            cv2.circle(img, px(x, y), 3, (60, 60, 60), -1)
        for r in rows:
            if r['clue_id'] == cid and r['correct']:
                p = px(r['x'], r['y'])
                if r['mode'] == 'snipe':
                    cv2.circle(img, p, 6, colors[r['alt']], -1)
                else:
                    cv2.rectangle(img, (p[0] - 5, p[1] - 5),
                                  (p[0] + 5, p[1] + 5), colors[r['alt']], 2)
        cv2.circle(img, px(sx, sy), 9, (0, 0, 255), -1)
        cv2.arrowedLine(img, px(sx, sy), px(sx + 0.5 * nx, sy + 0.5 * ny),
                        (0, 0, 255), 3)
        cv2.putText(img, f'board {cid} {self.clues[cid][0]}: dot = snipe, '
                    'square = drive-by, colour = height (cyan .3, orange .9,'
                    ' magenta 1.6, white 2.3 m); grey = tried', (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        cv2.imwrite(str(self.out / f'map_clue{cid}.png'), img)


def main():
    rclpy.init()
    node = SnipeStudy()
    try:
        node.run()
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
