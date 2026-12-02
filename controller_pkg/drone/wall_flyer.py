"""Fly along the arena walls and read the clue boards on the way.

    ros2 launch controller_pkg drone_sim.launch.py x:=-5.55 y:=-1.0 yaw:=1.5708 \
        hfov_deg:=20 width:=1920 height:=1440 cam_yaw_deg:=-90 cam_pitch_deg:=8
    ros2 run controller_pkg wall_flyer

How it flies (force control only, as the rules require for flying robots):
  * forces/torques go to the drone body through Gazebo's ApplyLinkWrench
    system (added to the world at startup, if missing)
  * altitude:  thrust = weight + PID on the down-facing depth sensor
  * attitude:  torques keep roll/pitch at 0 and the heading parallel to the
               wall (IMU orientation + rates)
  * wall:      the wall is ALWAYS on the drone's left (depth ring), so the
               right-facing camera always looks into the arena. The drone
               flies forwards or backwards along it - it does not need to
               face where it is going.

Route (MISSION): see the list below - west wall north, part of the north
wall (stops before the mountain), back, down the west wall, the whole south
wall, up the east wall, then a climb to look at the mountain-top board.
A leg ends at a wall across the direction of travel (a wide flat surface;
trees are ignored, see wall/zones in MISSION) or after a set distance,
measured from the walls at both ends of the leg.

Sensors used: /drone/imu, /drone/depth_{front,left,back,right} (a 360 deg
depth ring standing in for a lidar), /drone/down, /drone/camera/image_raw.
No absolute position is used for control (Gazebo's pose is polled only to
log the flown path for evaluation).

Boards and the live view: run `ros2 run controller_pkg drone_eyes` alongside.
It reads the boards and shows the camera in its own process - doing that in
here slows the control loop enough to make the drone wobble and tip over.
This node publishes /drone/status (JSON) for it; the flown path goes to
~/cnn_trainer/drone_flights/<time>/flight.csv.
"""
import csv
import json
import math
import signal
import re
import subprocess
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import rclpy
import rclpy.signals
from cv_bridge import CvBridge
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from ros_gz_interfaces.msg import Entity, EntityWrench
from sensor_msgs.msg import Image, Imu
from std_msgs.msg import String

from controller_pkg import clue_reader as R

WORLD = 'fast_world'
LINK = 'drone::drone_chassis'
MASS = 1.03        # with the two extra 10 g cameras (1.01 without)
G = 9.8          # world gravity in fast_empty.sdf

# dir: +1 = fly forwards, -1 = backwards (wall stays on the left either way)
# until 'wall': a wall across the direction of travel;  'dist': metres;
#       'fwall': until the wall the leg faces is `fwall` m away
# goto: {compass: m} hold these distances to walls (E/N/W/S), from the depth
#       ring;  touch: then creep that way until something stops the drone,
#       back off and stay at home
# turn: degrees to rotate at the end (+ = left)
# look: rotate by this many degrees (optionally at height `alt`), hold
#       `hold` s so the cameras can read, rotate back. With aim=(m from the
#       wall the leg faces, m from the left wall) it keeps camera `cam`
#       (deg, -90 = right) pointed at that spot from the measured walls.
# wall: distance from the left wall on this leg (default wall_dist)
# hold_front: distance to hold from the wall the leg faces during a look
# zones: ((until this far from the wall the leg faces, wall distance), ...)
#       by distance flown from where the leg starts
# board: skip (or end) the step once drone_eyes has confirmed that clue
MISSION = [
    dict(name='west wall north', dir=+1, until='wall', turn=-90),
    # board 4 faces the north wall from 1.9 m out, behind a big oak trunk
    # (-0.92, 0.92) as seen from straight in front: go ~0.5 m past it
    # (mountain starts at x ~0.4) and point the main camera back at it
    # (turns back as soon as clue 4 is read - the along-wall camera often
    # gets it long before that)
    dict(name='north wall east', dir=+1, until='dist', dist=5.25, turn=0,
         board=4),
    dict(name='look at board 4', look=-16, hold=2.0, board=4),
    dict(name='north wall back', dir=-1, until='wall', turn=+90),
    # fir trees in a row 1 m from this wall (their collision shapes are
    # tiny: the drone passes through the visible branches). 0.36 m left
    # only ~0.2 m to the wall and the drone clipped it in several runs
    dict(name='west wall south', dir=-1, until='wall', turn=+90, wall=0.45),
    # board 1 faces south right beside the west wall: from the SW corner,
    # aim the wide close-up camera (right side, cam=-90) at it. aim = where
    # the board is: (m from the wall the leg faces, m from the left wall)
    dict(name='look at board 1', look=+33, aim=(0.19, 1.11), cam=-90,
         hold=3.0, board=1, wall=0.45, hold_front=0.45),
    # board 5 faces the south wall 1.0 (+-0.2) m out, 5.17 m from the west
    # wall: stop beside it so the close-up camera gets a good look
    # trees along the south wall: hug it past the fir (-5, -2), thread
    # between the oaks (-3, -2) and (-2.8, -2.5), hug it past (0, -2)
    dict(name='south wall east (to board 5)', dir=-1, until='fwall',
         fwall=4.95, turn=0, zones=((1.8, 0.33), (4.2, 0.48),
                                             (99, 0.38))),
    dict(name='look at board 5', look=0, aim=(5.17, 1.0), cam=-90, hold=2.0,
         board=5),
    dict(name='south wall east (to the lake)', dir=-1, until='fwall',
         fwall=6.45, turn=0, wall=0.38),
    # board 6 faces west across the lake: rise, point the main camera at it
    dict(name='look at board 6', look=-81, hold=2.5, alt=0.9, board=6,
         wall=0.38),
    dict(name='south wall east', dir=-1, until='wall', turn=+90),
    dict(name='east wall north', dir=-1, until='wall', turn=0),
    dict(name='east wall back', dir=+1, until='dist', dist=0.9, turn=0),
    # before the tunnel: climb well away from the wall and the mountain - up
    # there nothing holds the position (seen: 0.8 m of drift, onto the wall)
    dict(name='away from the east wall', goto={'E': 1.35, 'S': 4.05},
         board=8, tunnel=True),
    dict(name='climb for the peak board', climb=2.2, hold=8.0, board=8),
    # tunnel bonus (+5, judge's button). The tunnel is a brick tube running
    # east-west against the north wall (x 2.75-3.66, y 2.01-2.59); its east
    # end leans back like a ramp. From the climb spot (about 1.4 m from the
    # east and the north wall): turn to face east (north wall on the left),
    # go north to the wall, then west along it at the usual height until
    # the tube's east end stops or tips the drone - far from the mountain
    # cliff. Board 7 (y 2.01) passes ~0.15 m to the south; Baby Yoda (10 cm)
    # walks below.
    dict(name='turn to face east', goto={'E': 1.35, 'S': 4.05},
         heading=0, tunnel=True),
    dict(name='north to the north wall', goto={'N': 0.45, 'E': 1.35},
         tunnel=True),
    dict(name='north wall west into the tunnel', dir=-1, until='touch',
         dist=3.0, turn=0, wall=0.35, imu_only=True, tunnel=True),
    dict(name='away from the tunnel', dir=+1, until='dist', dist=0.5,
         turn=0, wall=0.35, imu_only=True, tunnel=True),
]

COMPASS = {'E': 0.0, 'N': math.pi / 2, 'W': math.pi, 'S': -math.pi / 2}
GOTO_STATES = ('GOTO', 'TOUCH', 'TOUCH_HOLD', 'BACKOFF', 'HOVER')
TUNNEL_LATEST = 190.0      # s of flight: later than this, skip the tunnel


# Uniform noise added to every IMU reading (+- these, independent per axis).
# Done here because Gazebo's IMU only offers Gaussian noise, and has none at
# all for the orientation. The imu_noise parameter scales all three.
NOISE_ACC = 0.1            # m/s^2
NOISE_GYRO = 0.01          # rad/s
NOISE_ANGLE = 0.01         # rad (0.6 deg): roll, pitch and heading


def small_rot(e):
    """Rotation matrix for a rotation vector (exact, any size)."""
    return cv2.Rodrigues(np.asarray(e, dtype=float))[0]


def smooth(x):
    """0..1 ramp with a soft start and end, and its slope."""
    x = max(0.0, min(1.0, x))
    return x * x * (3 - 2 * x), 6 * x * (1 - x)


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def rot(q):
    """Rotation matrix (body -> world) from a geometry_msgs quaternion."""
    x, y, z, w = q.x, q.y, q.z, q.w
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def ensure_wrench_system():
    """Add ApplyLinkWrench to the world unless something already listens."""
    info = subprocess.run(['gz', 'topic', '-i', '-t',
                           f'/world/{WORLD}/wrench/persistent'],
                          capture_output=True, text=True, timeout=10).stdout
    subs = info.split('Subscribers')[-1] if 'Subscribers' in info else ''
    if 'tcp://' in subs:
        return 'already loaded'
    subprocess.run([
        'gz', 'service', '-s', f'/world/{WORLD}/entity/system/add',
        '--reqtype', 'gz.msgs.EntityPlugin_V', '--reptype', 'gz.msgs.Boolean',
        '--timeout', '5000', '--req',
        f'entity: {{name: "{WORLD}", type: WORLD}} plugins: {{name: '
        '"gz::sim::systems::ApplyLinkWrench", filename: '
        '"gz-sim-apply-link-wrench-system"}'],
        capture_output=True, text=True, timeout=15)
    return 'added'


def end_info(r, ang, centre):
    """What is in the sector around `centre` (0 = front, pi = back)?

    Returns (near, wall_dist, along): nearest range within +-25 deg; the
    distance to a wide flat surface across that direction (or inf); and the
    median range straight along it (for odometry)."""
    d = np.abs(np.arctan2(np.sin(ang - centre), np.cos(ang - centre)))
    ok = np.isfinite(r) & (r > 0.05)
    s25 = ok & (d < math.radians(25))
    near = float(r[s25].min()) if s25.any() else math.inf
    s4 = ok & (d < math.radians(4))
    along = float(np.median(r[s4])) if s4.sum() >= 3 else math.inf
    wall = math.inf
    s = ok & (d < math.radians(40)) & (r < near + 0.4)
    if s.sum() >= 25:
        # points in a frame whose x axis points along `centre`
        rel = ang[s] - centre
        x, y = r[s] * np.cos(rel), r[s] * np.sin(rel)
        if np.ptp(y) > 0.5:                       # wide, not a tree trunk
            a, b = np.polyfit(y, x, 1)            # x = a*y + b
            res = np.abs(x - (a * y + b)).mean()
            if res < 0.04 and abs(math.atan(a)) < math.radians(25):
                wall = abs(b) / math.sqrt(1 + a * a)
    return near, wall, along


def wall_line(ang, r, bearing):
    """Distance to the WALL in direction `bearing` (body frame), ignoring
    trees/boards: a wall is many points at the same distance along that
    direction, spread over >= 0.8 m sideways; a tree is a small blob.

    Returns (wall distance or inf, nearest point on that side)."""
    off = np.abs(np.arctan2(np.sin(ang - bearing), np.cos(ang - bearing)))
    s = np.isfinite(r) & (r > 0.05) & (off < math.radians(70))
    if not s.any():
        return math.inf, math.inf
    near = float(r[s & (off < math.radians(90))].min())
    d = r[s] * np.cos(ang[s] - bearing)            # towards the wall
    u = r[s] * np.sin(ang[s] - bearing)            # along the wall
    order = np.argsort(d)
    d, u = d[order], u[order]
    j = 0
    for i in range(len(d)):                        # nearest first
        while d[j] < d[i] - 0.06:
            j += 1
        k = np.searchsorted(d, d[i] + 0.06, side='right')
        if k - j >= 12 and np.ptp(u[j:k]) >= 0.8:
            return float(np.median(d[j:k])), near
    return math.inf, near


class WallFlyer(Node):

    def __init__(self):
        super().__init__('wall_flyer', parameter_overrides=[
            Parameter('use_sim_time', Parameter.Type.BOOL, True)])
        p = self.declare_parameter
        self.alt = p('altitude', 0.35).value          # m above ground
        self.wall_dist = p('wall_dist', 0.55).value   # m from left wall
        self.speed = p('speed', 0.3).value            # m/s along the wall
        self.max_time = p('max_time', 300.0).value    # s (sim time)
        # competition: never touch ground truth (no Gazebo pose for the log,
        # no clue file for the summary) - only the drone's own sensors
        self.competition = p('competition', False).value
        # board reading + the view run in drone_eyes (a separate process):
        # in here they slow the control loop enough to destabilise the drone
        self.read_boards = p('read_boards', False).value
        self.use_ring_velocity = True     # flight_test turns this off
        self.gt_period = 1.0              # ground-truth poll period (log)
        self.show = p('show', False).value            # live view window

        # after touching the tunnel: 'drop' = stop the timer and switch
        # off at once (the drone drops beside the tunnel - the run is over);
        # 'hover' = back off and hover until Ctrl+C
        self.tunnel_end = p('tunnel_end', 'drop').value

        # tunnel:=false = the route ends after the peak board
        if not p('tunnel', True).value:
            MISSION[:] = [m for m in MISSION if not m.get('tunnel')]

        self.imu_noise = p('imu_noise', 1.0).value    # 0 = none
        self.rng = np.random.default_rng()

        self.stalls = {'ring': 0, 'height': 0, 'imu': 0}  # (logging only)
        self.stall_max = {'ring': 0.0, 'height': 0.0, 'imu': 0.0}
        self.stale_now = {}

        self.out = Path.home() / 'cnn_trainer' / 'drone_flights' / \
            time.strftime('%Y%m%d_%H%M%S')
        (self.out / 'confirmed').mkdir(parents=True)

        # ---------------- state estimate
        self.q = None
        self.R = np.eye(3)
        self.w = np.zeros(3)            # body angular rate
        self.v = np.zeros(3)            # world velocity estimate
        self.wind = np.zeros(2)         # sideways push we don't command, m/s^2
        self.t_imu = None
        self.h = None                   # height above ground
        self.h_prev = None
        self.h_seen = None              # time of the last height reading
        self.t_bump = None              # since when a bump below is ignored
        self.scan = None
        self.ring = {}

        # ---------------- mission state
        self.state = 'INIT'
        self.t_state = 0.0
        self.t0 = None
        self.leg = -1
        self.leg_heading = None         # compass heading of the current leg
        self.d_wall_est = None          # last wall distance (hidden walls)
        self.s_zone = 0.0               # front-wall distance at leg start
        self.went = False               # reached the last leg's place
        self.retried = False
        self.touched = False            # tunnel touched
        self.in_contact = False         # about to touch / touching
        self.t_unsettled = 0.0
        self.creep = []                 # (t, opposite wall distance)
        self.look_ref = None            # front-wall distance held in a look
        self.t_vcorr = 0.0              # last time the ring corrected v
        self.t_wall = 0.0
        self.s_leg = 0.0                # distance flown on this leg
        self.h_ref = 0.0
        self.yaw_ref = None
        self.integ = np.zeros(3)        # along, left, up (m/s^2)
        self.applied = np.zeros(6)      # wrench currently applied in gz
        self.clear_wait = False         # cleared, not sent again yet
        self.cleared = np.zeros(6)      # the wrench to send after a clear
        self.before = np.zeros(6)       # the wrench that was cleared
        self.n_lost = self.n_double = 0   # IMU samples without / with 2x thrust
        self.t_full = 0.0               # when the whole force was last sent
        self.resends = 0
        self.last_clear = 0.0
        self.last_ctrl = None

        # ---------------- board reading
        self.bridge = CvBridge()
        self.clf = R.CharClassifier() if self.read_boards else None
        self.votes = defaultdict(Counter)
        self.confirmed = {}
        self.frames_read = 0
        self.vis = None                 # latest annotated camera frame
        self.ring_pts = None            # latest depth ring (angles, ranges)

        ctrl = MutuallyExclusiveCallbackGroup()
        cam = MutuallyExclusiveCallbackGroup()
        self.create_subscription(Imu, '/drone/imu', self.on_imu, 50,
                                 callback_group=ctrl)
        for i, d in enumerate(('front', 'left', 'back', 'right')):
            self.create_subscription(
                Image, f'/drone/depth_{d}',
                lambda m, d=d, yaw=i * math.pi / 2: self.on_depth(m, d, yaw),
                5, callback_group=ctrl)
        self.create_subscription(Image, '/drone/down', self.on_down, 5,
                                 callback_group=ctrl)
        if self.read_boards or self.show:
            self.create_subscription(Image, '/drone/camera/image_raw',
                                     self.on_image, 1, callback_group=cam)
        self.pub_status = self.create_publisher(String, '/drone/status', 5)
        self.confirmed_ids = set()      # clue ids drone_eyes has confirmed
        self.create_subscription(
            String, '/drone/clues',
            lambda m: self.confirmed_ids.add(int(m.data.split(',')[0])), 10)
        self.pub = self.create_publisher(
            EntityWrench, f'/world/{WORLD}/wrench/persistent', 50)
        self.pub_clear = self.create_publisher(
            Entity, f'/world/{WORLD}/wrench/clear', 10)
        self.create_timer(0.02, self.control, callback_group=ctrl)

        self.log = open(self.out / 'flight.csv', 'w', newline='')
        self.logw = csv.writer(self.log)
        self.logw.writerow(['t', 'state', 'leg', 's_leg', 'h', 'dL',
                            'travel_near', 'travel_wall', 'yaw', 'v_along',
                            'v_left', 'vz', 'gt_x', 'gt_y', 'gt_z',
                            'd_E', 'd_S', 'near_N'])
        self.gt = (math.nan,) * 3
        if not self.competition:      # evaluation only: logged, never flown
            threading.Thread(target=self.poll_ground_truth,
                             daemon=True).start()
        else:
            self.get_logger().info('COMPETITION mode: no ground truth used')
        self.get_logger().info(f'wrench system: {ensure_wrench_system()}')
        self.get_logger().info(f'logging to {self.out}')

    # ============================================================ sensors
    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_imu(self, m):
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        self.q = m.orientation
        n_acc, n_gyro, n_angle = (
            self.imu_noise * level * self.rng.uniform(-1, 1, 3)
            for level in (NOISE_ACC, NOISE_GYRO, NOISE_ANGLE))
        self.R = rot(m.orientation) @ small_rot(n_angle)
        self.w = np.array([m.angular_velocity.x, m.angular_velocity.y,
                           m.angular_velocity.z]) + n_gyro
        a_body = np.array([m.linear_acceleration.x, m.linear_acceleration.y,
                           m.linear_acceleration.z]) + n_acc
        if self.t_imu is not None and 0 < t - self.t_imu < 0.1:
            a_world = self.R @ a_body - np.array([0, 0, G])
            self.v += a_world * (t - self.t_imu)
            # what the IMU feels beyond the force we apply is the wind
            dt = t - self.t_imu
            if self.applied[2] > 1.0:            # (flying, not cleared)
                extra = a_world[:2] - self.applied[:2] / MASS
                # (a push back from something we touch is not wind)
                if not self.in_contact:
                    self.wind += (1 - math.exp(-dt / 0.25)) * (
                        np.clip(extra, -4, 4) - self.wind)
            self.check_thrust(float((self.R @ a_body)[2]), t)
        self.t_imu = t

    def check_thrust(self, fz, t):
        """Clears and forces travel separately and can arrive in either order,
        so feel with the IMU (fz = its vertical reading, m/s^2) what happened:
        after a clear, send the force again once the old one is gone."""
        want = (self.cleared if self.clear_wait else self.applied)[2] / MASS
        if want < 6 or self.state == 'ABORTED':
            self.n_lost = self.n_double = 0
            return
        gone = fz < 0.35 * want
        if self.clear_wait:
            if gone:
                self.send(self.cleared)
                self.t_full = t
            elif t - self.last_clear > 0.25:     # not felt (or on the ground)
                self.clear_wait = False
                self.t_full = t
                if self.h is None or self.h > 0.12:
                    self.applied = self.before.copy()   # still pushing
            self.n_lost = self.n_double = 0
            return
        # Anything else is a mix-up - but only readings from well after the
        # last full send count (older ones still show the gap: acting on
        # them sent the force twice, and the drone shot up)
        late = t - self.t_full > 0.2
        self.n_lost = self.n_lost + 1 if late and gone else 0
        self.n_double = self.n_double + 1 if late and fz > 1.6 * want else 0
        if self.n_lost >= 6:                     # a late clear took it away
            self.resends += 1
            wrench = self.applied.copy()
            self.applied[:] = 0
            self.send(wrench)
            self.t_full = t
        elif self.n_double >= 6:                 # more than we sent: start over
            self.resends += 1
            self.last_clear = -1.0
            self.t_full = t

    @staticmethod
    def depth(m):
        return np.frombuffer(bytes(m.data), dtype='<f4').reshape(
            m.height, m.width)

    def on_down(self, m):
        d = self.depth(m)
        fin = d[np.isfinite(d)]
        if fin.size:
            r = float(np.median(fin))
        elif self.h is None or self.h < 0.1:
            r = 0.0                       # closer than the near clip: landed
        else:
            return
        tilt = math.acos(max(-1.0, min(1.0, self.R[2, 2])))
        h = r * math.cos(tilt)
        t = self.now()
        # into the tunnel: its roof under us is not the ground - ignore
        # anything closer than our own height estimate, however long the
        # gap since the last reading (following the roof up flew the drone
        # over the tunnel and the mountain)
        if self.h is not None and h < self.h - 0.06 and \
                self.state == 'FOLLOW' and self.leg_flag('imu_only') and \
                MISSION[self.leg].get('until') == 'touch':
            if self.h_seen is not None:
                self.h += self.v[2] * min(0.2, max(0.0, t - self.h_seen))
            self.h_seen, self.h_prev = t, None
            return
        # a tree below is not the ground: for up to 1.2 s carry the height on
        # with our own vertical speed instead of climbing over it
        if self.h_seen is not None and self.state in (
                'FOLLOW', 'TURN', 'LOOK', 'LOOK_HOLD', 'LOOK_BACK'):
            dt = t - self.h_seen
            if 0 < dt < 0.2 and h < self.h + self.v[2] * dt - 0.06 and \
                    self.h < 0.6:
                if self.t_bump is None:
                    self.t_bump = t
                # (into the tunnel: never - its roof under us is not the
                # ground; following it up flew the drone over the tunnel
                # and the mountain without touching anything)
                if t - self.t_bump < 1.2 or self.leg_flag('imu_only') and \
                        MISSION[self.leg].get('until') == 'touch':
                    self.h += self.v[2] * dt
                    self.h_seen, self.h_prev = t, None
                    return
            else:
                self.t_bump = None
        self.h_seen = t
        if self.h is not None and abs(h - self.h) > 0.3:
            self.h_jumps = getattr(self, 'h_jumps', 0) + 1
            if self.h_jumps < 4:          # one-frame glitch: ignore it
                return
        self.h_jumps = 0
        if self.h_prev is not None:
            dt = t - self.h_prev[1]
            if 0 < dt < 0.2 and abs(h - self.h_prev[0]) < 0.15:
                vz_meas = (h - self.h_prev[0]) / dt
                self.v[2] += 0.15 * (vz_meas - self.v[2])
        self.h_prev = (h, t)
        self.h = h

    def on_depth(self, m, d, yaw):
        """Middle row of a 90-deg depth camera -> (angles, ranges)."""
        row = self.depth(m)[m.height // 2].astype(float)
        w = m.width
        f = (w / 2) / math.tan(math.pi / 4)
        theta = np.arctan(((w / 2) - (np.arange(w) + 0.5)) / f)  # + = left
        # depth is along the optical axis; cameras sit 6 cm out from centre
        self.ring[d] = (yaw + theta, row / np.cos(theta) + 0.06)
        if d == 'front' and len(self.ring) == 4:
            ang = np.concatenate([self.ring[k][0] for k in self.ring])
            rng = np.concatenate([self.ring[k][1] for k in self.ring])
            ang = np.arctan2(np.sin(ang), np.cos(ang))
            t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
            self.on_scan(rng, ang, t)

    def on_scan(self, r, ang, t):
        self.ring_pts = (ang, r)
        ok = np.isfinite(r) & (r > 0.05)
        deg = np.degrees(ang)
        s = ok & (deg >= 45) & (deg <= 135)
        dL = float(r[s].min()) if s.any() else math.inf
        # wall direction from the points beside us (y = a x + b, body frame)
        wall_ang = None
        s = ok & (deg >= 60) & (deg <= 120) & (r < dL + 0.3)
        if s.sum() >= 12:
            xs, ys = r[s] * np.cos(ang[s]), r[s] * np.sin(ang[s])
            a, b = np.polyfit(xs, ys, 1)
            if np.abs(ys - (a * xs + b)).mean() < 0.03:
                wall_ang = math.atan(a)
        front = end_info(r, ang, 0.0)
        back = end_info(r, ang, math.pi)
        # distance to the wall being followed (left of the leg heading,
        # whichever way the drone is turned); trees are not walls
        dw = math.inf
        if self.leg_heading is not None:
            yaw = math.atan2(self.R[1, 0], self.R[0, 0])
            dw = wall_line(ang, r, wrap(self.leg_heading + math.pi / 2 -
                                        yaw))[0]
        cur = dict(t=t, dL=dL, wall_ang=wall_ang, front=front, back=back,
                   dw=dw, head=self.leg_heading)

        # correct the IMU-integrated velocity with range rates (body frame)
        # above the 0.5 m walls the ring only sees far things (trees, the
        # mountain) - their range rates are not reliable: use the IMU alone
        # (while passing the wall tops they are plain wrong: 0.25 m/s seen)
        above_walls = self.leg_flag('imu_only') or \
            self.state in ('CLIMB', 'DESCEND') or (
            self.h is not None and self.h > 0.42)
        if self.scan is not None and abs(self.w[2]) < 0.3 and \
                self.use_ring_velocity and not above_walls:
            dt = t - self.scan['t']
            if 0 < dt < 0.25:
                fwd = self.R[:2, 0] / max(np.linalg.norm(self.R[:2, 0]), 1e-6)
                left = np.array([-fwd[1], fwd[0]])
                vb = np.array([fwd @ self.v[:2], left @ self.v[:2]])
                meas_f = []
                fa, fa0 = front[2], self.scan['front'][2]
                ba, ba0 = back[2], self.scan['back'][2]
                if fa < 12 and fa0 < 12 and abs(fa - fa0) < 0.08:
                    meas_f.append(-(fa - fa0) / dt)
                if ba < 12 and ba0 < 12 and abs(ba - ba0) < 0.08:
                    meas_f.append((ba - ba0) / dt)
                if meas_f:
                    vb[0] += 0.35 * (float(np.mean(meas_f)) - vb[0])
                    self.t_vcorr = t
                self.v[:2] = vb[0] * fwd + vb[1] * left
                # sideways: only from the wall being followed, not from the
                # nearest thing beside us (that can be a tree)
                dl = dw - self.scan['dw'] \
                    if self.scan['head'] == self.leg_heading else math.inf
                if math.isfinite(dl) and abs(dl) < 0.08:
                    a = self.leg_heading + math.pi / 2
                    n = np.array([math.cos(a), math.sin(a)])
                    self.v[:2] += 0.35 * (-dl / dt - n @ self.v[:2]) * n
                    self.t_vcorr = t
        self.scan = cur

    # ============================================================ control
    def control(self):
        t = self.now()
        if self.q is None or self.h is None or self.scan is None:
            return
        dt = 0.02 if self.last_ctrl is None else \
            min(0.1, max(0.0, t - self.last_ctrl))
        self.last_ctrl = t
        # nothing has corrected the horizontal speed lately (above the
        # walls, wall hidden): let the IMU-only estimate ease back to zero
        # instead of letting its drift steer the drone
        if self.use_ring_velocity and t - self.t_vcorr > 0.5 and \
                self.state not in ('CLIMB', 'DESCEND') and \
                not self.leg_flag('imu_only'):
            self.v[:2] *= max(0.0, 1.0 - dt / 1.5)
        # (logging only) how old is each sensor's latest data?
        ages = {'ring': t - self.scan['t'],
                'height': t - self.h_seen if self.h_seen else 0.0,
                'imu': t - self.t_imu if self.t_imu else 0.0}
        for k, age in ages.items():
            if age > 0.15 and not self.stale_now.get(k):
                self.stalls[k] += 1
            self.stale_now[k] = age > 0.15
            self.stall_max[k] = max(self.stall_max[k], age)
        yaw = math.atan2(self.R[1, 0], self.R[0, 0])
        roll = math.atan2(self.R[2, 1], self.R[2, 2])
        pitch = -math.asin(max(-1.0, min(1.0, self.R[2, 0])))
        sc = self.scan
        dL, wa = sc['dL'], sc['wall_ang']
        fwd_w = np.array([math.cos(yaw), math.sin(yaw)])
        left_w = np.array([-math.sin(yaw), math.cos(yaw)])
        v_fwd, v_left = float(fwd_w @ self.v[:2]), float(left_w @ self.v[:2])

        leg = MISSION[self.leg] if 0 <= self.leg < len(MISSION) else {}
        direction = leg.get('dir', 0)
        travel = sc['front'] if direction >= 0 else sc['back']
        near, wall_ahead, _ = travel
        v_along = direction * v_fwd if direction else 0.0
        # wall in the leg-heading direction (e.g. the west wall on a leg that
        # faces west) - with the left wall this is our position in a corner
        self.d_front = math.inf
        if self.ring_pts is not None and self.leg_heading is not None:
            ang, r = self.ring_pts
            self.d_front = wall_line(ang, r, wrap(self.leg_heading - yaw))[0]
        if self.state == 'FOLLOW':
            self.s_leg += max(0.0, v_along) * dt

        # ------------------------------------------------ state machine
        vz_ref = 0.0
        if self.state == 'INIT':
            # the arena walls run along the compass axes: every leg flies an
            # exact multiple of 90 deg (IMU heading), the wall only trims it
            self.leg_heading = round(yaw / (math.pi / 2)) * (math.pi / 2)
            self.h_start, self.yaw_ref = self.h, self.leg_heading
            self.set_state('TAKEOFF', t)
        elif self.state == 'TAKEOFF':
            k = min(1.0, (t - self.t_state) / 2.0)
            self.h_ref = self.h_start + k * (self.alt - self.h_start)
            if k >= 1.0 and abs(self.h - self.alt) < 0.06:
                self.t_unsteady = t
                self.integ[2] = 0.0
                self.set_state('STEADY', t)
        elif self.state == 'STEADY':
            # hover in place by the wall before setting off: height on
            # target and (nearly) still for 1 s, at most 4 s (leaving while
            # still rising sometimes swung the drone into the west wall)
            self.h_ref = self.alt
            if abs(self.h - self.alt) > 0.03 or \
                    np.linalg.norm(self.v[:2]) > 0.05 or abs(self.v[2]) > 0.05:
                self.t_unsteady = t
            if t - self.t_unsteady > 1.0 or t - self.t_state > 4.0:
                self.next_leg(t)
        elif self.state == 'FOLLOW':
            self.h_ref = self.alt
            trim = 0.0                              # stay parallel
            if wa is not None and abs(wa) < math.radians(20) and \
                    t - self.t_state > 1.5 and \
                    leg['until'] != 'touch':        # corner is behind us
                trim = max(-math.radians(5), min(math.radians(5), wrap(
                    yaw + 0.5 * wa - self.leg_heading)))
            self.yaw_ref = wrap(self.leg_heading + trim)
            until = leg['until']
            # (or pressed into the corner: then the wall line ahead is lost -
            # 'inf' - and the leg never ended; trees seen ahead don't count,
            # the real wall is still measured behind them)
            done = (wall_ahead < self.wall_dist + 0.2 or
                    (near < 0.3 and not math.isfinite(wall_ahead))
                    if until == 'wall' else
                    (self.d_front >= leg['fwall'] or     # (or flown too far)
                     (direction and self.s_leg + self.s_zone >=
                      leg['fwall'] + 0.4 and 'zones' in leg))
                    if until == 'fwall' else
                    self.s_leg >= leg['dist'])
            if until == 'touch':
                # The tube's east end leans back: contact tips the drone up
                # it (seen 19-20 deg) and can lift the ring over the tunnel,
                # so close range, a stop, a tilt or a turn all count (in
                # flight the tilt stays ~2 deg)
                self.in_contact = near < 0.25
                self.creep = [c for c in self.creep if t - c[0] < 0.8] + \
                    [(t, self.s_leg)]
                stalled = len(self.creep) > 10 and \
                    self.creep[-1][0] - self.creep[0][0] > 0.65 and \
                    self.creep[-1][1] - self.creep[0][1] < 0.015
                tilt = math.hypot(roll, pitch)
                if near < 0.26 or near < 0.33 and stalled or near < 0.6 and (
                        tilt > math.radians(7) or
                        abs(wrap(self.leg_heading - yaw)) > math.radians(6)):
                    self.get_logger().info(f'*** TUNNEL TOUCHED (ahead '
                                           f'{near:.2f} m, tilt '
                                           f'{math.degrees(tilt):.0f})')
                    self.touched = True
                    self.in_contact = False
                    if self.tunnel_end == 'drop':
                        self.release()       # the timer stops on LANDED
                        self.set_state('LANDED', t)
                        return
                elif done:
                    self.get_logger().info('no touch')
                done = done or self.touched
            if leg.get('board') in self.confirmed_ids:    # read: no need to
                done = True                               # go further
            if done:
                if leg['turn']:
                    self.leg_heading = wrap(self.leg_heading +
                                            math.radians(leg['turn']))
                    self.yaw_ref = self.leg_heading
                    self.set_state('TURN', t)
                else:
                    self.next_leg(t)
        elif self.state == 'TURN':
            if abs(wrap(self.yaw_ref - yaw)) < math.radians(6) and \
                    abs(self.w[2]) < 0.2:
                self.next_leg(t)
        # the first part may have started a new leg: use the current one
        leg = MISSION[self.leg] if 0 <= self.leg < len(MISSION) else {}
        if self.state in ('LOOK', 'LOOK_HOLD') and 'aim' in leg and \
                math.isfinite(self.d_front) and self.d_wall_est is not None:
            # keep the camera on the board, from where we are relative to
            # the two walls (board position known relative to them)
            to_front = self.d_front - leg['aim'][0]
            to_left = self.d_wall_est - leg['aim'][1]
            world = self.leg_heading + math.atan2(to_left, to_front)
            self.yaw_ref = wrap(world - math.radians(leg.get('cam', -90)))
        if self.state in ('LOOK', 'LOOK_HOLD') and \
                leg.get('board') in self.confirmed_ids:   # read: move on
            self.yaw_ref = self.leg_heading
            self.set_state('LOOK_BACK', t)
        if self.state == 'LOOK':
            self.h_ref = self.ramp(self.h_ref, leg.get('alt', self.alt), dt)
            if abs(wrap(self.yaw_ref - yaw)) < math.radians(5) and \
                    abs(self.w[2]) < 0.2 and \
                    abs(self.h - leg.get('alt', self.alt)) < 0.08:
                self.set_state('LOOK_HOLD', t)
        elif self.state == 'LOOK_HOLD':
            if t - self.t_state > leg['hold']:
                self.yaw_ref = self.leg_heading
                self.set_state('LOOK_BACK', t)
        elif self.state == 'LOOK_BACK':
            self.h_ref = self.ramp(self.h_ref, self.alt, dt)
            wall_seen = self.d_wall_est is not None and t - self.t_wall < 0.5
            if abs(wrap(self.yaw_ref - yaw)) < math.radians(6) and \
                    abs(self.h - self.alt) < 0.08 and \
                    (wall_seen or t - self.t_state > 4.0):
                self.next_leg(t)
        elif self.state == 'CLIMB':
            k, dk = smooth((t - self.t_state) / 4.0)
            self.h_ref = self.alt + k * (leg['climb'] - self.alt)
            vz_ref = dk / 4.0 * (leg['climb'] - self.alt)
            if t - self.t_state > 4.0 + leg['hold'] or (
                    k >= 1.0 and leg.get('board') in self.confirmed_ids):
                if self.leg + 1 >= len(MISSION) or \
                        t - self.t0 > TUNNEL_LATEST:
                    self.leg = len(MISSION) - 1
                    self.next_leg(t)      # route done: stay up here
                else:
                    self.set_state('DESCEND', t)
        elif self.state == 'DESCEND':
            k, dk = smooth((t - self.t_state) / 5.0)
            self.h_ref = leg['climb'] + k * (self.alt - leg['climb'])
            vz_ref = dk / 5.0 * (self.alt - leg['climb'])
            if k >= 1.0 and abs(self.h - self.alt) < 0.08:
                self.next_leg(t)
        if self.t0 is not None and t - self.t0 > self.max_time and \
                self.state not in ('HOVER', 'ABORTED', 'LANDED'):
            self.get_logger().info('time limit')
            self.set_state('HOVER', t)

        # the state machine may have started a new leg: refresh (after the
        # last leg: a goto leg keeps its place)
        leg = MISSION[self.leg] if 0 <= self.leg < len(MISSION) else \
            MISSION[-1] if self.state == 'HOVER' and \
            'goto' in MISSION[-1] and self.went else {}
        direction = leg.get('dir', 0)
        near, wall_ahead, _ = sc['front'] if direction >= 0 else sc['back']

        # ------------------------------------------------ desired accel
        follow = self.state == 'FOLLOW'
        v_ref = 0.0
        if follow:
            v_ref = self.speed
            if leg['until'] == 'wall':               # slow down for the wall
                v_ref *= min(1.0, max(0.15, (wall_ahead - self.wall_dist -
                                             0.15) / 0.8))
            elif leg['until'] == 'touch' and near < 0.8:
                v_ref = 0.12                         # creep up to it
        # The wall is always LEFT OF THE LEG HEADING (a fixed compass
        # direction), whichever way the drone is turned (looks, turns). So
        # measure it in that direction and push along it - the drone keeps
        # its place by the wall while it rotates to look at a board.
        heading = self.leg_heading if self.leg_heading is not None else yaw
        fwd_leg = np.array([math.cos(heading), math.sin(heading)])
        left_leg = np.array([-math.sin(heading), math.cos(heading)])
        v_fwd = float(fwd_leg @ self.v[:2])
        v_left = float(left_leg @ self.v[:2])
        d_line, d_near = math.inf, math.inf
        if self.ring_pts is not None:
            ang, r = self.ring_pts
            bearing = wrap(heading + math.pi / 2 - yaw)   # wall, body frame
            d_line, d_near = wall_line(ang, r, bearing)
        # trust a seen wall; if it is hidden (trees in front of it) carry
        # the last distance forward with our own sideways speed for a while
        if math.isfinite(d_line):
            self.d_wall_est, self.t_wall = d_line, t
        elif self.d_wall_est is not None and t - self.t_wall < 3.0:
            self.d_wall_est -= v_left * dt
        else:
            self.d_wall_est = None
        d_wall = self.d_wall_est if self.d_wall_est is not None else math.inf
        # trees are ignored; hard-coded wall distances where one is close
        target = leg.get('wall', self.wall_dist)
        for until, dist in leg.get('zones', ()):
            if self.s_leg + self.s_zone < until:
                target = dist
                break
        wall_ok = self.state in ('TAKEOFF', 'STEADY', 'FOLLOW', 'TURN',
                                 'HOVER', 'LOOK',
                                 'LOOK_HOLD', 'LOOK_BACK') and \
            math.isfinite(d_wall)
        e_left = (min(d_wall, target + 0.6) - target) if wall_ok else 0.0
        e_up = self.h_ref - self.h
        self.integ += dt * np.array([
            direction * v_ref - v_fwd, 0.8 * e_left,
            # (not during take-off: the height reads 0 until ~5 cm up while
            # the target already rises, and the wound-up integral then held
            # the drone ~8-10 cm high - its ring saw over the 0.5 m walls)
            0.0 if self.state in ('CLIMB', 'DESCEND', 'TAKEOFF') else e_up])
        self.integ = np.clip(self.integ, -2.5, 2.5)
        if not wall_ok:
            self.integ[1] *= 0.98
        # gains chosen with a model of the world's wind (4.7 s gusts, 10 s
        # swings of direction) together with the wind compensation below
        a_fwd = 4.0 * (direction * v_ref - v_fwd) + 1.5 * self.integ[0]
        if self.state in ('LOOK', 'LOOK_HOLD', 'LOOK_BACK') and \
                self.look_ref is not None and self.d_front < 7:
            a_fwd += 5.0 * max(-0.4, min(0.4, self.d_front - self.look_ref))
        a_left = 8.0 * e_left - 6.0 * v_left + 3.0 * self.integ[1]
        if d_near < 0.32:          # anything on the wall side about to touch
            a_left -= 12.0 * (0.32 - d_near)
        # PD only: the hover thrust is fed forward exactly (MASS, G) and the
        # wind is horizontal, so there is no steady vertical error to
        # integrate away - an integral only wound up (take-off: ~8-10 cm high)
        a_up = 6.0 * e_up + 4.0 * (vz_ref - self.v[2])
        a_xy = a_fwd * fwd_leg + a_left * left_leg - \
            np.clip(self.wind, -2.0, 2.0)
        if 'goto' in leg and self.state in GOTO_STATES:
            low = self.state in ('GOTO', 'TOUCH', 'TOUCH_HOLD')
            self.h_ref = self.ramp(self.h_ref, leg.get('alt', self.alt)
                                   if low else self.alt, dt, 0.1)
            tilt = math.hypot(roll, pitch)
            a_xy = self.goto_control(leg, yaw, t, tilt) - \
                np.clip(self.wind, -2.0, 2.0)
        n = np.linalg.norm(a_xy)
        if n > 7.0:
            a_xy *= 7.0 / n
        F = MASS * np.array([a_xy[0], a_xy[1],
                             G + max(-6.0, min(12.0, a_up))])

        # ------------------------------------------------ attitude torques
        tau_body = np.array([
            -0.6 * roll - 0.12 * self.w[0],
            -0.6 * pitch - 0.12 * self.w[1],
            0.4 * wrap(self.yaw_ref - yaw) - 0.15 * self.w[2]])
        if max(abs(roll), abs(pitch)) > math.radians(35) and \
                self.state not in ('ABORTED', 'LANDED'):
            self.get_logger().error(
                f'tilted {math.degrees(roll):.0f}/{math.degrees(pitch):.0f} '
                'deg - cutting all forces')
            self.release()
            self.set_state('ABORTED', t)
        if self.state in ('ABORTED', 'LANDED'):
            if int(t * 2) != int((t - dt) * 2):      # keep reporting it
                self.pub_status.publish(String(data=json.dumps(dict(
                    t=round(t - self.t0, 1) if self.t0 else 0.0,
                    state=self.state, leg=self.leg + 1, legs=len(MISSION),
                    leg_name=self.state.lower(), h=round(self.h, 2),
                    wall=None,
                    s_leg=0.0))))
            return
        self.apply(np.concatenate([F, self.R @ tau_body]), t)

        if int(t * 5) != int((t - dt) * 5):          # 5 Hz log + status
            self.pub_status.publish(String(data=json.dumps(dict(
                t=round(t - self.t0, 1) if self.t0 else 0.0,
                state=self.state, leg=self.leg + 1, legs=len(MISSION),
                leg_name=leg.get('name', ''), h=round(self.h, 2),
                wall=round(dL, 2) if math.isfinite(dL) else None,
                s_leg=round(self.s_leg, 1)))))
            self.logw.writerow([
                f'{t:.2f}', self.state, self.leg, f'{self.s_leg:.2f}',
                f'{self.h:.3f}', f'{dL:.3f}', f'{near:.2f}',
                f'{wall_ahead:.2f}', f'{math.degrees(yaw):.1f}',
                f'{v_along:.2f}', f'{v_left:.2f}', f'{self.v[2]:.2f}',
                *(f'{x:.2f}' for x in self.gt),
                *((f'{self.ring_in("E", yaw)[0]:.2f}',
                   f'{self.ring_in("S", yaw)[0]:.2f}',
                   f'{self.ring_in("N", yaw)[1]:.2f}')
                  if self.state in GOTO_STATES else ())])
            self.log.flush()

    def leg_flag(self, key):
        """Flag of the current leg (False when there is none)."""
        return 0 <= self.leg < len(MISSION) and \
            bool(MISSION[self.leg].get(key, False))

    def next_leg(self, t):
        if self.leg_flag('quiet'):
            self.last_clear = t              # next clear 5 s in, well up
        self.leg += 1
        self.d_wall_est = None
        self.s_leg = 0.0
        self.s_zone = self.d_front if getattr(self, 'd_front', 9) < 1.5 \
            else 0.5
        self.integ[0] = 0.0
        if self.leg >= len(MISSION):
            self.set_state('HOVER', t)
            return
        leg = MISSION[self.leg]
        self.get_logger().info(f'leg {self.leg + 1}/{len(MISSION)}: '
                               f'{leg["name"]}')
        if leg.get('board') in self.confirmed_ids:
            self.get_logger().info(f'  skipped - clue {leg["board"]} '
                                   'already confirmed')
            self.next_leg(t)
            return
        if 'heading' in leg:                 # face this way from now on
            self.leg_heading = math.radians(leg['heading'])
            self.yaw_ref = self.leg_heading
        if 'goto' in leg:
            if leg.get('quiet'):
                self.last_clear = -1e9       # clear now, then none in it
            self.set_state('GOTO', t)
            return
        if 'look' in leg:
            self.yaw_ref = wrap(self.leg_heading + math.radians(leg['look']))
            self.look_ref = leg.get('hold_front') or (   # hold this distance
                max(0.5, self.d_front) if self.d_front < 7 else None)
            self.set_state('LOOK', t)
            return
        self.set_state('CLIMB' if 'climb' in leg else 'FOLLOW', t)

    def ring_in(self, compass, yaw):
        """(wall distance, nearest range +-25 deg) in a compass direction."""
        if self.ring_pts is None:
            return math.inf, math.inf
        ang, r = self.ring_pts
        bearing = wrap(COMPASS[compass] - yaw)
        off = np.abs(np.arctan2(np.sin(ang - bearing), np.cos(ang - bearing)))
        s = np.isfinite(r) & (r > 0.05) & (off < math.radians(25))
        return (wall_line(ang, r, bearing)[0],
                float(r[s].min()) if s.any() else math.inf)

    def goto_control(self, leg, yaw, t, tilt):
        """Horizontal accel (without wind) in GOTO_STATES."""
        touch, elapsed = leg.get('touch'), t - self.t_state
        opposite = {'N': 'S', 'S': 'N', 'E': 'W', 'W': 'E'}.get(touch)
        touching = self.state in ('TOUCH', 'TOUCH_HOLD')
        v_ref, ok, d_opp = np.zeros(2), True, math.inf
        places = leg['goto']
        if self.state in ('BACKOFF', 'HOVER'):
            places = leg.get('home', places)
        for c, target in places.items():
            u = np.array([math.cos(COMPASS[c]), math.sin(COMPASS[c])])
            d = self.ring_in(c, yaw)[0]
            if c == opposite:
                d_opp = d
                if touching:              # let go of it while touching
                    continue
            if math.isfinite(d):
                v_ref += 1.2 * max(-0.15, min(0.15, d - target)) * u
            ok = ok and abs(d - target) < 0.06
        if not (ok and np.linalg.norm(self.v[:2]) < 0.1):
            self.t_unsettled = t
        settled = t - self.t_unsettled > 1.0
        if touch is None:
            # a turning step only needs the turn: done once facing the
            # new way (holding still too took the full 15 s with noise)
            turned = 'heading' in leg and elapsed > 1.5 and \
                abs(wrap(self.leg_heading - yaw)) < math.radians(4) and \
                abs(self.w[2]) < 0.2
            if self.state == 'GOTO' and (settled or turned or elapsed > 15):
                self.next_leg(t)
            return 5.0 * (v_ref - self.v[:2])
        self.went = True
        u_t = np.array([math.cos(COMPASS[touch]), math.sin(COMPASS[touch])])
        near = self.ring_in(touch, yaw)[1]
        self.in_contact = self.state in ('TOUCH', 'TOUCH_HOLD') and \
            near < 0.25
        if self.state == 'GOTO':
            if settled:
                self.creep = []
                self.set_state('TOUCH', t)
            elif elapsed > 25:
                self.get_logger().info('tunnel spot not reached - giving up')
                self.next_leg(t)
        elif self.state == 'TOUCH':
            v_ref += 0.10 * u_t
            if math.isfinite(d_opp):
                self.creep = [c for c in self.creep if t - c[0] < 0.8] + \
                    [(t, d_opp)]
            stalled = len(self.creep) > 10 and \
                self.creep[-1][0] - self.creep[0][0] > 0.65 and \
                max(c[1] for c in self.creep) - self.creep[0][1] < 0.015
            # (the bricks turn or tilt us: leave before the walls are lost)
            turned = abs(wrap(self.yaw_ref - yaw)) > math.radians(4)
            if (near < 0.25 and stalled) or near < 0.32 and (
                    turned or tilt > math.radians(5)):
                self.get_logger().info(f'*** TUNNEL TOUCHED (ring {near:.2f} '
                                       f'm, {d_opp:.2f} m from the wall)')
                self.touched = True
                self.set_state('TOUCH_HOLD', t)
            elif elapsed > 14 or (math.isfinite(d_opp) and
                                  d_opp > leg['goto'][opposite] + 0.5):
                self.get_logger().info('no touch')
                self.set_state('BACKOFF', t)
        elif self.state == 'TOUCH_HOLD':
            v_ref += 0.06 * u_t                      # lean on it gently
            if elapsed > 0.3 or tilt > math.radians(8):
                self.set_state('BACKOFF', t)
        elif self.state == 'BACKOFF':
            if elapsed < 1.2 and not d_opp < leg['home'][opposite] + 0.1:
                v_ref -= v_ref @ u_t * u_t + 0.25 * u_t
            if elapsed > 2.5:
                if self.touched or self.retried:
                    self.next_leg(t)
                else:
                    self.retried = True
                    self.set_state('GOTO', t)
        return 5.0 * (v_ref - self.v[:2])

    @staticmethod
    def ramp(x, target, dt, rate=0.3):
        """Move x towards target at most `rate` per second."""
        return x + max(-rate * dt, min(rate * dt, target - x))

    def set_state(self, s, t):
        if self.t0 is None:
            self.t0 = t
        self.get_logger().info(f'{t - self.t0:6.1f}s  {self.state} -> {s}')
        self.state, self.t_state = s, t

    def apply(self, wrench, t):
        """Gazebo stacks persistent wrenches: send the change, and clear
        every few seconds so the list of stacked wrenches stays short."""
        if not np.all(np.isfinite(wrench)):
            self.get_logger().error(f'non-finite wrench {wrench} - releasing')
            self.release()
            self.set_state('HOVER', t)
            return
        if self.clear_wait:              # check_thrust sends it again
            self.cleared = wrench.copy()
            return
        # (the drone drops a little during a clear: not while touching)
        # every 5 s everywhere: each wrench sent stacks up in Gazebo, and
        # 20 s of them slowed it to ~0.45 near the tunnel ('quiet' steps:
        # cleared as they start, then not until they end)
        wait = 30.0 if self.state == 'GOTO' and self.leg_flag('quiet') \
            else 5.0
        if t - self.last_clear > wait:
            self.pub_clear.publish(Entity(name=LINK, type=Entity.LINK))
            self.cleared, self.before = wrench.copy(), self.applied.copy()
            self.applied[:] = 0
            self.last_clear = t
            self.clear_wait = True
            return
        self.send(wrench)

    def send(self, wrench):
        d = wrench - self.applied
        msg = EntityWrench()
        msg.entity = Entity(name=LINK, type=Entity.LINK)
        (msg.wrench.force.x, msg.wrench.force.y, msg.wrench.force.z,
         msg.wrench.torque.x, msg.wrench.torque.y, msg.wrench.torque.z) = \
            (float(x) for x in d)
        self.pub.publish(msg)
        self.applied = wrench.copy()
        self.clear_wait = False

    def release(self):
        """Clear every force on the drone (it falls - but never flies off)."""
        for _ in range(5):
            self.pub_clear.publish(Entity(name=LINK, type=Entity.LINK))
            time.sleep(0.02)
        self.applied[:] = 0
        self.clear_wait = False

    # ============================================================ boards
    def on_image(self, m):
        if not self.read_boards or self.state in ('INIT', 'TAKEOFF'):
            return
        img = self.bridge.imgmsg_to_cv2(m, 'bgr8')
        self.frames_read += 1
        boards = R.read_frame(img, only_readable=False)
        if self.show:
            vis = R.debug_view(img, boards)
            for b in boards:
                if b.readable:
                    x, y, w, h = b.box
                    cv2.putText(vis, self.clf.read(b, min_conf=0.6),
                                (x, y + h + 28), cv2.FONT_HERSHEY_SIMPLEX,
                                1.0, (0, 255, 0), 2)
            self.vis = vis
        for b in boards:
            if not b.readable:
                continue
            text = self.clf.read(b, min_conf=0.6)
            if not text or '?' in text or b.clue_id in self.confirmed:
                continue
            self.votes[b.clue_id][text] += 1
            best, n = self.votes[b.clue_id].most_common(1)[0]
            if n >= 3:
                self.confirmed[b.clue_id] = best
                t = self.now() - (self.t0 or self.now())
                leg = MISSION[self.leg]['name'] if 0 <= self.leg < len(
                    MISSION) else self.state
                self.get_logger().info(
                    f'*** clue {b.clue_id} {R.CLUE_TYPES[b.clue_id - 1]} = '
                    f'{best}  (t={t:.1f}s, {leg}, votes '
                    f'{dict(self.votes[b.clue_id])})')
                cv2.imwrite(str(self.out / 'confirmed' /
                                f'clue{b.clue_id}_{best}.jpg'),
                            R.debug_view(img, [b]))

    # ============================================================ view
    def render(self):
        """Camera (boards boxed) + status bar + top-down depth ring."""
        cam = self.vis
        if cam is None:
            cam = np.zeros((720, 960, 3), np.uint8)
            cv2.putText(cam, 'waiting for camera / takeoff', (240, 360),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (200, 200, 200), 2)
        cam = cv2.resize(cam, (960, 720))
        # depth ring, body frame: forward = up, left = left
        ring = np.full((720, 320, 3), 30, np.uint8)
        cx, cy, s = 160, 400, 60.0                    # 60 px per metre
        for rad in (0.5, 1, 2):
            cv2.circle(ring, (cx, cy), int(rad * s), (70, 70, 70), 1)
        if self.ring_pts is not None:
            ang, r = self.ring_pts
            ok = np.isfinite(r) & (r < 5)
            px = (cx - r[ok] * np.sin(ang[ok]) * s).astype(int)
            py = (cy - r[ok] * np.cos(ang[ok]) * s).astype(int)
            for x, y in zip(px, py):
                cv2.circle(ring, (x, y), 2, (0, 200, 255), -1)
        cv2.rectangle(ring, (cx - 9, cy - 9), (cx + 9, cy + 9),
                      (255, 255, 255), 2)
        cv2.arrowedLine(ring, (cx, cy), (cx, cy - 30), (255, 255, 255), 2)
        cv2.arrowedLine(ring, (cx, cy), (cx + 30, cy), (0, 255, 0), 2)
        cv2.putText(ring, 'depth ring (top view)', (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        cv2.putText(ring, 'white = heading', (8, 44),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        cv2.putText(ring, 'green = camera', (8, 62),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
        # status
        leg = MISSION[self.leg]['name'] if 0 <= self.leg < len(MISSION) \
            else self.state
        t = self.now() - self.t0 if self.t0 else 0.0
        sc = self.scan or {}
        lines = [
            f't {t:5.1f}s  {self.state}  leg {self.leg + 1}/{len(MISSION)}: '
            f'{leg}',
            f'height {self.h if self.h is not None else 0:.2f} m   wall '
            f'{sc.get("dL", math.nan):.2f} m   distance on leg '
            f'{self.s_leg:.1f} m',
            'confirmed: ' + ('  '.join(
                f'{c}:{v}' for c, v in sorted(self.confirmed.items()))
                or '-')]
        bar = np.full((90, 1280, 3), 20, np.uint8)
        for i, line in enumerate(lines):
            cv2.putText(bar, line, (10, 26 + 28 * i),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        out = np.vstack([np.hstack([cam, ring]), bar])
        if getattr(self, 'shown', False) and cv2.getWindowProperty(
                'drone view', cv2.WND_PROP_VISIBLE) < 1:
            self.show = False             # window closed by the user
            cv2.destroyAllWindows()
            return
        cv2.imshow('drone view', out)
        cv2.waitKey(1)
        self.shown = True

    # ============================================================ logging
    def poll_ground_truth(self):
        """Evaluation only: where Gazebo says the drone is (not used to fly)."""
        while rclpy.ok():
            try:
                out = subprocess.run(['gz', 'model', '-m', 'drone', '-p'],
                                     capture_output=True, text=True,
                                     timeout=5).stdout
                rows = re.findall(r'\[([-\d.e ]+)\]', out)
                if len(rows) >= 2:
                    self.gt = tuple(float(v) for v in rows[-2].split())
            except Exception:
                pass
            time.sleep(self.gt_period)

    def finish(self):
        truth = {}
        if not self.competition:      # evaluation only
            from controller_pkg.data_collection.common import load_clues
            try:
                truth = load_clues()
            except Exception:
                pass
        t = self.now() - (self.t0 or self.now())
        lines = [f'flight time {t:.0f}s (sim), legs done: '
                 f'{min(self.leg, len(MISSION))}/{len(MISSION)}, '
                 f'force resends: {self.resends}, stalls >0.15 s: '
                 + ', '.join(f'{k} {self.stalls[k]}x (max '
                             f'{self.stall_max[k]:.2f} s)' for k in self.stalls)
                 + ', '
                 f'tunnel touched: {"YES" if self.touched else "no"}, '
                 f'frames read: {self.frames_read}']
        for cid in range(1, 9) if self.read_boards else ():
            got = self.confirmed.get(cid, '')
            full = truth.get(cid, ('', ''))[1]
            want = full.replace(' ', '')          # what the tracker checks
            visible = full[:11].replace(' ', '')  # 12th char is off the board
            mark = ('OK' if got and got == want else
                    'CUT OFF (12th char not on the board)' if got and
                    got == visible else 'WRONG' if got else '-')
            if not truth:             # competition: nothing to compare with
                want, mark = '', ''
            lines.append(f'  clue {cid} {R.CLUE_TYPES[cid - 1]:<7} read '
                         f'{got or "(none)":<12} truth {want:<12} {mark}')
        s = '\n'.join(lines)
        (self.out / 'summary.txt').write_text(s + '\n')
        print(s, flush=True)


def main():
    # handle Ctrl+C ourselves so the drone's forces are always released
    rclpy.init(signal_handler_options=rclpy.signals.SignalHandlerOptions.NO)
    # Ctrl+C and `kill` both end the run cleanly (also when started in
    # the background, where Ctrl+C would otherwise be ignored)
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    node = WallFlyer()
    ex = MultiThreadedExecutor(num_threads=3)
    ex.add_node(node)
    done = False
    try:
        # keeps hovering after the route is finished, until Ctrl+C
        while rclpy.ok():
            ex.spin_once(timeout_sec=0.05)
            if node.show:
                node.render()
            if not done and node.state in ('HOVER', 'ABORTED', 'LANDED') \
                    and \
                    node.now() - node.t_state > 3:
                node.finish()
                done = True
                node.get_logger().info('route finished - hovering, Ctrl+C '
                                       'to stop')
    except KeyboardInterrupt:
        pass
    finally:
        node.release()                   # never leave a force applied
        cv2.destroyAllWindows()
        if not done:
            node.finish()
        node.log.close()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
