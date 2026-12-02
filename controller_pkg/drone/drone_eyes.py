"""The drone's eyes: read clue boards and show what the drone sees.

    ros2 run controller_pkg drone_eyes                 # next to wall_flyer

Runs in its own process so that reading boards (CNN on 1920x1440 frames)
and drawing the window can never slow the flight controller down.

  * every camera frame (the newest one; older ones are skipped if reading
    falls behind): competition reader + CNN, vote per clue id, a clue is
    confirmed when the same text is read 3 times
  * window: camera with boards boxed and read, a top-down plot of the depth
    ring, and the flyer's status (/drone/status). Closing the window just
    hides it - reading carries on. Ctrl+C stops it.
  * /score_tracker: start message (location 0) after 1 s, every confirmed
    clue once, stop message (-1) on exit. -p team:=... -p password:=...
    (max 8 characters each), -p submit:=false to only read.
  * on exit: summary (read vs. the sim's clues, for evaluation) and the
    confirmed frames in ~/cnn_trainer/drone_flights/<time>_eyes/
"""
import json
import math
import signal
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import rclpy
import rclpy.signals
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String

from controller_pkg import clue_reader as R

VOTES_NEEDED = 3
CAMERAS = {'main': '/drone/camera/image_raw',          # right, narrow, far
           'along': '/drone/camera2/image_raw',        # forward-right
           'close': '/drone/camera3/image_raw'}        # right, wide, down


class DroneEyes(Node):

    def __init__(self):
        super().__init__('drone_eyes')
        self.show = self.declare_parameter('show', True).value
        # /score_tracker: max 8 characters each, no spaces (competition rules)
        self.team = self.declare_parameter('team', 'team16').value
        self.password = self.declare_parameter('password', 'PASS').value
        self.submit = self.declare_parameter('submit', True).value
        # competition: don't read the sim's clue file for the summary
        self.competition = self.declare_parameter('competition', False).value
        self.stopped = False
        self.out = Path.home() / 'cnn_trainer' / 'drone_flights' / \
            time.strftime('%Y%m%d_%H%M%S_eyes')
        (self.out / 'confirmed').mkdir(parents=True)
        self.bridge = CvBridge()
        self.clf = R.CharClassifier()
        self.votes = defaultdict(Counter)
        self.confirmed = {}
        self.frames = 0
        self.seen = Counter()            # frames each clue id was detected in
        self.seen_readable = Counter()   # ... and passed the readability check
        self.latest = {}                 # newest msg per camera
        self.lock = threading.Lock()
        self.vis = {}
        self.ring = {}
        self.status = {}
        self.t_start = time.time()

        for cam, topic in CAMERAS.items():
            self.create_subscription(
                Image, topic, lambda m, cam=cam: self.on_image(m, cam), 1)
        for i, d in enumerate(('front', 'left', 'back', 'right')):
            self.create_subscription(
                Image, f'/drone/depth_{d}',
                lambda m, d=d, yaw=i * math.pi / 2: self.on_depth(m, d, yaw),
                1)
        self.create_subscription(String, '/drone/status', self.on_status, 5)
        self.pub = self.create_publisher(String, '/drone/clues', 10)
        self.score = self.create_publisher(String, '/score_tracker', 10)
        self.started = False
        self.start_waits = self.linked = 0
        self.create_timer(1.0, self.start_timer)    # wait 1 s (notes 3.4.3)
        threading.Thread(target=self.reader_loop, daemon=True).start()

    # ------------------------------------------------------------ scoring
    def send(self, location, text):
        msg = f'{self.team},{self.password},{location},{text}'
        self.score.publish(String(data=msg))
        self.get_logger().info(f'/score_tracker <- {msg}')

    def start_timer(self):
        if not self.submit or self.started:
            return
        # a message sent before the score tracker is connected is lost:
        # wait until it has been connected for a second (at most 10 s)
        self.start_waits += 1
        if self.score.get_subscription_count() == 0:
            self.linked = 0
            if self.start_waits < 10:
                return
            self.get_logger().error('no score tracker connected')
        else:
            self.linked += 1
            if self.linked < 2:
                return
        self.send(0, 'NA')                       # registers + starts timer
        self.started = True

    def stop_timer(self):
        if self.submit and self.started and not self.stopped:
            self.send(-1, 'NA')
            self.stopped = True
            time.sleep(0.3)                      # let it go out

    # ------------------------------------------------------------ inputs
    def on_image(self, m, cam):
        with self.lock:
            self.latest[cam] = m

    def on_status(self, m):
        self.status = json.loads(m.data)
        # route finished (or aborted): stop the score-tracker timer now
        if self.status.get('state') in ('HOVER', 'ABORTED', 'LANDED'):
            self.stop_timer()

    def on_depth(self, m, d, yaw):
        row = np.frombuffer(bytes(m.data), dtype='<f4').reshape(
            m.height, m.width)[m.height // 2].astype(float)
        w = m.width
        theta = np.arctan(((w / 2) - (np.arange(w) + 0.5)) / (w / 2))
        self.ring[d] = (yaw + theta, row / np.cos(theta) + 0.06)

    # ------------------------------------------------------------ reading
    def reader_loop(self):
        order = list(CAMERAS)
        i = 0
        while rclpy.ok():
            # newest frame of the next camera that has one (round robin)
            m = None
            with self.lock:
                for k in range(len(order)):
                    cam = order[(i + k) % len(order)]
                    if cam in self.latest:
                        m = self.latest.pop(cam)
                        i = (i + k + 1) % len(order)
                        break
            if m is None:
                time.sleep(0.01)
                continue
            img = self.bridge.imgmsg_to_cv2(m, 'bgr8')
            self.frames += 1
            boards = R.read_frame(img, only_readable=False)
            texts = {}
            for b in boards:
                if not b.readable:
                    continue
                self.seen_readable[b.clue_id] += 1
                text = self.clf.read(b, min_conf=0.6)
                texts[id(b)] = text
                if not text or '?' in text or b.clue_id in self.confirmed:
                    continue
                self.votes[b.clue_id][text] += 1
                best, n = self.votes[b.clue_id].most_common(1)[0]
                if n >= VOTES_NEEDED:
                    self.confirm(b, best, img, cam)
            if self.show:
                vis = R.debug_view(img, boards)
                for b in boards:
                    if b.readable:
                        x, y, w, h = b.box
                        cv2.putText(vis, texts.get(id(b), ''),
                                    (x, y + h + 30), cv2.FONT_HERSHEY_SIMPLEX,
                                    1.1, (0, 255, 0), 3)
                cv2.putText(vis, cam, (10, 60), cv2.FONT_HERSHEY_SIMPLEX,
                            2.0, (255, 255, 255), 4)
                self.vis[cam] = cv2.resize(vis, (640, 480))

    def confirm(self, b, text, img, cam):
        self.confirmed[b.clue_id] = text
        self.pub.publish(String(data=f'{b.clue_id},{text}'))
        # each clue id is submitted ONCE: the tracker overwrites earlier
        # submissions, so a later misread would cost a correct clue
        if self.submit:
            self.send(b.clue_id, text)
        st = self.status
        self.get_logger().info(
            f'*** clue {b.clue_id} {R.CLUE_TYPES[b.clue_id - 1]} = {text}  '
            f'(t={st.get("t", "?")}s, {st.get("leg_name", "")}, {cam} '
            f'camera, votes '
            f'{dict(self.votes[b.clue_id])})')
        cv2.imwrite(str(self.out / 'confirmed' / f'clue{b.clue_id}_{text}.jpg'),
                    R.debug_view(img, [b]))

    # ------------------------------------------------------------ view
    def render(self):
        tiles = {}
        for cam in CAMERAS:
            v = self.vis.get(cam)
            if v is None:
                v = np.zeros((480, 640, 3), np.uint8)
                cv2.putText(v, f'waiting for {cam} camera', (150, 240),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)
            tiles[cam] = v
        ring = np.full((480, 640, 3), 30, np.uint8)
        cx, cy, s = 320, 270, 70.0                     # 70 px per metre
        for rad in (0.5, 1, 2):
            cv2.circle(ring, (cx, cy), int(rad * s), (70, 70, 70), 1)
        for ang, r in list(self.ring.values()):
            ok = np.isfinite(r) & (r < 5)
            for a, d in zip(ang[ok], r[ok]):
                cv2.circle(ring, (int(cx - d * math.sin(a) * s),
                                  int(cy - d * math.cos(a) * s)),
                           2, (0, 200, 255), -1)
        cv2.rectangle(ring, (cx - 9, cy - 9), (cx + 9, cy + 9),
                      (255, 255, 255), 2)
        cv2.arrowedLine(ring, (cx, cy), (cx, cy - 30), (255, 255, 255), 2)
        cv2.arrowedLine(ring, (cx, cy), (cx + 30, cy), (0, 255, 0), 2)
        for i, (txt, col) in enumerate([
                ('depth ring (top view)', (255, 255, 255)),
                ('white = heading', (255, 255, 255)),
                ('green = camera', (0, 255, 0))]):
            cv2.putText(ring, txt, (8, 22 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, col, 1)
        st = self.status
        wall = st.get('wall')
        lines = [
            f't {st.get("t", 0):5.1f}s  {st.get("state", "-")}  leg '
            f'{st.get("leg", 0)}/{st.get("legs", 0)}: {st.get("leg_name", "")}',
            f'height {st.get("h", 0):.2f} m   wall '
            f'{"-" if wall is None else f"{wall:.2f} m"}   distance on leg '
            f'{st.get("s_leg", 0):.1f} m   frames read {self.frames}',
            'confirmed: ' + ('  '.join(f'{c}:{v}' for c, v in
                                       sorted(self.confirmed.items())) or '-')]
        bar = np.full((90, 1280, 3), 20, np.uint8)
        for i, line in enumerate(lines):
            cv2.putText(bar, line, (10, 26 + 28 * i),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        out = np.vstack([np.hstack([tiles['main'], tiles['along']]),
                         np.hstack([tiles['close'], ring]), bar])
        if getattr(self, 'shown', False) and cv2.getWindowProperty(
                'drone view', cv2.WND_PROP_VISIBLE) < 1:
            self.show = False                  # closed by the user
            cv2.destroyAllWindows()
            return
        cv2.imshow('drone view', out)
        cv2.waitKey(1)
        self.shown = True

    def finish(self):
        truth = {}
        if not self.competition:              # evaluation only
            from controller_pkg.data_collection.common import load_clues
            try:
                truth = load_clues()
            except Exception:
                pass
        lines = [f'frames read: {self.frames} in '
                 f'{time.time() - self.t_start:.0f} s']
        for cid in range(1, 9):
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
                         f'{got or "(none)":<12} truth {want:<12} {mark}'
                         f'   [readable in {self.seen_readable[cid]} frames'
                         + (f', readings {dict(self.votes[cid].most_common(4))}'
                            if not got and self.votes[cid] else '') + ']')
        s = '\n'.join(lines)
        (self.out / 'summary.txt').write_text(s + '\n')
        print(s, flush=True)


def main():
    rclpy.init(signal_handler_options=rclpy.signals.SignalHandlerOptions.NO)
    # Ctrl+C and `kill` both end the run cleanly (also when started in
    # the background, where Ctrl+C would otherwise be ignored)
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    node = DroneEyes()
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.05)
            if node.show:
                node.render()
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        node.stop_timer()
        node.finish()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
