
## Identically copies my teammate's clue detection built for the ground robot
## Reads off one camera instead of three.
import signal
import threading
import time
from collections import Counter, defaultdict

import rclpy
from cv_bridge import CvBridge
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import Image
from std_msgs.msg import String

from controller_pkg import clue_reader as R


class GroundEyes(Node):

    def __init__(self):
        super().__init__('ground_eyes')
        self.rate = float(self.declare_parameter('rate', 5.0).value)
        self.votes_needed = int(self.declare_parameter('votes', 3).value)
        self.min_conf = float(self.declare_parameter('min_conf', 0.6).value)

        self.clf = R.CharClassifier()
        self.bridge = CvBridge()
        self.lock = threading.Lock()
        self.latest = None
        self.votes = defaultdict(Counter)
        self.confirmed = {}
        self.frames = 0

        self.create_subscription(Image, '/camera/image_raw', self.on_image, 1)
        self.pub = self.create_publisher(String, '/ground/clues', 10)
        self.worker = threading.Thread(target=self.reader_loop, daemon=True)
        self.worker.start()
        self.get_logger().info(
            f'Reading clues at <= {self.rate} Hz, {self.votes_needed} votes, '
            f'min_conf {self.min_conf}')

    def on_image(self, msg):
        with self.lock:
            self.latest = msg

    def reader_loop(self):
        period = 1.0 / self.rate
        while rclpy.ok():
            t0 = time.monotonic()
            with self.lock:
                msg, self.latest = self.latest, None
            if msg is None:
                time.sleep(0.02)
                continue
            try:
                self.read(self.bridge.imgmsg_to_cv2(msg, 'bgr8'))
            except Exception as e:  # never let one bad frame kill the reader
                self.get_logger().warn(f'read failed: {e}',
                                       throttle_duration_sec=5.0)
            time.sleep(max(0.0, period - (time.monotonic() - t0)))

    def read(self, img):
        self.frames += 1
        boards = R.read_frame(img, only_readable=False)
        for b in boards:
            if not b.readable:
                continue
            text = self.clf.read(b, min_conf=self.min_conf)
            if not text or '?' in text or b.clue_id in self.confirmed:
                continue
            self.votes[b.clue_id][text] += 1
            best, n = self.votes[b.clue_id].most_common(1)[0]
            if n >= self.votes_needed:
                self.confirmed[b.clue_id] = best
                self.pub.publish(String(data=f'{b.clue_id},{best}'))
                self.get_logger().info(
                    f'*** clue {b.clue_id} {R.CLUE_TYPES[b.clue_id - 1]} = '
                    f'{best}  (votes {dict(self.votes[b.clue_id])})')


def main():
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    node = GroundEyes()
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    try:
        while True:
            executor.spin_once(timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        node.get_logger().info(
            f'{node.frames} frames read, confirmed '
            + ('  '.join(f'{c}:{t}' for c, t in sorted(node.confirmed.items()))
               or 'nothing'))
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
