
import json
import signal
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import Twist
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.signals import SignalHandlerOptions
from rclpy.time import Time
from sensor_msgs.msg import Image
from std_msgs.msg import Bool

from controller_pkg import preprocess as pp
from controller_pkg.obstacles import MotionDetector, red_line_fraction

MODEL_DIR = Path(__file__).resolve().parent / 'model'
MAX_FRAME_AGE = 0.5   # s of sim time; older camera frame = stop
STATS_PERIOD = 5.0    # s of wall time between status log lines
WINDOW = 'driver'


def load_model(path, threads):
    import tensorflow as tf
    try:
        tf.config.threading.set_intra_op_parallelism_threads(threads)
        tf.config.threading.set_inter_op_parallelism_threads(1)
    except RuntimeError:
        pass
    import keras
    return keras.models.load_model(path, compile=False)


class Driver(Node):

    def __init__(self):
        super().__init__('driver', parameter_overrides=[
            Parameter('use_sim_time', Parameter.Type.BOOL, True)])

        def param(name, default):
            return self.declare_parameter(name, default).value

        ## Model properties retrieval?
        model_path = Path(param(
            'model', str(MODEL_DIR / 'lane_model.keras'))).expanduser()
        rate = float(param('rate', 10.0))
        self.smooth_n = max(1, int(param('smooth_n', 1)))
        self.turn_threshold = float(param('turn_threshold', 0.0))
        self.debug = bool(param('debug', False))
        threads = int(param('tf_threads', 2))
        self.paused = bool(param('start_paused', False))

        ## Pedestrian crosswalk handling
        self.crosswalk = bool(param('crosswalk', True))
        self.red_frac = float(param('red_frac', 0.03))
        self.motion_frac = float(param('motion_frac', 0.004))
        self.still_time = float(param('still_time', 0.3))
        self.max_wait = float(param('max_wait', 12.0))
        self.settle_time = 0.5     
        ## s after going during which red is ignored, manually tuned
        self.red_cooldown = 5.0     
                                    

        ## If image crop / pixel ratio different, send a warning since models only work on the trained images
        meta = json.loads(model_path.with_suffix('.json').read_text())
        trained = (meta['img_w'], meta['img_h'], meta['crop_top'])
        if trained != (pp.IMG_W, pp.IMG_H, pp.CROP_TOP):
            raise RuntimeError(
                f'Model trained on (w, h, crop_top)={trained} but preprocess.py '
                f'is {(pp.IMG_W, pp.IMG_H, pp.CROP_TOP)}. Retrain or revert.')
        
        self.classes = meta['classes']
        self.i_left = self.classes.index('left')
        self.i_straight = self.classes.index('straight')
        self.i_right = self.classes.index('right')

        ## Check against the velocities that the model was trained on
        self.lin_speed = float(param('lin_speed', float(meta['lin_speed'])))
        self.ang_speed = float(param('ang_speed', float(meta['ang_speed'])))
        if (self.lin_speed, self.ang_speed) != (meta['lin_speed'],
                                                meta['ang_speed']):
            self.get_logger().warn(
                f'Driving at lin {self.lin_speed} / ang {self.ang_speed} but '
                f'the data was recorded at lin {meta["lin_speed"]} / ang '
                f'{meta["ang_speed"]}: labels will not mean the same thing.')

        ## warm up on a blank image after loading
        self.get_logger().info(f'Loading {model_path} ...')
        self.model = load_model(model_path, threads)
        self.infer(np.zeros((pp.IMG_H, pp.IMG_W, 3), np.float32)) 

        self.bridge = CvBridge()
        self.frame = None
        self.frame_stamp = None
        self.last_stamp = None
        self.history = deque(maxlen=self.smooth_n)
        self.cmd = Twist()                 
        self.probs = None               
        self.decision = None
        self.counts = [0, 0, 0]
        self.infer_ms = []
        self.last_stats = time.monotonic()

        ## Crosswalk state machine: 'drive' or 'crosswalk_wait'
        self.state = 'drive'
        self.motion = MotionDetector()
        self.wait_start = 0.0
        self.seen_motion = False
        self.still_since = None
        self.red_ignore_until = 0.0

        ## Publishing twist here now
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 1)
        self.create_subscription(Image, '/camera/image_raw', self.on_image, 1)
        self.create_subscription(Bool, '/drive_pause', self.on_pause, 1)
        self.create_timer(1.0 / rate, self.on_tick)   
        self.get_logger().info(
            f'Ready: lin {self.lin_speed} ang {self.ang_speed} rate {rate} Hz '
            f'smooth_n {self.smooth_n} turn_threshold {self.turn_threshold} '
            f'{"PAUSED" if self.paused else "driving"}')

    ## Callback functions
    def on_image(self, msg):
        ## ROS2 image to openCV img
        self.frame = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        self.frame_stamp = Time.from_msg(msg.header.stamp)

    def on_pause(self, msg):
        ## Logging when data changes
        if msg.data != self.paused:
            self.get_logger().info('PAUSED' if msg.data else 'RESUMED')
        self.paused = msg.data
        if self.paused:
            self.history.clear()
            ## Stop the robot upon pause
            self.send(0.0, 0.0)

    def on_tick(self):
        ## Pause
        if self.paused:
            self.send(0.0, 0.0)
            return
        ## No frame seen yet, don't move yet
        if self.frame is None:
            return 
        ## If camera stale stop?
        age = (self.get_clock().now() - self.frame_stamp).nanoseconds * 1e-9
        if age > MAX_FRAME_AGE:
            self.send(0.0, 0.0)
            self.get_logger().warn(f'Camera frame {age:.1f} s old: stopped',
                                   throttle_duration_sec=2.0)
            return
        ## If no new frame given within the Max frame age, just repeat last command
        if self.frame_stamp == self.last_stamp:
            self.cmd_pub.publish(self.cmd) 
            return
        self.last_stamp = self.frame_stamp

        ## Pedestrian crosswalk: stop at the red line, wait for the pedestrian
        if self.crosswalk and self.handle_crosswalk():
            return

        ## Takes the mean average of last few frames probabilities. And makes a decision. 
        t0 = time.perf_counter()
        x = pp.preprocess(self.frame)
        self.history.append(self.infer(x))
        self.infer_ms.append((time.perf_counter() - t0) * 1e3)

        self.probs = np.mean(self.history, axis=0)
        self.decision = self.decide(self.probs)
        self.counts[self.decision] += 1
        ang = {self.i_left: self.ang_speed, self.i_straight: 0.0,
               self.i_right: -self.ang_speed}[self.decision]
        self.send(self.lin_speed, ang)

        if self.debug:
            self.show()
        self.log_stats()

    ## Logic functions

    def handle_crosswalk(self):
        ## Return true when stopped at cross walk. Ignore line following
        now = self.get_clock().now().nanoseconds * 1e-9
        if self.state == 'drive':
            if now < self.red_ignore_until:
                return False
            red = red_line_fraction(self.frame)
            if red <= self.red_frac:
                return False
            self.state = 'crosswalk_wait'
            self.wait_start = now
            self.seen_motion = False
            self.still_since = None
            self.motion.reset()
            self.get_logger().info(f'Red line ({red:.3f}): stopping at crosswalk')

        ## Wait, stay stopped and watch for the pedestrian
        self.send(0.0, 0.0)
        moving = self.motion.update(self.frame)
        waited = now - self.wait_start
        if waited < self.settle_time:
            return True
        if moving > self.motion_frac:
            if not self.seen_motion:
                self.get_logger().info(f'Pedestrian moving ({moving:.4f})')
            self.seen_motion = True
            self.still_since = None
        elif self.still_since is None:
            self.still_since = now
        clear = (self.seen_motion and self.still_since is not None
                 and now - self.still_since >= self.still_time)
        if not (clear or waited > self.max_wait):
            return True
        self.get_logger().info(
            f'Crosswalk clear after {waited:.1f} s '
            f'({"pedestrian paused" if clear else "timeout"}): going')
        self.state = 'drive'
        self.red_ignore_until = now + self.red_cooldown
        self.history.clear()
        return False

    ## Quick single frame prediction
    def infer(self, x):
        return np.asarray(self.model(x[None], training=False))[0]

    ## If not confident enough on a turn, default to going straight
    def decide(self, probs):
        k = int(np.argmax(probs))
        if k != self.i_straight and probs[k] <= self.turn_threshold:
            return self.i_straight
        return k

    ## Sending out move commands
    def send(self, lin, ang):
        self.cmd = Twist()
        self.cmd.linear.x = float(lin)
        self.cmd.angular.z = float(ang)
        self.cmd_pub.publish(self.cmd)

    ## Prints recent decisions and time taken
    def log_stats(self):
        now = time.monotonic()
        if now - self.last_stats < STATS_PERIOD or not self.infer_ms:
            return
        n = sum(self.counts)
        share = '  '.join(f'{c} {100 * k / n:.0f}%'
                          for c, k in zip(self.classes, self.counts))
        self.get_logger().info(
            f'{n} decisions: {share} | inference '
            f'{np.mean(self.infer_ms):.1f} ms avg, {np.max(self.infer_ms):.1f} max')
        self.counts = [0, 0, 0]
        self.infer_ms = []
        self.last_stats = now

    ## Turn off for comp, it eats up CPU power
    def show(self):
        ## Background, same as what the robot sees
        view = cv2.resize(pp.crop_resize(self.frame),
                          (pp.IMG_W * 4, pp.IMG_H * 4),
                          interpolation=cv2.INTER_NEAREST)
        ## Bars showing probability
        for i, (name, p) in enumerate(zip(self.classes, self.probs)):
            y = 24 + 24 * i
            chosen = i == self.decision
            color = (0, 255, 0) if chosen else (255, 255, 255)
            cv2.rectangle(view, (110, y - 14), (110 + int(200 * p), y),
                          color, -1)
            cv2.putText(view, f'{name:>8} {p:.2f}', (6, y - 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3,
                        cv2.LINE_AA)
            cv2.putText(view, f'{name:>8} {p:.2f}', (6, y - 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
            
        ## Arrow showing the steering decision
        cx, cy = view.shape[1] // 2, view.shape[0] - 20
        dx = {self.i_left: -60, self.i_straight: 0, self.i_right: 60}[
            self.decision]
        cv2.arrowedLine(view, (cx, cy), (cx + dx, cy - 60), (0, 255, 0), 4,
                        tipLength=0.3)
        cv2.imshow(WINDOW, view)
        cv2.waitKey(1)

    def stop(self):
        self.send(0.0, 0.0)
        time.sleep(0.1) 


def main():
  
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)

    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    node = Driver()
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    try:
        while True:
            executor.spin_once(timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        node.stop()
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
