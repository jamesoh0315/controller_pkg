
import re
import signal
import time
from collections import deque

import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.signals import SignalHandlerOptions
from std_msgs.msg import Bool, String

TICK = 0.2            # s sim time between ticks = min gap between messages
STABLE_TICKS = 5      # connections must hold this many ticks (~1 s) to start
CLUE_RE = re.compile(r'^[A-Z0-9 ]{1,12}$')


class ScoreKeeper(Node):

    def __init__(self):
        super().__init__('score_keeper', parameter_overrides=[
            Parameter('use_sim_time', Parameter.Type.BOOL, True)])

        ## Initialization with team name and password. 
        self.team = str(self.declare_parameter('team', 'team16').value)
        self.password = str(self.declare_parameter('password', '').value)
        self.time_limit = float(self.declare_parameter('time_limit', 230.0).value)
        self.wait_for_driver = bool(
            self.declare_parameter('wait_for_driver', True).value)
        topics = list(self.declare_parameter(
            'clue_topics', ['/ground/clues', '/drone/clues']).value)
        if not self.password:
            raise SystemExit('score_keeper: password is required '
                             '(-p password:=... / launch arg password:=...)')
        for name, value in (('team', self.team), ('password', self.password)):
            if len(value) > 8 or ' ' in value or ',' in value:
                raise SystemExit(f'score_keeper: {name} must be max 8 '
                                 'characters, no spaces or commas')

        self.state = 'waiting'          
        self.stable = 0
        self.start_time = None
        self.paused = True             
        self.submitted = {}             
        self.outbox = deque()          
        self.last_wait_log = 0.0

        self.score_pub = self.create_publisher(String, '/score_tracker', 10)
        self.pause_pub = self.create_publisher(Bool, '/drive_pause', 1)
        for t in topics:
            self.create_subscription(
                String, t, lambda m, t=t: self.on_clue(m, t), 10)
        self.create_timer(TICK, self.on_tick)
        self.get_logger().info(
            f'team {self.team}, time limit {self.time_limit:.0f} s, clue '
            f'topics {topics}; waiting for score tracker'
            f'{" and driver" if self.wait_for_driver else ""}')

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def publish_score(self, cid, text):
        self.score_pub.publish(
            String(data=f'{self.team},{self.password},{cid},{text}'))
        self.get_logger().info(f'/score_tracker <- {self.team},****,{cid},{text}')

    ## Callback functions
    def on_clue(self, msg, topic):
        try:
            cid_s, text = msg.data.split(',', 1)
            cid = int(cid_s)
        except ValueError:
            self.get_logger().warn(f'bad clue message on {topic}: {msg.data!r}')
            return
        text = text.strip().upper()
        ## Check clud ID
        if not 1 <= cid <= 8 or not CLUE_RE.match(text):
            self.get_logger().warn(f'ignoring invalid clue {cid},{text!r} '
                                   f'from {topic}')
            return

        ## Ignore duplicates
        if cid in self.submitted:
            if text != self.submitted[cid]:
                self.get_logger().info(
                    f'clue {cid}: keeping {self.submitted[cid]!r}, ignoring '
                    f'{text!r} from {topic}')
            return
        if self.state == 'done':
            self.get_logger().warn(f'clue {cid} {text} after the timer stopped')
            return
        self.submitted[cid] = text
        self.outbox.append((cid, text))
        self.get_logger().info(f'clue {cid} = {text} (from {topic}), '
                               f'{len(self.submitted)}/8')

    def on_tick(self):
        self.pause_pub.publish(Bool(data=self.paused)) 

        ## IF waiting, try starting
        if self.state == 'waiting':
            self.try_start()
            return
        ## If already running, end if 8 clues are all submitted or time has ran out.
        if self.state == 'running':
            if len(self.submitted) == 8 and not self.outbox:
                self.finish('all 8 clues submitted')
            elif self.now() - self.start_time >= self.time_limit:
                self.finish(f'time limit {self.time_limit:.0f} s')
        ## If outbox has something, send out one clue
        if self.outbox:
            self.publish_score(*self.outbox.popleft())

    def try_start(self):
        tracker = self.score_pub.get_subscription_count() > 0
        ## Checks if the driver node is listening
        driver = (not self.wait_for_driver or any(
            info.node_name == 'driver' for info in
            self.get_subscriptions_info_by_topic('/drive_pause')))
        self.stable = self.stable + 1 if (tracker and driver) else 0
        ## Check if 5 consecutive ticks are responsive. 
        if self.stable < STABLE_TICKS:
            if time.monotonic() - self.last_wait_log > 5.0:
                missing = [n for n, ok in (('score tracker', tracker),
                                           ('driver', driver)) if not ok]
                self.get_logger().info(
                    f'waiting for: {", ".join(missing) or "stable connection"}')
                self.last_wait_log = time.monotonic()
            return
        ## Attempts to start timer
        self.publish_score(0, 'NA')
        self.state = 'running'
        self.start_time = self.now()
        self.paused = False
        self.pause_pub.publish(Bool(data=False))
        self.get_logger().info('Timer started, driving')

    def finish(self, reason):
        if self.state != 'running':
            return
        self.state = 'done'
        self.paused = True
        self.pause_pub.publish(Bool(data=True))
        self.outbox.append((-1, 'NA'))
        self.get_logger().info(
            f'Stopping: {reason}. Submitted {len(self.submitted)}/8: '
            + '  '.join(f'{c}:{t}' for c, t in sorted(self.submitted.items())))

    def shutdown(self):
        if self.state == 'running':
            self.finish('Ctrl+C')
        while self.outbox:
            self.publish_score(*self.outbox.popleft())
            time.sleep(0.15)
        self.pause_pub.publish(Bool(data=True))
        time.sleep(0.2)


def main():
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    node = ScoreKeeper()
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    try:
        while True:
            executor.spin_once(timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        node.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
