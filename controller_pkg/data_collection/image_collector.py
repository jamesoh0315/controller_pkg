"""Manual data collection: drive around, view the camera, save images and
record good viewpoints for the automatic collector.

    ros2 run controller_pkg image_collector

Keys (the OpenCV window must have focus):
    w / x        forward / backward
    a / d        rotate left / right
    q / e        forward + turn left / right
    s / SPACE    stop
    + / -        faster / slower
    1-8          select which clue board you are looking at
    c            capture the current frame (labelled with selected clue)
    v            save current robot pose as a viewpoint for that clue
    t            teleport back to where the last viewpoint was recorded
    ESC          quit

You can also drive with `ros2 run teleop_twist_keyboard
teleop_twist_keyboard` in another terminal; this tool only publishes
/cmd_vel when you press a driving key, so the two do not fight.

Parameters (--ros-args -p name:=value):
    out_dir      (default ~/cnn_trainer/raw_images)
    viewpoints   (default ~/cnn_trainer/viewpoints.csv)
"""
import math
import time
from pathlib import Path

import cv2
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import PoseStamped, Twist
from rclpy.node import Node
from sensor_msgs.msg import Image

from controller_pkg.data_collection.common import (
    DEFAULT_OUT_DIR, DEFAULT_VIEWPOINTS, LABEL_FIELDS, VIEWPOINT_FIELDS,
    Teleporter, append_row, load_clues, quat_to_yaw)

WINDOW = 'image_collector'


class ImageCollector(Node):

    def __init__(self):
        super().__init__('image_collector')
        self.out_dir = Path(self.declare_parameter(
            'out_dir', str(DEFAULT_OUT_DIR)).value).expanduser()
        self.viewpoints_path = Path(self.declare_parameter(
            'viewpoints', str(DEFAULT_VIEWPOINTS)).value).expanduser()
        self.out_dir.mkdir(parents=True, exist_ok=True)

        self.bridge = CvBridge()
        self.frame = None
        self.pose = None  # (x, y, z, yaw)
        self.clue_id = 1
        self.speed = 0.5
        self.turn = 1.0
        self.status = ''
        self.last_viewpoint = None

        try:
            self.clues = load_clues()
        except OSError as e:
            self.get_logger().warn(f'Could not read clues.csv: {e}')
            self.clues = {}

        self.create_subscription(Image, '/camera/image_raw', self.on_image, 1)
        self.create_subscription(PoseStamped, '/robot/pose', self.on_pose, 1)
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 1)
        self.teleporter = None  # created lazily, only if 't' is used

    def on_image(self, msg):
        self.frame = self.bridge.imgmsg_to_cv2(msg, 'bgr8')

    def on_pose(self, msg):
        p = msg.pose.position
        self.pose = (p.x, p.y, p.z, quat_to_yaw(msg.pose.orientation))

    # ---------------------------------------------------------------- actions
    def drive(self, lin, ang):
        t = Twist()
        t.linear.x = lin * self.speed
        t.angular.z = ang * self.turn
        self.cmd_pub.publish(t)

    def capture(self):
        if self.frame is None:
            self.status = 'No image yet'
            return
        ctype, cval = self.clues.get(self.clue_id, ('', ''))
        name = f'clue{self.clue_id}_manual_{time.time_ns()}.png'
        cv2.imwrite(str(self.out_dir / name), self.frame)
        x, y, z, yaw = self.pose or (math.nan,) * 4
        append_row(self.out_dir / 'labels.csv', LABEL_FIELDS, {
            'filename': name, 'clue_id': self.clue_id, 'clue_type': ctype,
            'clue_value': cval, 'x': x, 'y': y, 'z': z, 'yaw': yaw,
            'source': 'manual'})
        self.status = f'Saved {name}'

    def save_viewpoint(self):
        if self.pose is None:
            self.status = 'No /robot/pose yet (sim started with data_collection.launch.py?)'
            return
        x, y, z, yaw = self.pose
        append_row(self.viewpoints_path, VIEWPOINT_FIELDS, {
            'clue_id': self.clue_id, 'x': f'{x:.3f}', 'y': f'{y:.3f}',
            'z': f'{z:.3f}', 'yaw': f'{yaw:.3f}'})
        self.last_viewpoint = self.pose
        self.status = (f'Viewpoint for clue {self.clue_id} saved to '
                       f'{self.viewpoints_path.name}')

    def teleport_back(self):
        if self.last_viewpoint is None:
            self.status = 'No viewpoint recorded yet'
            return
        if self.teleporter is None:
            self.teleporter = Teleporter(self)
        self.drive(0.0, 0.0)
        x, y, z, yaw = self.last_viewpoint
        ok = self.teleporter.teleport(x, y, z + 0.05, yaw)
        self.status = 'Teleported back' if ok else 'Teleport FAILED'

    # ---------------------------------------------------------------- display
    def render(self):
        if self.frame is None:
            return
        img = self.frame.copy()
        ctype, cval = self.clues.get(self.clue_id, ('?', '?'))
        pose = ('pose: n/a' if self.pose is None else
                'pose: x={:.2f} y={:.2f} z={:.2f} yaw={:.0f}deg'.format(
                    *self.pose[:3], math.degrees(self.pose[3])))
        lines = [
            f'target clue {self.clue_id}: {ctype} = {cval}',
            pose,
            f'speed {self.speed:.2f}  |  c=capture v=viewpoint 1-8=clue',
            self.status,
        ]
        for i, text in enumerate(lines):
            y = 22 + 22 * i
            cv2.putText(img, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(img, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (0, 255, 255), 1, cv2.LINE_AA)
        cv2.imshow(WINDOW, img)

    def handle_key(self, key):
        """Return False to quit."""
        if key == 27:
            return False
        ch = chr(key) if key < 256 else ''
        moves = {'w': (1, 0), 'x': (-1, 0), 'a': (0, 1), 'd': (0, -1),
                 'q': (1, 1), 'e': (1, -1), 's': (0, 0), ' ': (0, 0)}
        if ch in moves:
            self.drive(*moves[ch])
        elif ch in '+=':
            self.speed = min(self.speed * 1.25, 3.0)
        elif ch == '-':
            self.speed = max(self.speed / 1.25, 0.05)
        elif ch in '12345678':
            self.clue_id = int(ch)
        elif ch == 'c':
            self.capture()
        elif ch == 'v':
            self.save_viewpoint()
        elif ch == 't':
            self.teleport_back()
        return True


def main():
    rclpy.init()
    node = ImageCollector()
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    node.get_logger().info(__doc__)
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.01)
            node.render()
            key = cv2.waitKey(20)
            if key != -1 and not node.handle_key(key & 0xFFFF):
                break
    except KeyboardInterrupt:
        pass
    finally:
        node.drive(0.0, 0.0)
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
