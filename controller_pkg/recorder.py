
import csv
import json
import time
import tkinter as tk
from pathlib import Path

import cv2
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import Twist
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.time import Time
from sensor_msgs.msg import Image

from controller_pkg import preprocess as pp

WINDOW = 'recorder'
PERIOD = 0.1          # s of sim time between saved frames (10 Hz)
MAX_FRAME_AGE = 0.3   # s of sim time; older frames are skipped
CSV_FIELDS = ['frame', 't_sim', 'img_stamp', 'linear_x', 'angular_z',
              'segment', 'since_resume']
RELEASE_DEBOUNCE_MS = 40  # X auto-repeat sends fake release+press pairs


class Recorder(Node):

    def __init__(self):
        super().__init__('recorder', parameter_overrides=[
            Parameter('use_sim_time', Parameter.Type.BOOL, True)])
        out_root = Path(self.declare_parameter(
            'out_root', '~/datasets').value).expanduser()
        self.drive = self.declare_parameter('drive', True).value

        ## Constant value for forward speed and turn for now. 
        self.lin_speed = float(self.declare_parameter('lin_speed', 1.0).value) 
        self.ang_speed = float(self.declare_parameter('ang_speed', 1.0).value)

        self.run_dir = out_root / time.strftime('run_%Y%m%d_%H%M%S')
        (self.run_dir / 'raw').mkdir(parents=True, exist_ok=True)
        (self.run_dir / 'pre').mkdir(parents=True, exist_ok=True)

        ## Save current driving data in CSV data
        with open(self.run_dir / 'meta.json', 'w') as f:
            json.dump({'lin_speed': self.lin_speed, 'ang_speed': self.ang_speed,
                       'drive': self.drive, 'period': PERIOD,
                       'crop_top': pp.CROP_TOP, 'img_w': pp.IMG_W,
                       'img_h': pp.IMG_H}, f, indent=2)
        self.csv_file = open(self.run_dir / 'data.csv', 'w', newline='')
        self.writer = csv.DictWriter(self.csv_file, fieldnames=CSV_FIELDS)
        self.writer.writeheader()
        self.csv_file.flush()

        self.bridge = CvBridge()
        self.frame = None
        self.frame_stamp = None     
        self.last_saved_stamp = None

        ## newest Twist on /cmd_vel
        self.cmd = None

        self.cmd_out = Twist()

        ## Keys currently held down, and pending (debounced) releases
        self.held = set()
        self.release_jobs = {}
        self.root = None
        self.photo = None
        self.last_draw = 0.0

        #Starts recording false
        self.recording = False
        self.segment = 0
        self.since_resume = 0
        self.n_saved = 0

        ## Subscribe to camera and /cmd_vel
        self.create_subscription(Image, '/camera/image_raw', self.on_image, 1)
        self.create_subscription(Twist, '/cmd_vel', self.on_cmd, 10)
        self.cmd_pub = (self.create_publisher(Twist, '/cmd_vel', 1)
                        if self.drive else None)
        self.create_timer(PERIOD, self.on_tick)
        self.get_logger().info(f'Recording to {self.run_dir}')

    ## Beginning of callback functions
    def on_image(self, msg):
        self.frame = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        self.frame_stamp = Time.from_msg(msg.header.stamp)

    def on_cmd(self, msg):
        self.cmd = msg

    def on_tick(self):
        if self.cmd_pub is not None:
            ## Drive command comes straight from the keys held right now
            lin = ('w' in self.held) - ('s' in self.held)
            ang = ('a' in self.held) - ('d' in self.held)
            self.set_drive(lin, ang)
        if not self.recording or self.frame is None or self.cmd is None:
            return

        ## No new image frame
        if self.frame_stamp == self.last_saved_stamp:
            return 
        now = self.get_clock().now()

        ## Frame stale?
        if (now - self.frame_stamp).nanoseconds * 1e-9 > MAX_FRAME_AGE:
            return 
        name = f'{self.n_saved:06d}'
        cv2.imwrite(str(self.run_dir / 'raw' / f'{name}.jpg'), self.frame,
                    [cv2.IMWRITE_JPEG_QUALITY, 95])
        cv2.imwrite(str(self.run_dir / 'pre' / f'{name}.png'),
                    pp.crop_resize(self.frame))
        ## add rows to the csv file
        self.writer.writerow({
            'frame': name,
            't_sim': f'{now.nanoseconds * 1e-9:.3f}',
            'img_stamp': f'{self.frame_stamp.nanoseconds * 1e-9:.3f}',
            'linear_x': f'{self.cmd.linear.x:.4f}',
            'angular_z': f'{self.cmd.angular.z:.4f}',
            'segment': self.segment,
            'since_resume': self.since_resume})
        self.csv_file.flush()
        self.last_saved_stamp = self.frame_stamp
        self.n_saved += 1
        self.since_resume += 1

    ## Controlling
    def set_drive(self, lin, ang):
        self.cmd_out = Twist()
        self.cmd_out.linear.x = lin * self.lin_speed
        self.cmd_out.angular.z = ang * self.ang_speed
        if self.cmd_pub is not None:
            self.cmd_pub.publish(self.cmd_out)

    def toggle_recording(self):
        self.recording = not self.recording
        ## Need to handle pauses because I may intentionally only record at certain segments.
        if self.recording:
            if self.n_saved > 0:
                self.segment += 1
            self.since_resume = 0
        self.get_logger().info(
            f'{"REC" if self.recording else "PAUSED"} segment {self.segment}')

    def on_key_press(self, event):
        k = event.keysym.lower()
        job = self.release_jobs.pop(k, None)
        if job is not None:
            self.root.after_cancel(job)
        if k in self.held:
            return
        self.held.add(k)
        
        if k == 'escape':
            self.root.quit()
        elif k == 'space':
            self.toggle_recording()
        elif k == 'n':
            self.segment += 1
            self.since_resume = 0

    def on_key_release(self, event):
        k = event.keysym.lower()
        if k in self.release_jobs:
            return
        self.release_jobs[k] = self.root.after(
            RELEASE_DEBOUNCE_MS, lambda: self.finish_release(k))

    def finish_release(self, k):
        self.release_jobs.pop(k, None)
        self.held.discard(k)

    def build_ui(self, root):
        self.root = root
        root.title(WINDOW)
        self.label = tk.Label(root, bd=0)
        self.label.pack()
        root.bind('<KeyPress>', self.on_key_press)
        root.bind('<KeyRelease>', self.on_key_release)
        root.bind('<FocusOut>', lambda e: self.held.clear())
        root.protocol('WM_DELETE_WINDOW', root.quit)
        root.focus_force()
        root.after(10, self.pump)

    def pump(self):
        ## Tk owns the main loop; give ROS a slice each pass
        if not rclpy.ok():
            self.root.quit()
            return
        rclpy.spin_once(self, timeout_sec=0.005)
        now = time.monotonic()
        if now - self.last_draw > 0.1:
            self.debugScreen()
            self.last_draw = now
        self.root.after(5, self.pump)

    def debugScreen(self):
        if self.frame is None:
            return
        ## Copy current image
        img = self.frame.copy()
        small = pp.crop_resize(self.frame)
        inset = cv2.resize(small, (pp.IMG_W * 2, pp.IMG_H * 2),
                           interpolation=cv2.INTER_NEAREST)
        ih, iw = inset.shape[:2]
        img[-ih:, -iw:] = inset

        ## Draws the line at the crop boundary
        cv2.line(img, (0, pp.CROP_TOP), (img.shape[1], pp.CROP_TOP),
                 (0, 255, 255), 1)
        color = (0, 0, 255) if self.recording else (160, 160, 160)
        state = 'REC' if self.recording else 'PAUSED'
        c = self.cmd

        ## Display velocities live
        cmd_txt = ('cmd: none yet' if c is None else
                   f'cmd lin {c.linear.x:+.2f} ang {c.angular.z:+.2f}')
        keys_txt = 'keys: ' + ' '.join(sorted(self.held))
        lines = [f'{state}  seg {self.segment}  saved {self.n_saved}',
                 cmd_txt, keys_txt]
        for i, text in enumerate(lines):
            y = 28 + 26 * i
            cv2.putText(img, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(img, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        color, 2, cv2.LINE_AA)
        ## Show in the Tk window (PPM is the cheapest format Tk decodes)
        self.photo = tk.PhotoImage(data=cv2.imencode('.ppm', img)[1].tobytes())
        self.label.configure(image=self.photo)

    def close(self):
        self.recording = False
        self.set_drive(0, 0)
        self.csv_file.close()
        self.get_logger().info(f'Saved {self.n_saved} frames to {self.run_dir}')


def main():
    rclpy.init()
    node = Recorder()
    root = tk.Tk()
    node.build_ui(root)
    node.get_logger().info(__doc__)
    try:
        root.mainloop()
    except KeyboardInterrupt:
        pass
    finally:
        node.close()
        try:
            root.destroy()
        except tk.TclError:
            pass
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
