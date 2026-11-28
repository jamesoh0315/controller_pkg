"""Basic flight test in open space: take off, hover, small moves, land.

    ros2 launch controller_pkg drone_sim.launch.py x:=3.75 y:=-0.55 \
        hfov_deg:=20 width:=1920 height:=1440 cam_yaw_deg:=-90 cam_pitch_deg:=8
    ros2 run controller_pkg flight_test

Same sensors and force control as wall_flyer, but no walls: horizontal
velocity comes from the IMU alone, so this also shows how fast that
estimate drifts. Gentle limits: SPEED m/s, A_MAX m/s^2.

Logged at 10 Hz to ~/cnn_trainer/drone_flights/<time>_test/flight_test.csv:
the program step, estimated vs true velocity (true = Gazebo, only for
evaluation), tilt, and the force applied. summary.txt has the numbers.
"""
import csv
import math
import signal

import numpy as np
import rclpy
import rclpy.signals
from rclpy.executors import MultiThreadedExecutor

from controller_pkg.drone.wall_flyer import MASS, G, WallFlyer, wrap

SPEED = 0.2          # m/s
A_MAX = 3.0          # m/s^2, horizontal
ALT = 0.7            # m above ground
# (name, seconds, body-frame velocity (fwd, left), yaw change deg, height)
PROGRAM = [
    ('takeoff', 3, (0, 0), 0, ALT),
    ('hover', 10, (0, 0), 0, ALT),
    ('forward 1 m', 5, (SPEED, 0), 0, ALT),
    ('hover', 5, (0, 0), 0, ALT),
    ('back 1 m', 5, (-SPEED, 0), 0, ALT),
    ('hover', 5, (0, 0), 0, ALT),
    ('left 1 m', 5, (0, SPEED), 0, ALT),
    ('hover', 5, (0, 0), 0, ALT),
    ('right 1 m', 5, (0, -SPEED), 0, ALT),
    ('hover', 5, (0, 0), 0, ALT),
    ('turn 90 deg', 5, (0, 0), 90, ALT),
    ('hover', 5, (0, 0), 0, ALT),
    ('land', 5, (0, 0), 0, 0.0),
]


class FlightTest(WallFlyer):

    def __init__(self):
        super().__init__()
        self.read_boards = False
        self.use_ring_velocity = False
        self.gt_period = 0.2
        self.out = self.out.parent / (self.out.name + '_test')
        self.out.mkdir(parents=True, exist_ok=True)
        self.tlog = open(self.out / 'flight_test.csv', 'w', newline='')
        self.tw = csv.writer(self.tlog)
        self.tw.writerow(['t', 'step', 'h', 'h_ref', 'roll', 'pitch', 'yaw',
                          'v_est_x', 'v_est_y', 'v_est_z', 'gt_x', 'gt_y',
                          'gt_z', 'Fx', 'Fy', 'Fz'])
        self.step = -1
        self.t_step = None
        self.v_cmd = np.zeros(2)          # rate-limited world velocity cmd
        self.h_cmd = 0.0
        self.gt_hist = []

    def control(self):                    # replaces the wall follower
        t = self.now()
        if self.q is None or self.h is None:
            return
        dt = 0.02 if self.last_ctrl is None else \
            min(0.1, max(0.0, t - self.last_ctrl))
        self.last_ctrl = t
        yaw = math.atan2(self.R[1, 0], self.R[0, 0])
        roll = math.atan2(self.R[2, 1], self.R[2, 2])
        pitch = -math.asin(max(-1.0, min(1.0, self.R[2, 0])))

        if self.step < 0:                                 # start
            self.t0 = t
            self.yaw_ref = yaw
            self.h_cmd = self.h
            self.next_step(t, yaw)
        name, secs, vb, dyaw, h_tgt = PROGRAM[self.step]
        if t - self.t_step > secs:
            if self.step + 1 >= len(PROGRAM):
                self.state = 'HOVER'                      # ends the run
                self.release()
                return
            self.next_step(t, yaw)
            name, secs, vb, dyaw, h_tgt = PROGRAM[self.step]

        # height: ramp the reference
        ramp = 0.3 * dt                                   # 0.3 m/s
        self.h_cmd += max(-ramp, min(ramp, h_tgt - self.h_cmd))
        # velocity command in world frame, changed at most A_MAX/2 per s
        fwd = np.array([math.cos(yaw), math.sin(yaw)])
        left = np.array([-math.sin(yaw), math.cos(yaw)])
        target = vb[0] * fwd + vb[1] * left
        dv = target - self.v_cmd
        n = np.linalg.norm(dv)
        if n > A_MAX * 0.5 * dt:
            dv *= A_MAX * 0.5 * dt / n
        self.v_cmd += dv

        e_v = self.v_cmd - self.v[:2]
        e_up = self.h_cmd - self.h
        self.integ += dt * np.array([e_v[0], e_v[1], e_up])
        self.integ = np.clip(self.integ, -2.0, 2.0)
        a_xy = 2.5 * e_v + 0.8 * self.integ[:2]
        n = np.linalg.norm(a_xy)
        if n > A_MAX:
            a_xy *= A_MAX / n
        a_up = 6.0 * e_up - 4.0 * self.v[2] + 1.5 * self.integ[2]
        landing = name == 'land' and self.h < 0.06
        F = MASS * np.array([a_xy[0], a_xy[1],
                             0.0 if landing else
                             G + max(-6.0, min(8.0, a_up))])
        tau_body = np.array([
            -0.6 * roll - 0.12 * self.w[0],
            -0.6 * pitch - 0.12 * self.w[1],
            0.4 * wrap(self.yaw_ref - yaw) - 0.15 * self.w[2]])
        if max(abs(roll), abs(pitch)) > math.radians(35):
            self.get_logger().error('tilted past 35 deg - cutting forces')
            self.release()
            self.state = 'ABORTED'
            self.t_state = t
            return
        self.apply(np.concatenate([F, self.R @ tau_body]), t)

        if int(t * 10) != int((t - dt) * 10):            # 10 Hz log
            self.gt_hist.append((t, *self.gt))
            self.tw.writerow([
                f'{t - self.t0:.2f}', name, f'{self.h:.3f}',
                f'{self.h_cmd:.2f}', f'{math.degrees(roll):.1f}',
                f'{math.degrees(pitch):.1f}', f'{math.degrees(yaw):.1f}',
                *(f'{x:.3f}' for x in self.v), *(f'{x:.3f}' for x in self.gt),
                *(f'{x:.2f}' for x in F)])
            self.tlog.flush()

    def next_step(self, t, yaw):
        self.step += 1
        self.t_step = t
        name, secs, vb, dyaw, h = PROGRAM[self.step]
        if dyaw:
            self.yaw_ref = wrap(yaw + math.radians(dyaw))
        self.get_logger().info(f'{t - self.t0:5.1f}s  {name}')

    def finish(self):
        self.tlog.close()
        rows = list(csv.DictReader(open(self.out / 'flight_test.csv')))
        if not rows:
            print('no data')
            return
        L = [f'{len(rows)} samples, final state {self.state}']
        for step in dict.fromkeys(r['step'] for r in rows):
            rs = [r for r in rows if r['step'] == step]
            h = np.array([float(r['h']) for r in rs])
            tilt = np.array([max(abs(float(r['roll'])), abs(float(r['pitch'])))
                             for r in rs])
            gx = np.array([float(r['gt_x']) for r in rs])
            gy = np.array([float(r['gt_y']) for r in rs])
            F = np.array([[float(r['Fx']), float(r['Fy'])] for r in rs])
            moved = math.hypot(gx[-1] - gx[0], gy[-1] - gy[0]) \
                if np.isfinite(gx).all() else math.nan
            L.append(f'  {step:<12} height {h.min():.2f}-{h.max():.2f} m, '
                     f'max tilt {tilt.max():4.1f} deg, moved {moved:.2f} m '
                     f'(true), max side force '
                     f'{np.linalg.norm(F, axis=1).max():.2f} N')
        s = '\n'.join(L)
        (self.out / 'summary.txt').write_text(s + '\n')
        print(s, flush=True)


def main():
    rclpy.init(signal_handler_options=rclpy.signals.SignalHandlerOptions.NO)
    # Ctrl+C and `kill` both end the run cleanly (also when started in
    # the background, where Ctrl+C would otherwise be ignored)
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    node = FlightTest()
    ex = MultiThreadedExecutor(num_threads=3)
    ex.add_node(node)
    try:
        while rclpy.ok() and node.state not in ('HOVER', 'ABORTED'):
            ex.spin_once(timeout_sec=0.05)
            if node.show:
                node.render()
    except KeyboardInterrupt:
        pass
    finally:
        node.release()
        node.finish()
        node.log.close()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
