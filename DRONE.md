# Drone

ENPH 353 Fizz Detective (experimental): a quadcopter that flies along the arena walls and
reads all 8 clue boards with three cameras, using `controller_pkg`'s clue
reader and trained CNN.

2026-12-01 (late), 11-character clues, Gazebo on the NVIDIA card, with IMU
noise: 6 of 6 runs read all 8 clues (52 points), all reached the tunnel (5
touches detected, the 6th touched without being detected), no crashes, timer
stopping at 148-178 s of sim time, Gazebo real-time factor 0.95-0.97 overall
(lowest 5 s: 0.92+).

## Where things live

- Drone model: `my_robot_pkg/urdf/drone.urdf.xacro`. The ground robot,
  `my_robot.urdf.xacro`, is unchanged.
- Flight, reading and tests: `controller_pkg/controller_pkg/drone/`.
- Launch files: `controller_pkg/launch/drone_*.launch.py`.

Build as usual: `colcon build --symlink-install && source install/setup.bash`.

## Competition (two terminals)

```bash
ros2 launch controller_pkg drone_competition.launch.py                       # terminal 1
ros2 launch controller_pkg drone_controller.launch.py team:=NAME password:=PASS  # terminal 2
```

- Terminal 1 runs **only the course's own launch**: real clues, no teleport,
  no ground-truth pose. It removes the course's ground robot from the start
  box and spawns the drone there.
- Terminal 2 starts `drone_eyes` and `wall_flyer` with `competition:=true`.
  Neither asks Gazebo for the drone's position or reads the sim's clue file.
  `drone_eyes` starts the score-tracker timer, submits each confirmed clue
  once, and stops the timer when the route ends.
- The route ends by touching the tunnel (+5). Options for terminal 2:
  - `tunnel:=false`: skip it and finish hovering after the last board.
  - `tunnel_end:=drop` (default): after the touch, stop the timer and switch
    all forces off - the drone drops beside (or onto) the tunnel.
    `tunnel_end:=hover`: back off and hover until Ctrl+C instead.
  - `imu_noise:=1.0` (default): uniform IMU noise (see below); 0 = none.
- Before starting terminal 2, check that the world has fully loaded and that
  terminal 1 did not print `Could not download clues`: the tracker then uses
  default clues in another order, and correct reads score almost nothing.

On a laptop with both Intel and NVIDIA graphics, Gazebo may use the Intel one
(about 0.5x real time here, near the 0.5 limit). To use the NVIDIA card (about
0.9-1.0x), start terminal 1 with this in front. Leave it off without an NVIDIA
card, or Gazebo may not open:

```bash
__NV_PRIME_RENDER_OFFLOAD=1 __GLX_VENDOR_LIBRARY_NAME=nvidia ros2 launch controller_pkg drone_competition.launch.py
```

## How it works

| Part | File | What it does |
|---|---|---|
| Model | `my_robot_pkg/urdf/drone.urdf.xacro` | 30×30×6 cm, 1.03 kg, wind enabled. IMU (world-frame heading), down-facing depth sensor (height), 4 thin depth cameras forming a 360° ring (Gazebo's gpu_lidar returns nothing with the world's `ogre` render engine), and 3 reading cameras (σ = 0.007 noise) |
| Flight | `controller_pkg/drone/wall_flyer.py` | Force control: forces and torques on the body through Gazebo's ApplyLinkWrench, which it loads into the running world at startup (no files changed). Holds height, stays level, keeps the wall on its left at 0.55 m and flies a fixed route (`MISSION`), forwards or backwards, with "looks" that aim a camera at a board using the measured distances to two walls. |
| Reading | `controller_pkg/drone/drone_eyes.py` | Separate process, so it can't slow the flight control. Runs the reader + CNN on all three cameras, confirms a clue after 3 identical reads, submits to `/score_tracker`, shows a live view window. |

Cameras: **main** (right, 20°, 1920×1440) for far boards; **along-wall**
(25° right of forward, 35°) for boards facing along the wall; **close-up**
(right, 60°, 30° down) for boards near the wall.

### Topics used (to tell the TA)
- Subscribed: `/drone/imu`, `/drone/down`, `/drone/depth_{front,left,back,right}`,
  `/drone/camera/image_raw`, `/drone/camera2/image_raw`, `/drone/camera3/image_raw`, `/clock`
- Published: `/world/fast_world/wrench/persistent`, `/world/fast_world/wrench/clear`
  (force control), `/score_tracker`
- Service (once at startup): `/world/fast_world/entity/system/add`, which loads ApplyLinkWrench

### Flying past the trees, in the wind
- **Trees are ignored**: nothing dodges them. Their collision shapes are only
  about 5 cm tall, though the visible trees are 0.5 m. Near trees the distance
  from the wall is set by hand (`wall` and `zones` in `MISSION`). Between the
  oaks at (-3, -2) and (-2.8, -2.5) it still brushes visible branches.
- **Wind**: what the IMU feels beyond the applied force is treated as wind and
  cancelled. Gains were chosen with a model of the wind in `fast_empty.sdf`.
- A look or the north-wall leg ends early once its clue is read.
- It drifts while hovering and drops when stopped with Ctrl+C.

### Take-off
- After take-off it hovers by the wall (`STEADY`, at most 4 s) before setting
  off. Height control is PD only: the hover thrust is fed forward exactly
  (`MASS`, `G`), and an integral wound up during take-off (the height reads 0
  until ~5 cm up), held the drone 8-10 cm high so the depth ring saw over the
  0.5 m walls, lost the wall and drifted into it.

### Last board and tunnel
- It climbs to 2.2 m to read board 8. The climb and descent steer by the IMU
  alone, because the depth ring sees over the walls up there.
- The tunnel is a brick tube running east-west against the north wall (x
  2.75-3.66, y 2.01-2.59); its east end leans back like a ramp. From the
  climb spot the drone turns to face east, goes north to the north wall, then
  flies west along it (0.35 m from it) into the tube's east end.
- In that leg the height sensor's readings of the tube's roof are ignored
  (height carried on with the IMU) - following the roof up flew the drone
  over the tunnel and the mountain - and the speed comes from the IMU alone.
- Touch: the brick ahead within 0.26 m, or stopped/tilted (>7 deg)/turned
  (>6 deg) by it. Then the timer stops and the forces go off (`tunnel_end`).
  The tracker's "Tunnel Reached" button is pressed by the judge.
- Without the tunnel it stays at 2.2 m (no descent). If the tunnel stage
  would start after 190 s (`TUNNEL_LATEST`), it is skipped.
- Known gaps: sometimes it stops ~5 cm short or touches without detecting
  it; about 1 run in 3 has one 15-25 cm dip after a force clear.

### IMU noise
- The TA asked for a little uniform noise on the IMU: every reading gets
  independent uniform noise (+-0.1 m/s^2, +-0.01 rad/s, +-0.01 rad on each
  orientation axis), added in `wall_flyer` because Gazebo's IMU only has
  Gaussian noise and none on the orientation. No filter: the drone's inertia
  and the integrations smooth it (a complementary filter tried first was
  linked to early crashes).

## Testing (not for competition)

```bash
ros2 launch controller_pkg drone_sim.launch.py ground_robot:=false hfov_deg:=20 width:=1920 \
    height:=1440 cam_yaw_deg:=-90 cam_pitch_deg:=8 extra_cams:=true   # random clues + teleport
ros2 run controller_pkg drone_eyes        # prints read vs. true clues at the end
ros2 run controller_pkg wall_flyer        # logs the true path to ~/cnn_trainer/drone_flights/
ros2 run controller_pkg flight_test       # take off, hover, small moves, land
```
`vision_study` / `snipe_study` measure what the cameras can read from where
(static drone, gravity off: `static_test:=true`).

### Things learned the hard way
- ApplyLinkWrench **stacks** persistent wrenches: send changes, clear every 5 s.
  The stack slows Gazebo a lot (~1000 entries halve its speed; clearing every
  20 s near the tunnel dropped it to ~0.45), so clear every 5 s everywhere.
  A clear can also drop the new force, so `check_thrust()` sends it again only
  if the IMU feels free fall. Sending it again too soon doubles the force and
  the drone flies away.
- Drawing a window or running the CNN in the flight process makes it wobble and tip.
- A Gazebo server can survive Ctrl+C. Check with `ps -eo args | grep "gz sim"` before relaunching.
- The drone's sensors and forces go through six bridges (`launch_common.py`),
  one per group, so the big camera images can't hold up the IMU, the depth
  images or the forces (forces arrived ~0.1 s late through a single bridge).
- The score tracker window takes keyboard focus when it opens, and its buttons
  have one-key shortcuts: C (collision -5), R (respawn -2), O (off track -2),
  T (tunnel +5). Don't type while it opens.
- A wall leg also ends when pressed into the corner (wall ahead lost, something
  within 0.3 m) - otherwise the drone pinned itself there.
