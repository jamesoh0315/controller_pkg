# Drone

ENPH 353 Fizz Detective (experimental): a quadcopter that flies along the arena walls and
reads all 8 clue boards with three cameras, using `controller_pkg`'s clue
reader and trained CNN.

2026-11-29, course clues, Gazebo on the NVIDIA card: 4 of 4 runs scored 46
points in 123-138 s of sim time, with no ground contact in the 3 where the true
path was logged. 46 is the most the reader can get with these clues:
`FAME N GLORY` is 12 characters and the sim's board cuts off most of the last.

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
- After the last board it stays at 2.2 m (no descent) and the timer stops. It
  drifts while hovering and drops when stopped with Ctrl+C.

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
- ApplyLinkWrench **stacks** persistent wrenches: send changes, clear every few s.
- Drawing a window or running the CNN in the flight process makes it wobble and tip.
- A Gazebo server can survive Ctrl+C. Check with `ps -eo args | grep "gz sim"` before relaunching.
