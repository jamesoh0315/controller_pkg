# controller_pkg

ENPH 353 Fizz Detective: our robot controller package. Right now it holds the
**clue board reader** (with the trained CNN) and the **data collection tools**
used to train it. The driving controller still needs to be added.

**Drone:** an experimental flying robot that reads all 8 boards is described
in [DRONE.md](DRONE.md). Its model is in `my_robot_pkg`, and its code is in
`controller_pkg/drone/`.

## Setup

This package goes in the competition workspace next to the course repos:

```bash
cd ~/2026_competition_ws/src
git clone <this repo> controller_pkg
cd ~/2026_competition_ws
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install
source install/setup.bash
```

Nothing in `2026_competition` or `my_robot_pkg` needs to be modified.

## What's here

| Path | What it is |
|---|---|
| `controller_pkg/clue_reader.py` | **Competition-safe** clue board reader. Uses the camera image only, with no ROS, labels or sim knowledge. Returns each board in the frame with its clue id (1–8) and 11 character crops. `CharClassifier` turns them into text. |
| `models/char_cnn.onnx`, `classes.txt` | Trained character CNN (A–Z, 0–9, `blank`). Runs with plain `cv2.dnn`, so PyTorch is not needed. `report.txt` has its test results. |
| `controller_pkg/data_collection/` | Tools for collecting training images: teleport, manual capture, automatic capture, multi-round collection. |
| `launch/data_collection.launch.py` | Starts the competition sim **plus** the teleport and ground-truth pose bridge, with **random clue values**. |
| `config/data_collection_bridge.yaml` | The extra bridge used by that launch file. |

## Reading clues (competition)

```python
from controller_pkg.clue_reader import read_frame, CharClassifier, debug_view

clf = CharClassifier()                       # loads models/char_cnn.onnx
for board in read_frame(bgr_image):          # readable boards only
    text = clf.read(board, min_conf=0.6)     # e.g. 'XRPK NAGDXD' -> 'XRPKNAGDXD'
    print(board.clue_id, text)               # clue_id = /score_tracker location
cv2.imshow('debug', debug_view(bgr_image, read_frame(bgr_image, only_readable=False)))
```

Pipeline per frame (about 8 ms, plus about 1 ms for the CNN per board):
1. Find blue box-shaped blobs with a pale panel inside, ignoring blobs nested inside another (letters).
2. Check readability: big enough, not cut off, nothing in front of it.
3. Flatten the banner to 600×400 using its 4 corners.
4. Identify the board from its type word (SIZE → 1 … BANDIT → 8).
5. Cut the clue value into 11 fixed slots. The font is monospace, so a space is a slot too.

Things to do in the controller:
- Vote per character over several frames, and ignore low-confidence characters.
- Submit each clue id **once**. The score tracker overwrites earlier
  submissions, so a later wrong guess turns a correct clue back into 0 points.
- A 12th character is cut off by the board's edge in the sim itself, so it
  cannot be read.

Quick test on saved images: `python3 -m controller_pkg.clue_reader img1.png img2.png`

## Collecting training data (not for competition)

`/world/fast_world/set_pose` and `/robot/pose` are ground truth. They are fine
for making training data but **not allowed** in time trials or competition.

```bash
ros2 launch controller_pkg data_collection.launch.py        # sim + teleport + random clues
ros2 launch controller_pkg data_collection.launch.py random_clues:=false

ros2 run controller_pkg teleport -5.5 -2.5 90               # x y yaw_deg [z]
ros2 run controller_pkg image_collector                     # drive (WASD-style keys), c = capture
ros2 run controller_pkg auto_collector                      # teleport around every board, save labelled images
ros2 run controller_pkg collect_rounds --rounds 10 --samples 40   # relaunches the sim each round (starts its own sim)
```

Images go to `~/cnn_trainer/raw_images/round_XX_*/` with `labels.csv`. The
labels come from `clues.csv`, which the sim writes each launch.

Notes:
- `auto_collector` drops the robot just above the real ground. It uses a
  height map built from the terrain mesh (`terrain.py`). Teleporting into a
  hill crashes Gazebo's physics.
- The course clue server always returns the same 8 clues. That is why
  `data_collection.launch.py` makes up random ones.

Training (filtering, building the character dataset, training the CNN) lives
in the separate `cnn_trainer` repo.
