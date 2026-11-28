"""Competition sim + the extras needed for collecting CNN training data.

    ros2 launch controller_pkg data_collection.launch.py                # random clues
    ros2 launch controller_pkg data_collection.launch.py random_clues:=false

On top of the course's my_robot.launch.py (which is NOT modified) this:
  * starts a second ros_gz_bridge with config/data_collection_bridge.yaml:
    the /world/fast_world/set_pose teleport service and /robot/pose
    (ground truth) - DATA COLLECTION ONLY, not allowed in competition
  * with random_clues:=true (default), replaces the clue download with a
    local random generator. The course server always returns the same 8
    clues, so the stock sim shows the same boards on every launch. Random
    values use the same format (A-Z, 0-9, spaces; max 11 chars, see MAX_LEN) and are
    written to world/clues.csv as usual, which the collectors read as labels.
"""
import csv
import random
import string
import sys
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node

CLUE_TYPES = ['SIZE', 'VICTIM', 'CRIME', 'TIME',
              'PLACE', 'MOTIVE', 'WEAPON', 'BANDIT']
# The rules allow 12 characters, but the sim's board only fits 11 at its
# font size (a 12th needs 635 px of the 600 px banner and is cut off), so
# a 12-character clue can never score. Test clues stay readable.
MAX_LEN = 11


def random_word(n):
    if random.random() < 0.15:          # some all-digit words, like "0003"
        return ''.join(random.choices(string.digits, k=n))
    pool = string.ascii_uppercase * 4 + string.digits   # mostly letters
    return ''.join(random.choices(pool, k=n))


def random_clue():
    words = []
    budget = MAX_LEN
    for _ in range(random.choice([1, 1, 2, 2, 3])):
        if budget < 1:
            break
        n = random.randint(1, min(8, budget))
        words.append(random_word(n))
        budget -= n + 1                  # +1 for the space
    return ' '.join(words)


def random_clues(script_folder_path):
    clues = [[t, random_clue()] for t in CLUE_TYPES]
    with open(Path(script_folder_path) / 'clues.csv', 'w') as f:
        csv.writer(f).writerows(clues)
    print('### RANDOM CLUES USED:')
    for t, v in clues:
        print(f'{t}:{v}')
    return clues


def random_clues_wanted():
    # Read straight from the command line: the patch must be in place before
    # ros2 launch first loads my_robot.launch.py (it does so early, to list
    # its arguments, and caches the result), so a launch-time
    # LaunchConfiguration would be too late.
    for arg in sys.argv:
        if arg.startswith('random_clues:='):
            return arg.split(':=', 1)[1].lower() not in ('false', '0', 'no')
    return True


def patch_clue_generator():
    if not random_clues_wanted():
        return
    world = Path(get_package_share_directory('world_pkg')) / 'world'
    scripts = (world / 'clueboard_scripts').as_posix()
    if scripts not in sys.path:
        sys.path.append(scripts)
    import clueboard_generator
    # my_robot.launch.py does `import clueboard_generator` too and gets this
    # same (patched) module object from sys.modules.
    clueboard_generator.loadCrimesProfileCompetition = random_clues


def generate_launch_description():
    bringup = Path(get_package_share_directory('my_robot_bringup'))
    me = Path(get_package_share_directory('controller_pkg'))
    patch_clue_generator()
    return LaunchDescription([
        DeclareLaunchArgument('random_clues', default_value='true',
                              description='random clue values on the boards'),
        IncludeLaunchDescription(PythonLaunchDescriptionSource(
            (bringup / 'launch' / 'my_robot.launch.py').as_posix())),
        Node(package='ros_gz_bridge', executable='parameter_bridge',
             name='data_collection_bridge', output='screen',
             parameters=[{'config_file': (me / 'config' /
                                          'data_collection_bridge.yaml'
                                          ).as_posix()}]),
    ])
