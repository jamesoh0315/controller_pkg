"""COMPETITION sim with the drone (terminal 1).

    ros2 launch controller_pkg drone_competition.launch.py

Exactly the course's own launch (my_robot_bringup/my_robot.launch.py: world,
real clues from the course server, NPCs, score tracker) - none of the
data-collection extras (no teleport, no ground-truth pose, no random
clues). The course's ground robot is removed from the start box and the
drone is spawned there with its competition sensors.

Then run the controller (terminal 2):
    ros2 launch controller_pkg drone_controller.launch.py team:=NAME password:=PASS
"""
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource

from controller_pkg.drone.launch_common import drone_actions

# competition camera setup (see urdf/drone.urdf.xacro)
XACRO_ARGS = [' hfov_deg:=20 width:=1920 height:=1440 cam_yaw_deg:=-90'
              ' cam_pitch_deg:=8 extra_cams:=true static_test:=false']


def generate_launch_description():
    bringup = Path(get_package_share_directory('my_robot_bringup'))
    return LaunchDescription(
        [IncludeLaunchDescription(PythonLaunchDescriptionSource(
            (bringup / 'launch' / 'my_robot.launch.py').as_posix()))] +
        # start box (bottom-left 1 m x 1 m corner), facing north
        drone_actions(XACRO_ARGS, '-5.45', '-2.2', '0.1', '1.5708', 'false'))
