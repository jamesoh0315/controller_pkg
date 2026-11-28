"""TEST sim: competition world + data-collection extras + the drone.

For the real competition use drone_competition.launch.py instead - this one
adds the teleport / ground-truth bridges and random clues.

    ros2 launch controller_pkg drone_sim.launch.py                    # flying model
    ros2 launch controller_pkg drone_sim.launch.py static_test:=true  # vision study

Runs controller_pkg's data_collection.launch.py (random clues, teleport and
pose bridge - the stock ground robot is still spawned at the start) and adds
the drone next to it. Drone camera: /drone/camera/image_raw; flying model
also: /drone/imu, /drone/depth_{front,left,back,right} (360 deg depth ring)
and /drone/down (height), all depth images in metres.
"""
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration

from controller_pkg.drone.launch_common import drone_actions

ARGS = {
    'static_test': ('false', 'no gravity/wind - drone stays where teleported'),
    'hfov_deg': ('90', 'camera horizontal FOV (3-180)'),
    'width': ('1280', 'camera width (<= 3840)'),
    'height': ('960', 'camera height (<= 2160)'),
    'cam_pitch_deg': ('0', 'camera tilt down from horizontal'),
    'cam_yaw_deg': ('0', 'camera turned left (+) / right (-)'),
    'x': ('-5.45', 'spawn x (start box: bottom-left 1 m x 1 m corner)'),
    'y': ('-2.2', 'spawn y'),
    'z': ('0.1', 'spawn z'),
    'yaw': ('1.5708', 'spawn heading (rad), default facing north'),
    'extra_cams': ('false', 'add the along-wall and close-up cameras'),
    'ground_robot': ('true', 'false = remove the course\'s ground robot from '
                     'the start box (the drone starts there instead)'),
}


def generate_launch_description():
    ctrl = Path(get_package_share_directory('controller_pkg'))
    lc = {k: LaunchConfiguration(k) for k in ARGS}
    xacro_args = [' static_test:=', lc['static_test'],
                  ' hfov_deg:=', lc['hfov_deg'],
                  ' width:=', lc['width'], ' height:=', lc['height'],
                  ' cam_pitch_deg:=', lc['cam_pitch_deg'],
                  ' cam_yaw_deg:=', lc['cam_yaw_deg'],
                  ' extra_cams:=', lc['extra_cams']]
    return LaunchDescription(
        [DeclareLaunchArgument(k, default_value=v, description=d)
         for k, (v, d) in ARGS.items()] +
        [IncludeLaunchDescription(PythonLaunchDescriptionSource(
            (ctrl / 'launch' / 'data_collection.launch.py').as_posix()))] +
        drone_actions(xacro_args, lc['x'], lc['y'], lc['z'], lc['yaw'],
                      lc['ground_robot']))
