"""BOTH-ROBOT mode: add the drone to a running ground-robot round (terminal 3).

ONLY use in the competition with the instructor's written OK: rule 1.2 says
"Each team controls one robot".

    simq                                                                    # terminal 1
    ros2 launch controller_pkg ground_controller.launch.py password:=XXXX  # terminal 2
    # wait until the ground robot has driven out of the start box, then:
    ros2 launch controller_pkg drone_join.launch.py                         # terminal 3

The drone spawns at its normal start-box pose (so its fixed route is
unchanged) - that is why the ground robot must have left the box first. It
keeps the course's ground robot (no removal). drone_eyes runs with
submit:=false: it only publishes confirmed clues on /drone/clues, and
score_keeper (terminal 2) submits them with the ground robot's, each clue id
once. show:=true opens the drone view window (costs RTF).
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, TimerAction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

from controller_pkg.drone.launch_common import drone_actions

# Same drone build and start pose as drone_competition.launch.py
XACRO_ARGS = [' hfov_deg:=20 width:=1920 height:=1440 cam_yaw_deg:=-90'
              ' cam_pitch_deg:=8 extra_cams:=true static_test:=false']
SPAWN_DELAY = 2.0     # s: robot_state_publisher must publish the model first
NODES_DELAY = 6.0     # s: start the drone's nodes after it exists


def generate_launch_description():
    show = LaunchConfiguration('show')
    return LaunchDescription([
        DeclareLaunchArgument('show', default_value='false',
                              description='show the drone view window'),
    ] + drone_actions(XACRO_ARGS, '-5.45', '-2.2', '0.1', '1.5708', 'true',
                      spawn_delay=SPAWN_DELAY) + [
        TimerAction(period=NODES_DELAY, actions=[
            Node(package='controller_pkg', executable='drone_eyes',
                 output='screen',
                 parameters=[{'competition': True, 'submit': False,
                              'show': ParameterValue(show, value_type=bool)}]),
            Node(package='controller_pkg', executable='wall_flyer',
                 output='screen', parameters=[{'competition': True}]),
        ]),
    ])
