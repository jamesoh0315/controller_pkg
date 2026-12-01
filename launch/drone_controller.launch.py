"""COMPETITION controller (terminal 2): drone_eyes + wall_flyer.

    ros2 launch controller_pkg drone_controller.launch.py team:=NAME password:=PASS

Both run with competition:=true: no ground-truth pose, no reading of the
sim's clue file - only the drone's own sensors. drone_eyes starts the
score-tracker timer, submits each confirmed clue once and stops the timer
when wall_flyer reports the route is done. show:=false hides the view.
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    team, pw, show, tunnel = (LaunchConfiguration(k) for k in
                              ('team', 'password', 'show', 'tunnel'))
    return LaunchDescription([
        DeclareLaunchArgument('team', default_value='team16',
                              description='team ID (max 8 chars, no spaces)'),
        DeclareLaunchArgument('password', default_value='PASS',
                              description='team password (max 8 chars)'),
        DeclareLaunchArgument('show', default_value='true',
                              description='show the drone view window'),
        DeclareLaunchArgument('tunnel', default_value='true',
                              description='touch the tunnel at the end'),
        Node(package='controller_pkg', executable='drone_eyes', output='screen',
             parameters=[{'competition': True,
                          'team': ParameterValue(team, value_type=str),
                          'password': ParameterValue(pw, value_type=str),
                          'show': ParameterValue(show, value_type=bool)}]),
        Node(package='controller_pkg', executable='wall_flyer', output='screen',
             parameters=[{'competition': True,
                          'tunnel': ParameterValue(tunnel,
                                                   value_type=bool)}]),
    ])
