
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def ground_nodes(team, password, time_limit, debug):
    """Nodes shared by the ground and both-robot controller launches."""
    return [
        Node(package='controller_pkg', executable='score_keeper',
             output='screen',
             parameters=[{'team': ParameterValue(team, value_type=str),
                          'password': ParameterValue(password, value_type=str),
                          'time_limit': ParameterValue(time_limit,
                                                       value_type=float)}]),
        Node(package='controller_pkg', executable='drive', output='screen',
             parameters=[{'start_paused': True,
                          'debug': ParameterValue(debug, value_type=bool)}]),
        Node(package='controller_pkg', executable='ground_eyes',
             output='screen'),
    ]


def generate_launch_description():
    team, password, time_limit, debug = (
        LaunchConfiguration(k) for k in
        ('team', 'password', 'time_limit', 'debug'))
    return LaunchDescription([
        DeclareLaunchArgument('team', default_value='team16',
                              description='team ID (max 8 chars, no spaces)'),
        DeclareLaunchArgument('password',
                              description='team password (required)'),
        DeclareLaunchArgument('time_limit', default_value='230.0',
                              description='sim s after the start to stop'),
        DeclareLaunchArgument('debug', default_value='false',
                              description='show the driver debug window'),
    ] + ground_nodes(team, password, time_limit, debug))
