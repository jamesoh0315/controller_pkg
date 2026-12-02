
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    team, pw, show = (LaunchConfiguration(k) for k in
                      ('team', 'password', 'show'))
    return LaunchDescription([
        DeclareLaunchArgument('team', default_value='team16',
                              description='team ID (max 8 chars, no spaces)'),
        DeclareLaunchArgument('password', default_value='PASS',
                              description='team password (max 8 chars)'),
        DeclareLaunchArgument('show', default_value='true',
                              description='show the drone view window'),
        Node(package='controller_pkg', executable='drone_eyes', output='screen',
             parameters=[{'competition': True,
                          'team': ParameterValue(team, value_type=str),
                          'password': ParameterValue(pw, value_type=str),
                          'show': ParameterValue(show, value_type=bool)}]),
        Node(package='controller_pkg', executable='wall_flyer', output='screen',
             parameters=[{'competition': True}]),
    ])
