"""Launch actions shared by drone_sim.launch.py and drone_competition.launch.py:
the drone's description, its spawn in the start box and its sensor bridges.
"""
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch.actions import ExecuteProcess, TimerAction
from launch.conditions import UnlessCondition
from launch.substitutions import Command
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

# drone sensor topics (gz -> ROS) and the force-control topics (ROS -> gz)
BRIDGE = [
    # reading cameras
    '/drone/camera/image_raw@sensor_msgs/msg/Image[gz.msgs.Image',
    '/drone/camera2/image_raw@sensor_msgs/msg/Image[gz.msgs.Image',
    '/drone/camera3/image_raw@sensor_msgs/msg/Image[gz.msgs.Image',
    # flight sensors (flying model only)
    '/drone/imu@sensor_msgs/msg/Imu[gz.msgs.IMU',
    '/drone/down@sensor_msgs/msg/Image[gz.msgs.Image',
    '/drone/depth_front@sensor_msgs/msg/Image[gz.msgs.Image',
    '/drone/depth_left@sensor_msgs/msg/Image[gz.msgs.Image',
    '/drone/depth_back@sensor_msgs/msg/Image[gz.msgs.Image',
    '/drone/depth_right@sensor_msgs/msg/Image[gz.msgs.Image',
    # force control (ApplyLinkWrench, added to the world by wall_flyer)
    '/world/fast_world/wrench/persistent@ros_gz_interfaces/msg/EntityWrench'
    ']gz.msgs.EntityWrench',
    '/world/fast_world/wrench/clear@ros_gz_interfaces/msg/Entity'
    ']gz.msgs.Entity',
]


def drone_actions(xacro_args, x, y, z, yaw, ground_robot):
    """robot_state_publisher, (remove ground robot), spawn, bridge.

    xacro_args: list of substitutions/strings appended to the xacro command.
    ground_robot: launch substitution; 'false' removes the course's ground
    robot from the start box before the drone is spawned there.
    """
    urdf = Path(get_package_share_directory('my_robot_pkg')) / 'urdf'
    description = ParameterValue(Command(
        ['xacro ', (urdf / 'drone.urdf.xacro').as_posix(),
         ' name:=drone'] + xacro_args), value_type=str)
    return [
        Node(package='robot_state_publisher',
             executable='robot_state_publisher', namespace='drone',
             output='screen',
             parameters=[{'robot_description': description}]),
        # the course launch always puts its ground robot in the start box;
        # it is removed first, then the drone is spawned (no overlap)
        TimerAction(period=6.0, condition=UnlessCondition(ground_robot),
                    actions=[ExecuteProcess(cmd=[
                        'gz', 'service', '-s', '/world/fast_world/remove',
                        '--reqtype', 'gz.msgs.Entity', '--reptype',
                        'gz.msgs.Boolean', '--timeout', '5000', '--req',
                        'name: "my_robot", type: MODEL'], output='screen')]),
        TimerAction(period=9.0, actions=[Node(
            package='ros_gz_sim', executable='create', output='screen',
            arguments=['-topic', '/drone/robot_description', '-name', 'drone',
                       '-x', x, '-y', y, '-z', z, '-Y', yaw])]),
        Node(package='ros_gz_bridge', executable='parameter_bridge',
             name='drone_bridge', output='screen', arguments=BRIDGE),
    ]
