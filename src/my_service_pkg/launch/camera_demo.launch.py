"""
Launch file for USB camera with image_transport compressed topic.

Launches:
  1. usb_cam_node_exe → publishes /camera/image_raw (sensor_msgs/Image, RGB)
  2. image_transport republish → creates /camera/image_raw/compressed
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    # Config path
    pkg_share = get_package_share_directory('my_service_pkg')
    params_file = os.path.join(pkg_share, 'config', 'camera_params.yaml')

    # 1. USB Camera node - publishes sensor_msgs/Image
    usb_cam_node = Node(
        package='usb_cam',
        executable='usb_cam_node_exe',
        name='usb_cam_driver',
        output='screen',
        parameters=[params_file],
        remappings=[
            ('image_raw', '/camera/image_raw'),
        ],
    )

    # 2. Image transport republish node - subscribes raw, publishes compressed
    image_transport_node = Node(
        package='image_transport',
        executable='republish',
        name='image_republish',
        arguments=['raw'],
        output='screen',
        remappings=[
            ('in', '/camera/image_raw'),
            ('out/compressed', '/camera/image_raw/compressed'),
        ],
    )

    ld = LaunchDescription()
    ld.add_action(usb_cam_node)
    ld.add_action(image_transport_node)
    return ld
