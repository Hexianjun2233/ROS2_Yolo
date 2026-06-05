from setuptools import find_packages, setup
import os
from glob import glob

package_name = 'my_service_pkg'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        # Include launch files
        (os.path.join('share', package_name, 'launch'),
            glob('launch/*.launch.py')),
        # Include config files
        (os.path.join('share', package_name, 'config'),
            glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='youlv',
    maintainer_email='2013576218@qq.com',
    description='ROS2 Service/Client, USB Camera, and YOLOv8 detection demo package.',
    license='Apache-2.0',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'service_node        = my_service_pkg.service_node:main',
            'client_node         = my_service_pkg.client_node:main',
            'yolo_detector       = my_service_pkg.yolo_detector:main',
            'camera_publisher    = my_service_pkg.camera_publisher:main',
            'tracking_node       = my_service_pkg.tracking_node:main',
            'tracking_visualizer = my_service_pkg.tracking_visualizer:main',
        ],
    },
)
