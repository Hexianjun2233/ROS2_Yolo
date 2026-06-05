"""
YOLOv8 目标检测 + ByteTrack 多目标跟踪 完整流程 Launch 文件

启动:
  1. camera_publisher  → /camera/image_raw (best_effort QoS)
  2. yolo_detector     → /detection/bbox + /detection/image_annotated
  3. tracking_node     → /tracking/tracks (ByteTrack + Kalman Filter)
  4. tracking_visualizer → /tracking/image_annotated (colored boxes + track_id)
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import SetEnvironmentVariable
from launch_ros.actions import Node


def generate_launch_description():
    pkg_share = get_package_share_directory('my_service_pkg')
    camera_params = os.path.join(pkg_share, 'config', 'camera_params.yaml')
    dds_profile = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(pkg_share))),
        'fastdds_besteffort.xml'
    )

    # FastDDS best_effort 配置 (消除 ACK 回压)
    env_dds = SetEnvironmentVariable(
        'FASTRTPS_DEFAULT_PROFILES_FILE', dds_profile
    )

    # 1. USB 摄像头 (best_effort QoS，代码层已设)
    camera_node = Node(
        package='my_service_pkg',
        executable='camera_publisher',
        name='camera_publisher',
        output='screen',
        parameters=[camera_params],
    )

    # 2. YOLOv8 ONNX 检测器
    yolo_node = Node(
        package='my_service_pkg',
        executable='yolo_detector',
        name='yolo_detector',
        output='screen',
        parameters=[{
            'model_path': '/home/youlv/self_train_yolo/runs/detect/esp32_finetune/weights/best.onnx',
            'conf_threshold': 0.4,
            'imgsz': 416,
        }],
    )

    # 3. ByteTrack 跟踪器 (Kalman Filter + Hungarian Matching)
    tracker_node = Node(
        package='my_service_pkg',
        executable='tracking_node',
        name='tracking_node',
        output='screen',
        parameters=[{
            'track_high_thresh': 0.3,
            'track_low_thresh': 0.05,
            'high_match_thresh': 0.8,   # 1-IoU<0.8 → IoU>0.2 即匹配
            'low_match_thresh': 0.6,    # 1-IoU<0.6 → IoU>0.4 即匹配
            'max_lost': 30,             # ~1s @30fps → 离开3s后ID必切换
            'min_hits': 1,              # 1帧确认，新目标几乎无延迟出框
        }],
    )

    # 4. 追踪可视化 (彩色框 + track_id)
    viz_node = Node(
        package='my_service_pkg',
        executable='tracking_visualizer',
        name='tracking_visualizer',
        output='screen',
        parameters=[{
            'sync_tolerance_sec': 0.1,
        }],
    )

    ld = LaunchDescription()
    ld.add_action(env_dds)
    ld.add_action(camera_node)
    ld.add_action(yolo_node)
    ld.add_action(tracker_node)
    ld.add_action(viz_node)
    return ld
