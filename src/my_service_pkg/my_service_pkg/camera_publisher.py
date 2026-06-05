#!/usr/bin/env python3
"""
摄像头发布节点 — 同时发布 raw + compressed/JPEG 两路话题

发布:
  /camera/image_raw             (sensor_msgs/Image, best_effort)
  /camera/image_raw/compressed  (sensor_msgs/CompressedImage, JPEG)
"""

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image, CompressedImage
from cv_bridge import CvBridge
import cv2


class CameraPublisher(Node):
    def __init__(self):
        super().__init__('camera_publisher')

        # 参数
        self.declare_parameter('width', 1280)
        self.declare_parameter('height', 720)
        self.declare_parameter('fps', 30)
        self.declare_parameter('device', 0)
        self.declare_parameter('jpeg_quality', 80)

        width = self.get_parameter('width').value
        height = self.get_parameter('height').value
        fps = self.get_parameter('fps').value
        device = self.get_parameter('device').value
        self.jpeg_quality = self.get_parameter('jpeg_quality').value

        # raw: best_effort (带宽大，丢帧可接受)
        qos_best = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        # compressed: reliable (下游检测/跟踪不能丢帧)
        qos_rel = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)

        # 发布 raw 图像
        self.raw_pub = self.create_publisher(Image, '/camera/image_raw', qos_best)

        # 发布 compressed/JPEG 图像 (RELIABLE, 确保检测/跟踪收到每一帧)
        self.compressed_pub = self.create_publisher(
            CompressedImage, '/camera/image_raw/compressed', qos_rel
        )

        self.bridge = CvBridge()

        # 打开摄像头
        self.cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)

        actual_w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fps = self.cap.get(cv2.CAP_PROP_FPS)

        self.get_logger().info(
            f'Camera opened: {actual_w}x{actual_h} @ {actual_fps:.1f}FPS '
            f'(raw + compressed/JPEG q={self.jpeg_quality})'
        )

        if not self.cap.isOpened():
            self.get_logger().error('Failed to open camera!')
            raise RuntimeError('Cannot open camera')

        # 按帧率定时发布
        self.timer = self.create_timer(1.0 / fps, self.publish_frame)

    def publish_frame(self):
        ret, frame = self.cap.read()
        if not ret or frame is None:
            self.get_logger().warn('Frame read failed', throttle_duration_sec=5.0)
            return

        stamp = self.get_clock().now().to_msg()

        # ── 1. Raw 图像 ──────────────────────────────────────────────
        raw_msg = self.bridge.cv2_to_imgmsg(frame, encoding='bgr8')
        raw_msg.header.stamp = stamp
        raw_msg.header.frame_id = 'camera_frame'
        self.raw_pub.publish(raw_msg)

        # ── 2. Compressed/JPEG 图像 ───────────────────────────────────
        success, jpeg_bytes = cv2.imencode(
            '.jpg', frame,
            [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality]
        )
        if success:
            comp_msg = CompressedImage()
            comp_msg.header.stamp = stamp
            comp_msg.header.frame_id = 'camera_frame'
            comp_msg.format = 'jpeg'
            comp_msg.data = jpeg_bytes.tobytes()
            self.compressed_pub.publish(comp_msg)

    def destroy_node(self):
        self.cap.release()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = CameraPublisher()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
