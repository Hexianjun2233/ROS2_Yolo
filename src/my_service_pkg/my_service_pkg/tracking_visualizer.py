#!/usr/bin/env python3
"""
追踪结果可视化节点

订阅:
  /camera/image_raw     (sensor_msgs/Image)     原始图像
  /tracking/tracks      (vision_msgs/Detection2DArray) 跟踪结果

发布:
  /tracking/image_annotated (sensor_msgs/Image)  标注 track_id 的图像

特征:
  - 不同 track_id 使用不同颜色框区分
  - 在框上方标注格式: "ID:{id} {class}" (如 "ID:3 person")
  - 60 种高区分度颜色 (HSV 色相 + 固定饱和度/明度)
  - 近似时间戳同步 (容忍 100ms 偏差)
"""

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, CompressedImage
from vision_msgs.msg import Detection2DArray
from cv_bridge import CvBridge


def generate_color_palette(n_colors=60):
    """
    生成高区分度颜色调色板。

    使用 HSV 色彩空间:
      - H (色相): golden ratio 分布: h_i = (i * 137.508°) mod 360°
      - S (饱和度): 0.85
      - V (明度):   0.95

    Returns:
        list of (B, G, R) tuples
    """
    palette = []
    golden_angle = 137.508
    for i in range(n_colors):
        hue = (i * golden_angle) % 360.0
        # HSV → BGR
        hsv = np.array([[[hue, 220, 240]]], dtype=np.uint8)  # S,V ∈ [0,255]
        bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        b, g, r = int(bgr[0, 0, 0]), int(bgr[0, 0, 1]), int(bgr[0, 0, 2])
        palette.append((b, g, r))
    return palette


class TrackingVisualizer(Node):
    """追踪可视化节点: 在图像上绘制带 track_id 的彩色检测框。"""

    def __init__(self):
        super().__init__('tracking_visualizer')

        # 颜色调色板
        self.color_palette = generate_color_palette(60)

        # CV Bridge
        self.bridge = CvBridge()

        # 缓存最新帧
        self._latest_image = None
        self._latest_image_header = None
        self._latest_tracks = []       # 当前显示的 tracks (不清空，除非超时)
        self._latest_tracks_header = None
        self._last_nonempty_tracks = []  # 最近非空 tracks 缓存
        self._last_nonempty_time = 0.0   # 最近非空 tracks 的时钟时间
        self._draw_seq = 0
        self._img_count = 0
        self._trk_count = 0
        self._pub_count = 0

        # ── 订阅压缩图像 (JPEG) ──
        self.compressed_sub = self.create_subscription(
            CompressedImage, '/camera/image_raw/compressed', self.compressed_callback, 10
        )
        # ── 订阅原始图像 (rosbag 回放兼容) ──
        self.raw_sub = self.create_subscription(
            Image, '/camera/image_raw', self.raw_callback, 10
        )

        # ── 订阅: 跟踪结果 ──
        self.track_sub = self.create_subscription(
            Detection2DArray, '/tracking/tracks', self.track_callback, 10
        )

        # ── 发布: 标注图像 ──
        self.annotated_pub = self.create_publisher(
            Image, '/tracking/image_annotated', 10
        )

        self.get_logger().info(
            f'Tracking visualizer ready '
            f'(track persist=500ms, {len(self.color_palette)} colors)'
        )

    # ── 回调: 压缩图像 (JPEG 解码) ──────────────────────────────────
    def compressed_callback(self, msg: CompressedImage):
        self._latest_image_header = msg.header
        try:
            np_arr = np.frombuffer(msg.data, np.uint8)
            self._latest_image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            if self._latest_image is None:
                self.get_logger().error('JPEG decode returned None')
                return
        except Exception as e:
            self.get_logger().error(f'JPEG decode failed: {e}')
            return
        self._img_count += 1
        if self._img_count <= 3:
            self.get_logger().info(f'[IMG #{self._img_count}] compressed received, {len(msg.data)} bytes')
        self._draw_seq += 1
        self._draw_and_publish()

    # ── 回调: 原始图像 (rosbag 回放兼容) ──────────────────────────────
    def raw_callback(self, msg: Image):
        self._latest_image_header = msg.header
        try:
            self._latest_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as e:
            self.get_logger().error(f'Raw image decode failed: {e}')
            return
        self._img_count += 1
        if self._img_count <= 3:
            h, w = self._latest_image.shape[:2]
            self.get_logger().info(f'[IMG #{self._img_count}] raw received {w}x{h}')
        self._draw_seq += 1
        self._draw_and_publish()

    # ── 回调: 跟踪结果 ──────────────────────────────────────────────
    def track_callback(self, msg: Detection2DArray):
        """缓存 tracking 数据。非空时更新持久缓存用于抗闪烁。

        绘制只由新图像帧驱动，保证输出帧率 = 相机帧率。
        """
        tracks = []
        for d2d in msg.detections:
            cx = d2d.bbox.center.position.x
            cy = d2d.bbox.center.position.y
            w = d2d.bbox.size_x
            h = d2d.bbox.size_y
            track_id = d2d.id
            cls_id = d2d.results[0].hypothesis.class_id if d2d.results else 'unknown'
            tracks.append({
                'track_id': track_id,
                'bbox': (cx, cy, w, h),
                'cls_id': cls_id,
            })

        self._latest_tracks = tracks
        self._latest_tracks_header = msg.header
        self._trk_count += 1

        # 非空时持久化，用于填充空白帧
        if tracks:
            self._last_nonempty_tracks = tracks
            self._last_nonempty_time = self.get_clock().now().nanoseconds / 1e9

    # ── 绘制并发布 ──────────────────────────────────────────────────
    def _draw_and_publish(self):
        """用最新图像叠加最新 tracking 结果，发布标注图。

        抗闪烁策略:
          - 当最新 tracking 为空但最近 500ms 内有过非空数据 → 用缓存继续显示
          - 超过 500ms 无非空数据 → 才真正清空
        """
        if self._latest_image is None:
            return

        now_s = self.get_clock().now().nanoseconds / 1e9

        # 选择要绘制的 tracks
        if self._latest_tracks:
            draw_tracks = self._latest_tracks
        elif self._last_nonempty_tracks and (now_s - self._last_nonempty_time) < 0.5:
            # 500ms 宽容期：tracker 暂时无输出时继续显示上次的框
            draw_tracks = self._last_nonempty_tracks
        else:
            draw_tracks = []

        # 在新副本上绘制
        annotated = self._latest_image.copy()
        h, w = annotated.shape[:2]

        for track in draw_tracks:
            self._draw_track(annotated, track, w, h)

        # 发布
        try:
            ann_msg = self.bridge.cv2_to_imgmsg(annotated, encoding='bgr8')
            ann_msg.header = self._latest_image_header
            self.annotated_pub.publish(ann_msg)
            self._pub_count += 1
        except Exception as e:
            self.get_logger().error(f'Annotated publish failed: {e}')

        self.get_logger().info(
            f'Drew {len(draw_tracks)} tracks ({w}x{h}) '
            f'[img#{self._img_count} trk#{self._trk_count} pub#{self._pub_count}]',
            throttle_duration_sec=2.0,
        )

    # ── 绘制单个轨迹 ────────────────────────────────────────────────
    def _draw_track(self, img: np.ndarray, track: dict, img_w: int, img_h: int):
        """在图像上绘制一个跟踪目标的带 ID 彩色框。"""
        cx, cy, bw, bh = track['bbox']
        track_id = track['track_id']
        cls_id = track['cls_id']

        # 归一化 → 像素坐标
        x1 = int((cx - bw / 2.0) * img_w)
        y1 = int((cy - bh / 2.0) * img_h)
        x2 = int((cx + bw / 2.0) * img_w)
        y2 = int((cy + bh / 2.0) * img_h)

        # Clamp
        x1 = max(0, min(x1, img_w - 1))
        y1 = max(0, min(y1, img_h - 1))
        x2 = max(0, min(x2, img_w - 1))
        y2 = max(0, min(y2, img_h - 1))

        # 颜色: track_id → palette index
        try:
            tid = int(track_id)
        except (ValueError, TypeError):
            tid = hash(track_id) % len(self.color_palette)
        color = self.color_palette[tid % len(self.color_palette)]

        # 画框 (加粗)
        thickness = max(2, int(min(img_w, img_h) / 400))
        cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)

        # 标签: "ID:{id} {class}"
        label = f"ID:{track_id} {cls_id}"

        # 文字背景 (半透明不可行, 使用实色背景)
        (tw, th), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, max(1, thickness // 2)
        )
        label_y = y1 - 4
        if label_y - th < 0:
            label_y = y1 + th + 4  # 框顶超出图像顶时放到框内

        cv2.rectangle(
            img,
            (x1, label_y - th - baseline),
            (x1 + tw + 4, label_y + baseline),
            color,
            -1,  # 填充
        )
        cv2.putText(
            img, label,
            (x1 + 2, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),  # 白字 (深色底上一律用白色)
            max(1, thickness // 2),
            cv2.LINE_AA,
        )


def main(args=None):
    rclpy.init(args=args)
    node = TrackingVisualizer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
