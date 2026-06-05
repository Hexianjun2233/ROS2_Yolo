#!/usr/bin/env python3
"""
ROS2 ByteTrack 多目标跟踪节点

订阅: /detection/bbox      (vision_msgs/Detection2DArray)
发布: /tracking/tracks     (vision_msgs/Detection2DArray, d2d.id = track_id)
参数:
  track_high_thresh   高分检测阈值 (默认 0.5)
  track_low_thresh    低分检测阈值 (默认 0.1)
  high_match_thresh   首次 IoU 匹配阈值 (默认 0.7)
  low_match_thresh    二次 IoU 匹配阈值 (默认 0.3)
  max_lost            最大丢失帧数, 超过则删除轨迹 (默认 30)
  min_hits            轨迹确认最少命中帧数 (默认 3)
"""

import numpy as np
import rclpy
from rclpy.node import Node
from vision_msgs.msg import Detection2DArray, Detection2D, ObjectHypothesisWithPose

from .byte_tracker import ByteTracker, STrack


class TrackingNode(Node):
    """ByteTrack ROS2 跟踪节点。"""

    def __init__(self):
        super().__init__('tracking_node')

        # ── 参数声明 ────────────────────────────────────────────────
        self.declare_parameter('track_high_thresh', 0.5)
        self.declare_parameter('track_low_thresh', 0.1)
        self.declare_parameter('high_match_thresh', 0.7)
        self.declare_parameter('low_match_thresh', 0.3)
        self.declare_parameter('max_lost', 30)   # ~1s @30fps, 确保离开3s后ID切换
        self.declare_parameter('min_hits', 1)

        # ── 初始化 ByteTracker ──────────────────────────────────────
        self.tracker = ByteTracker(
            track_high_thresh=self.get_parameter('track_high_thresh').value,
            track_low_thresh=self.get_parameter('track_low_thresh').value,
            high_match_thresh=self.get_parameter('high_match_thresh').value,
            low_match_thresh=self.get_parameter('low_match_thresh').value,
            max_lost=self.get_parameter('max_lost').value,
            min_hits=self.get_parameter('min_hits').value,
        )

        # ── 订阅检测结果 ────────────────────────────────────────────
        self.det_sub = self.create_subscription(
            Detection2DArray,
            '/detection/bbox',
            self.detection_callback,
            10,
        )

        # ── 发布跟踪结果 ────────────────────────────────────────────
        self.track_pub = self.create_publisher(
            Detection2DArray,
            '/tracking/tracks',
            10,
        )

        # 诊断统计
        self.total_tracks_created = 0
        self.last_track_count = 0
        self._prev_ids: set = set()
        self._frame_seq = 0
        self._active_track_ids: dict = {}  # track_id → 最后更新时间

        self.get_logger().info(
            f'ByteTrack tracking node ready. '
            f'high_thresh={self.tracker.track_high_thresh}, '
            f'max_lost={self.tracker.max_lost} frames (~{self.tracker.max_lost / 30:.1f}s @30fps)'
        )

    # ── 检测回调 ────────────────────────────────────────────────────
    def detection_callback(self, msg: Detection2DArray):
        """
        处理每帧检测结果:
          1. 解析 Detection2DArray → detections 列表
          2. 送入 ByteTracker.update()
          3. 将轨迹打包为 Detection2DArray 发布
        """
        # Step 1: 解析检测框
        detections = []
        for d2d in msg.detections:
            # 归一化坐标: center.x/y, size_x/y → [x1, y1, x2, y2]
            cx = d2d.bbox.center.position.x
            cy = d2d.bbox.center.position.y
            w = d2d.bbox.size_x
            h = d2d.bbox.size_y

            x1 = cx - w / 2.0
            y1 = cy - h / 2.0
            x2 = cx + w / 2.0
            y2 = cy + h / 2.0

            # 提取 score & class_id
            if d2d.results:
                score = d2d.results[0].hypothesis.score
                cls_id = d2d.results[0].hypothesis.class_id
            else:
                score = 1.0
                cls_id = 'unknown'

            detections.append({
                'bbox': np.array([x1, y1, x2, y2], dtype=np.float64),
                'score': score,
                'cls_id': cls_id,
            })

        # Step 2: ByteTracker 更新
        prev_track_count = len(self.tracker.tracks)
        tracks = self.tracker.update(detections)

        # 诊断: 检测 ID 变化
        self._frame_seq += 1
        current_ids = {t['track_id'] for t in tracks}
        max_id = max([t.track_id for t in self.tracker.tracks]) if self.tracker.tracks else 0
        new_ids = current_ids - self._prev_ids
        lost_ids = self._prev_ids - current_ids

        if new_ids:
            self.total_tracks_created += len(new_ids)
            # 新 ID 出现时打印详情
            new_details = []
            for t in tracks:
                if t['track_id'] in new_ids:
                    bbox = t['bbox']
                    tid = t['track_id']
                    cid = t['cls_id']
                    new_details.append(
                        f'ID#{tid} cls={cid} '
                        f'bbox=[{bbox[0]:.2f},{bbox[1]:.2f},{bbox[2]:.2f},{bbox[3]:.2f}]'
                    )
            self.get_logger().warn(
                f'[F#{self._frame_seq}] NEW tracks: ' + ' | '.join(new_details)
            )

        if lost_ids and current_ids:
            self.get_logger().info(
                f'[F#{self._frame_seq}] LOST IDs: {sorted(lost_ids)} → '
                f'active now: {sorted(current_ids)}',
                throttle_duration_sec=1.0,
            )

        self._prev_ids = current_ids

        # Step 3: 打包为 Detection2DArray
        track_msg = Detection2DArray()
        track_msg.header = msg.header  # 透传时间戳和 frame_id

        for t in tracks:
            d2d = Detection2D()
            # 关键: 用 d2d.id 存储 track_id
            d2d.id = str(t['track_id'])

            # 类别信息
            obj_hyp = ObjectHypothesisWithPose()
            obj_hyp.hypothesis.class_id = t['cls_id']
            obj_hyp.hypothesis.score = 1.0   # 跟踪置信度 (非检测置信度)
            d2d.results.append(obj_hyp)

            # bbox: xyxy → center + size (归一化)
            bbox = t['bbox']
            d2d.bbox.center.position.x = float((bbox[0] + bbox[2]) / 2.0)
            d2d.bbox.center.position.y = float((bbox[1] + bbox[3]) / 2.0)
            d2d.bbox.size_x = float(bbox[2] - bbox[0])
            d2d.bbox.size_y = float(bbox[3] - bbox[1])

            track_msg.detections.append(d2d)

        # Step 4: 发布
        self.track_pub.publish(track_msg)

        # 日志
        det_scores = [d['score'] for d in detections]
        det_scores_str = [f'{s:.2f}' for s in det_scores[:5]]
        score_str = f'scores={det_scores_str}' if det_scores else 'no det'
        self.get_logger().info(
            f'Tracking: {len(tracks)} tracks (total created: {self.total_tracks_created}) | '
            f'{len(detections)} det {score_str}',
            throttle_duration_sec=2.0,
        )



def main(args=None):
    rclpy.init(args=args)
    node = TrackingNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
