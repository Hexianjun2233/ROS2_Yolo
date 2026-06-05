#!/usr/bin/env python3
"""
ROS2 YOLOv8 目标检测节点 (ONNX Runtime 优化版)

订阅: /camera/image_raw/compressed (sensor_msgs/CompressedImage, JPEG)
发布: /detection/bbox              (vision_msgs/Detection2DArray)
发布: /detection/image_annotated   (sensor_msgs/Image, 带检测框)
统计: 推理延迟 (时间戳差值)

性能: ONNX Runtime imgsz=320 → ~31ms, imgsz=416 → ~49ms (CPU)
"""

import time
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image, CompressedImage
from vision_msgs.msg import Detection2DArray, Detection2D, ObjectHypothesisWithPose
from cv_bridge import CvBridge
import cv2
import numpy as np
import onnxruntime as ort


COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep",
    "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard",
    "sports ball", "kite", "baseball bat", "baseball glove", "skateboard",
    "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork",
    "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv",
    "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave",
    "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
    "scissors", "teddy bear", "hair drier", "toothbrush"
]

ESP32_CLASSES = ["ESP32"]


class YOLODetector(Node):
    """YOLOv8 ONNX Runtime object detector node."""

    def __init__(self):
        super().__init__('yolo_detector')

        # 参数
        self.declare_parameter('model_path', 'yolov8n_416.onnx')
        self.declare_parameter('conf_threshold', 0.5)
        self.declare_parameter('imgsz', 416)

        model_path = self.get_parameter('model_path').value
        self.conf_threshold = self.get_parameter('conf_threshold').value
        self.imgsz = self.get_parameter('imgsz').value

        # 类别名称: 从 ONNX 输出 shape 自动推断，也支持参数覆盖
        self.class_names = COCO_CLASSES  # 默认 COCO 80 类

        # 加载 ONNX 模型
        self.get_logger().info(
            f'Loading ONNX model: {model_path} (imgsz={self.imgsz})'
        )
        self.session = ort.InferenceSession(
            model_path, providers=['CPUExecutionProvider']
        )
        self.input_name = self.session.get_inputs()[0].name
        out_shape = self.session.get_outputs()[0].shape
        out_classes = out_shape[1] - 4   # (1, 4+nc, N) → nc
        if out_classes == 1:
            self.class_names = ESP32_CLASSES
        self.get_logger().info(
            f'ONNX model loaded. '
            f'Input: {self.input_name} {self.session.get_inputs()[0].shape}, '
            f'Output: {out_shape} → {out_classes} classes ({self.class_names[:3]}...)'
        )

        # CV Bridge
        self.bridge = CvBridge()

        # 通过 image_transport 订阅压缩图像 (/camera/image_raw/compressed)
        # 回调收到的仍是解压后的 Image (bgr8), 对算法透明
        self.sub = self.create_subscription(
            CompressedImage, '/camera/image_raw/compressed', self.image_callback, 10
        )

        # 发布检测结果
        self.bbox_pub = self.create_publisher(
            Detection2DArray, '/detection/bbox', 10
        )
        self.annotated_pub = self.create_publisher(
            Image, '/detection/image_annotated', 10
        )

        # 延迟统计
        self.latencies = []
        self.get_logger().info('YOLO detector (ONNX) ready.')

    def preprocess(self, img):
        """
        预处理: letterbox resize + normalize → ONNX 输入 tensor.

        返回:
            blob: (1, 3, H, W) float32 tensor
            scale: 缩放比例
            pad_x, pad_y: letterbox padding
        """
        h, w = img.shape[:2]
        imgsz = self.imgsz

        # 等比缩放
        scale = imgsz / max(h, w)
        new_h, new_w = int(h * scale), int(w * scale)
        resized = cv2.resize(img, (new_w, new_h))

        # Letterbox 填充为正方形
        canvas = np.full((imgsz, imgsz, 3), 114, dtype=np.uint8)
        pad_y = (imgsz - new_h) // 2
        pad_x = (imgsz - new_w) // 2
        canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized

        # BGR→RGB, HWC→CHW, /255, add batch dim
        blob = canvas[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
        blob = np.expand_dims(blob, 0)

        return blob, scale, pad_x, pad_y

    def postprocess(self, output, scale, pad_x, pad_y, orig_w, orig_h):
        """
        后处理 ONNX 输出 → 解析检测框 + NMS.

        ONNX output shape: (1, 4+nc, N) — 自动适配类别数
        - channels 0-3: bbox (cx, cy, w, h)
        - channels 4+: class scores

        返回: [(cls_id, conf, x1, y1, x2, y2), ...]
        """
        preds = output[0]          # (1, 4+nc, N)
        preds = np.transpose(preds, (0, 2, 1))  # (1, N, 4+nc)

        num_classes = preds.shape[-1] - 4  # 自动适配 80 (COCO) 或 1 (ESP32)

        # 提取 bbox 和 class scores
        boxes_raw = preds[0, :, :4]      # (N, 4) — letterbox 像素坐标
        scores_raw = preds[0, :, 4:]     # (N, num_classes) — ONNX 图已含 sigmoid

        # 每个 cell 的最高分 class
        class_ids = np.argmax(scores_raw, axis=1)         # (N,)
        max_scores = np.max(scores_raw, axis=1)            # (N,)

        # 置信度过滤
        mask = max_scores > self.conf_threshold
        boxes_raw = boxes_raw[mask]
        class_ids = class_ids[mask]
        max_scores = max_scores[mask]

        if len(boxes_raw) == 0:
            return []

        # 解码 bbox: ONNX 输出已是 letterbox 像素坐标
        cx = boxes_raw[:, 0]
        cy = boxes_raw[:, 1]
        bw = boxes_raw[:, 2]
        bh = boxes_raw[:, 3]

        # → 左上右下 (letterbox 坐标)
        x1 = cx - bw / 2.0
        y1 = cy - bh / 2.0
        x2 = cx + bw / 2.0
        y2 = cy + bh / 2.0

        # → 映射回原始图像坐标 (去掉 padding + scale)
        x1 = (x1 - pad_x) / scale
        y1 = (y1 - pad_y) / scale
        x2 = (x2 - pad_x) / scale
        y2 = (y2 - pad_y) / scale

        # Clip 到图像边界
        x1 = np.clip(x1, 0, orig_w)
        y1 = np.clip(y1, 0, orig_h)
        x2 = np.clip(x2, 0, orig_w)
        y2 = np.clip(y2, 0, orig_h)

        # 去除非法的 bbox (w <= 0 or h <= 0)
        valid = (x2 > x1) & (y2 > y1)
        x1, y1, x2, y2 = x1[valid], y1[valid], x2[valid], y2[valid]
        class_ids = class_ids[valid]
        max_scores = max_scores[valid]

        if len(x1) == 0:
            return []

        # NMS
        boxes_xyxy = np.stack([x1, y1, x2, y2], axis=1)
        indices = cv2.dnn.NMSBoxes(
            boxes_xyxy.tolist(), max_scores.tolist(),
            self.conf_threshold, 0.45  # score_threshold, nms_threshold
        )

        if len(indices) == 0:
            return []

        results = []
        for idx in indices:
            i = int(idx)
            results.append((
                int(class_ids[i]),
                float(max_scores[i]),
                float(x1[i]), float(y1[i]),
                float(x2[i]), float(y2[i])
            ))
        return results

    def image_callback(self, msg: CompressedImage):
        """处理每一帧图像：JPEG 解码 → ONNX 推理 → 发布结果."""
        # Step 1: CompressedImage (JPEG) → OpenCV
        try:
            np_arr = np.frombuffer(msg.data, np.uint8)
            cv_image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            if cv_image is None:
                self.get_logger().error('JPEG decode returned None')
                return
        except Exception as e:
            self.get_logger().error(f'JPEG decode failed: {e}')
            return

        h, w = cv_image.shape[:2]

        # Step 2: 预处理
        t_pre_start = time.perf_counter()
        blob, scale, pad_x, pad_y = self.preprocess(cv_image)
        t_pre = (time.perf_counter() - t_pre_start) * 1000

        # Step 3: ONNX 推理
        t_infer_start = time.perf_counter()
        outputs = self.session.run(None, {self.input_name: blob})
        t_infer = (time.perf_counter() - t_infer_start) * 1000

        # Step 4: 后处理
        t_post_start = time.perf_counter()
        detections = self.postprocess(outputs, scale, pad_x, pad_y, w, h)
        t_post = (time.perf_counter() - t_post_start) * 1000

        # Step 5: 构建 Detection2DArray 消息
        bbox_msg = Detection2DArray()
        bbox_msg.header.stamp = msg.header.stamp
        bbox_msg.header.frame_id = msg.header.frame_id

        annotated = cv_image.copy()

        for det in detections:
            cls_id, conf, x1, y1, x2, y2 = det

            # Detection2D 消息
            d2d = Detection2D()
            obj_hyp = ObjectHypothesisWithPose()
            obj_hyp.hypothesis.class_id = str(cls_id)
            obj_hyp.hypothesis.score = conf
            d2d.results.append(obj_hyp)

            d2d.bbox.center.position.x = ((x1 + x2) / 2.0) / w
            d2d.bbox.center.position.y = ((y1 + y2) / 2.0) / h
            d2d.bbox.size_x = (x2 - x1) / w
            d2d.bbox.size_y = (y2 - y1) / h

            bbox_msg.detections.append(d2d)

            # 绘制检测框
            cls_name = self.class_names[cls_id] if cls_id < len(self.class_names) else str(cls_id)
            label = f'{cls_name} {conf:.2f}'
            cv2.rectangle(annotated, (int(x1), int(y1)), (int(x2), int(y2)),
                          (0, 255, 0), 2)
            cv2.putText(annotated, label, (int(x1), int(y1) - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        # Step 6: 发布
        self.bbox_pub.publish(bbox_msg)

        ann_msg = self.bridge.cv2_to_imgmsg(annotated, encoding='bgr8')
        ann_msg.header.stamp = msg.header.stamp
        ann_msg.header.frame_id = msg.header.frame_id
        self.annotated_pub.publish(ann_msg)

        # 延迟统计
        t_total = t_pre + t_infer + t_post
        self.latencies.append(t_infer)
        if len(self.latencies) > 100:
            self.latencies.pop(0)

        avg_infer = sum(self.latencies) / len(self.latencies)

        self.get_logger().info(
            f'Pre: {t_pre:5.1f}ms | Infer: {t_infer:5.1f}ms | '
            f'Post: {t_post:5.1f}ms | Total: {t_total:5.1f}ms | '
            f'Avg infer: {avg_infer:5.1f}ms | '
            f'Detected: {len(bbox_msg.detections)} objects',
            throttle_duration_sec=2.0
        )


def main(args=None):
    rclpy.init(args=args)
    node = YOLODetector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        if node.latencies:
            node.get_logger().info(
                f'Shutting down. Stats over {len(node.latencies)} frames: '
                f'Avg infer: {sum(node.latencies)/len(node.latencies):.1f}ms, '
                f'Min: {min(node.latencies):.1f}ms, '
                f'Max: {max(node.latencies):.1f}ms'
            )
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
