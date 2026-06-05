#!/usr/bin/env python3
"""
摄像头实时 YOLOv8 检测 (独立脚本，不依赖 ROS2)

用法:
    python3 camera_yolo_demo.py [选项]

选项:
    --model    ONNX 模型路径       (默认: yolov8n_416.onnx)
    --conf     置信度阈值          (默认: 0.4)
    --imgsz    推理尺寸            (默认: 416)
    --fps      显示帧率            (默认: 显示)
    --save     保存带框视频路径    (默认: 不保存)
    --camera   摄像头编号          (默认: 0)

按键:
    q / ESC    退出
    c          切换 COCO 类别标签显示
    s          截图保存
"""

import argparse
import time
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


def parse_args():
    p = argparse.ArgumentParser(description="摄像头实时 YOLOv8 检测")
    p.add_argument("--model", default="yolov8n_416.onnx", help="ONNX 模型路径")
    p.add_argument("--conf", type=float, default=0.4, help="置信度阈值")
    p.add_argument("--imgsz", type=int, default=416, help="推理分辨率")
    p.add_argument("--fps", action="store_true", help="显示帧率")
    p.add_argument("--save", default=None, help="保存视频路径")
    p.add_argument("--camera", type=int, default=0, help="摄像头编号")
    return p.parse_args()


def is_frame_valid(frame, dark_threshold=0.05):
    """检测帧是否损坏（花屏/全黑）。损坏的 MJPG 帧通常大面积异常。"""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    dark_pixels = (gray < 10).sum() / gray.size
    return dark_pixels < dark_threshold


def preprocess(img, imgsz):
    """Letterbox + normalize → (1, 3, H, W) float32."""
    h, w = img.shape[:2]
    scale = imgsz / max(h, w)
    nh, nw = int(h * scale), int(w * scale)
    resized = cv2.resize(img, (nw, nh))
    canvas = np.full((imgsz, imgsz, 3), 114, dtype=np.uint8)
    dy, dx = (imgsz - nh) // 2, (imgsz - nw) // 2
    canvas[dy:dy + nh, dx:dx + nw] = resized
    blob = canvas[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
    return np.expand_dims(blob, 0), scale, dx, dy


def postprocess(output, scale, pad_x, pad_y, orig_w, orig_h, imgsz, conf_threshold):
    """解析 ONNX 输出 + NMS → [(cls_id, conf, x1, y1, x2, y2), ...]."""
    preds = output[0]
    preds = np.transpose(preds, (0, 2, 1))  # (1, N, 84)

    boxes_raw = preds[0, :, :4]   # (N, 4) — 已是 letterbox 像素坐标
    scores_raw = preds[0, :, 4:]  # (N, 80) — ONNX 图已含 sigmoid

    class_ids = scores_raw.argmax(axis=1)
    max_scores = scores_raw.max(axis=1)

    mask = max_scores > conf_threshold
    boxes_raw, class_ids, max_scores = boxes_raw[mask], class_ids[mask], max_scores[mask]

    if len(boxes_raw) == 0:
        return []

    # Decode boxes (ONNX 输出已是 letterbox 像素坐标)
    cx = boxes_raw[:, 0]
    cy = boxes_raw[:, 1]
    bw = boxes_raw[:, 2]
    bh = boxes_raw[:, 3]

    x1 = cx - bw / 2
    y1 = cy - bh / 2
    x2 = cx + bw / 2
    y2 = cy + bh / 2

    # Map back to original image
    x1 = np.clip((x1 - pad_x) / scale, 0, orig_w)
    y1 = np.clip((y1 - pad_y) / scale, 0, orig_h)
    x2 = np.clip((x2 - pad_x) / scale, 0, orig_w)
    y2 = np.clip((y2 - pad_y) / scale, 0, orig_h)

    valid = (x2 > x1) & (y2 > y1)
    x1, y1, x2, y2 = x1[valid], y1[valid], x2[valid], y2[valid]
    class_ids, max_scores = class_ids[valid], max_scores[valid]

    if len(x1) == 0:
        return []

    # NMS
    boxes_list = np.stack([x1, y1, x2, y2], axis=1).tolist()
    scores_list = max_scores.tolist()
    indices = cv2.dnn.NMSBoxes(boxes_list, scores_list, conf_threshold, 0.45)

    results = []
    for idx in indices:
        i = int(idx)
        results.append((
            int(class_ids[i]), float(max_scores[i]),
            float(x1[i]), float(y1[i]), float(x2[i]), float(y2[i])
        ))
    return results


def draw_detections(img, detections, show_labels=True):
    """在图像上绘制检测框."""
    for det in detections:
        cls_id, conf, x1, y1, x2, y2 = det
        name = COCO_CLASSES[cls_id] if cls_id < len(COCO_CLASSES) else f"cls_{cls_id}"

        # 颜色按类别
        np.random.seed(cls_id)
        color = tuple(int(c) for c in np.random.randint(0, 255, 3))

        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
        if show_labels:
            label = f"{name} {conf:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
            cv2.rectangle(img, (int(x1), int(y1) - th - 5),
                          (int(x1) + tw, int(y1)), color, -1)
            cv2.putText(img, label, (int(x1), int(y1) - 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
    return img


def main():
    args = parse_args()

    # 1. 加载 ONNX 模型
    print(f"Loading ONNX model: {args.model}")
    session = ort.InferenceSession(args.model, providers=['CPUExecutionProvider'])
    inp_name = session.get_inputs()[0].name
    print(f"  Input: {session.get_inputs()[0].shape}")
    print(f"  Providers: {session.get_providers()}")
    print()

    # 2. 打开摄像头
    cap = cv2.VideoCapture(args.camera, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)

    actual_w = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    actual_h = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    actual_fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"Camera: {actual_w:.0f}x{actual_h:.0f} @ {actual_fps:.1f} FPS")

    if not cap.isOpened():
        print("ERROR: 无法打开摄像头!")
        return

    # 3. 预热
    print("Warming up...")
    for _ in range(5):
        ret, frame = cap.read()
        if ret:
            blob, s, dx, dy = preprocess(frame, args.imgsz)
            _ = session.run(None, {inp_name: blob})
    print("Ready!\n")

    # 4. 可选：保存视频
    writer = None
    if args.save:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(args.save, fourcc, 15.0,
                                 (int(actual_w), int(actual_h)))

    # 5. 主循环
    show_labels = True
    t_fps = time.time()
    frame_count = 0
    latencies = []

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                print("Frame read failed")
                continue

            # 防止 V4L2 缓冲区被覆盖 + 跳过明显损坏的帧
            frame = frame.copy()
            if not is_frame_valid(frame):
                continue

            # 预处理 (使用拷贝后的帧)
            t0 = time.perf_counter()
            blob, scale, pad_x, pad_y = preprocess(frame, args.imgsz)

            # ONNX 推理
            t1 = time.perf_counter()
            outputs = session.run(None, {inp_name: blob})

            # 后处理
            t2 = time.perf_counter()
            detections = postprocess(
                outputs, scale, pad_x, pad_y,
                int(actual_w), int(actual_h), args.imgsz, args.conf
            )
            t3 = time.perf_counter()

            pre_ms = (t1 - t0) * 1000
            infer_ms = (t2 - t1) * 1000
            post_ms = (t3 - t2) * 1000
            total_ms = (t3 - t0) * 1000
            latencies.append(total_ms)
            frame_count += 1

            # 绘制 (draw_detections 就地修改，不需返回值)
            annotated = frame.copy()
            draw_detections(annotated, detections, show_labels)

            # FPS 叠加
            if args.fps:
                fps_str = f"FPS: {1.0 / (time.time() - t_fps):.1f}" if time.time() > t_fps else "FPS: --"
                t_fps = time.time()
                cv2.putText(annotated, fps_str, (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

            # 延迟 HUD
            if total_ms < 100:
                color = (0, 255, 0)  # 绿
            elif total_ms < 200:
                color = (0, 255, 255)  # 黄
            else:
                color = (0, 0, 255)  # 红
            hud = f"Pre:{pre_ms:.0f} Inf:{infer_ms:.0f} Post:{post_ms:.0f} Tot:{total_ms:.0f}ms"
            cv2.putText(annotated, hud, (10, int(actual_h) - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

            # 检测统计
            info = f"[{len(detections)}] " + ", ".join(f"{COCO_CLASSES[d[0]]} {d[1]:.2f}" for d in detections[:5])
            cv2.putText(annotated, info, (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)

            cv2.imshow("YOLOv8 Live Detection", annotated)

            if writer:
                writer.write(annotated)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:  # q 或 ESC
                break
            elif key == ord('c'):
                show_labels = not show_labels
                print(f"Labels: {'ON' if show_labels else 'OFF'}")
            elif key == ord('s'):
                filename = f"screenshot_{time.strftime('%Y%m%d_%H%M%S')}.jpg"
                cv2.imwrite(filename, annotated)
                print(f"Saved: {filename}")

    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()

        if latencies:
            avg = np.mean(latencies)
            print(f"\n{'='*50}")
            print(f"Frames processed: {len(latencies)}")
            print(f"Avg latency: {avg:.1f}ms")
            print(f"Min latency: {np.min(latencies):.1f}ms")
            print(f"Max latency: {np.max(latencies):.1f}ms")
            print(f"Avg FPS:     {1000.0/avg:.1f}")


if __name__ == "__main__":
    main()
