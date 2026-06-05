#!/usr/bin/env python3
"""
YOLOv8 推理验证脚本 —— 在一张测试图片上运行推理，验证模型是否正常工作。

用法:
    python3 test_yolo_inference.py                # 用内置测试图
    python3 test_yolo_inference.py /path/to/img   # 用自定义图片
"""

import sys
import time
import cv2
import numpy as np
from ultralytics import YOLO

# COCO 类别名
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


def make_test_image():
    """生成一张 640x480 测试图 (彩色块模拟场景)."""
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    # 天空
    img[0:200, :] = [200, 180, 150]
    # 草地
    img[200:480, :] = [50, 150, 50]
    # 一些色块代表物体
    cv2.rectangle(img, (100, 250), (180, 400), [200, 200, 200], -1)  # 灰色物体
    cv2.rectangle(img, (350, 300), (480, 430), [100, 100, 255], -1)  # 红色物体
    cv2.rectangle(img, (500, 200), (580, 300), [50, 50, 200], -1)    # 蓝色物体
    cv2.putText(img, "YOLOv8 Test Image", (150, 100),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    return img


def main():
    img_path = sys.argv[1] if len(sys.argv) > 1 else None

    print("=" * 60)
    print("YOLOv8n 推理验证")
    print("=" * 60)

    # 加载模型 (首次会自动下载 yolov8n.pt)
    print("\n[1] 加载 YOLOv8n 模型...")
    t0 = time.time()
    model = YOLO('yolov8n.pt')
    print(f"    加载完成, 耗时 {time.time() - t0:.1f}s")

    # 准备图片
    if img_path:
        img = cv2.imread(img_path)
        print(f"\n[2] 读取图片: {img_path}")
    else:
        img = make_test_image()
        print("\n[2] 使用内置测试图片 (640x480)")

    if img is None:
        print("读取图片失败!")
        return
    print(f"    尺寸: {img.shape[1]}x{img.shape[0]}")

    # 推理
    print("\n[3] 运行推理 (5 次取平均)...")
    times = []
    for i in range(5):
        t = time.perf_counter()
        results = model(img, conf=0.4, verbose=False)
        dt = (time.perf_counter() - t) * 1000
        times.append(dt)
        if i == 0:
            detections = results[0]
            n_objs = len(detections.boxes)
            print(f"    第 1 次: {dt:.1f}ms, 检测到 {n_objs} 个物体")
    avg = sum(times) / len(times)
    print(f"    平均推理延迟: {avg:.1f}ms")
    print(f"    最小/最大: {min(times):.1f} / {max(times):.1f}ms")

    # 绘制结果
    annotated = results[0].plot()

    # 打印检测结果
    print(f"\n[4] 检测结果 ({len(detections.boxes)} 个物体):")
    print(f"    {'类别':12s} {'置信度':8s} {'坐标 (x1,y1,x2,y2)':30s}")
    print(f"    {'-'*50}")
    for box in detections.boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        name = COCO_CLASSES[cls_id] if cls_id < len(COCO_CLASSES) else f"cls_{cls_id}"
        print(f"    {name:12s} {conf:.3f}    ({x1:6.1f},{y1:6.1f},{x2:6.1f},{y2:6.1f})")

    # 保存结果
    out_path = '/home/youlv/ros2/yolo_test_result.jpg'
    cv2.imwrite(out_path, annotated)
    print(f"\n[5] 结果已保存: {out_path}")

    # 性能评估
    print(f"\n[6] 性能评估:")
    if avg < 100:
        print(f"    ✅ 平均延迟 {avg:.1f}ms < 100ms (目标达成!)")
    elif avg < 200:
        print(f"    ⚠️  平均延迟 {avg:.1f}ms, 略高于 100ms 目标")
    else:
        print(f"    ❌ 平均延迟 {avg:.1f}ms, 需要优化 (考虑 GPU 或更小的模型)")

    print("=" * 60)


if __name__ == '__main__':
    main()
