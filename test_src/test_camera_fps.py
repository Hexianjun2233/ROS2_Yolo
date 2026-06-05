#!/usr/bin/env python3
"""
摄像头帧率测试脚本 —— 用 OpenCV 直接读取摄像头，统计实际帧率。

用法:
    python3 test_camera_fps.py              # 默认 /dev/video0, 1280x720, 测试 100 帧
    python3 test_camera_fps.py 640 480 200  # 自定义分辨率和帧数
"""

import sys
import time
import cv2
import collections


def test_camera(device=0, width=1280, height=720, num_frames=100):
    """Open camera, capture frames, and measure actual FPS."""

    # 使用 V4L2 后端 (避免 GStreamer 兼容问题)
    cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
    if not cap.isOpened():
        print(f"❌ 无法打开摄像头 {device}")
        return

    # 设置分辨率
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FPS, 30)

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    actual_fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
    fourcc_str = "".join([chr((actual_fourcc >> 8 * i) & 0xFF) for i in range(4)])
    print(f"摄像头已打开: {actual_w}×{actual_h}, FOURCC={fourcc_str}")

    # 预热：扔掉前 10 帧（摄像头启动时帧率不稳定）
    print("预热中（丢弃前 10 帧）...")
    for _ in range(10):
        cap.read()

    # 采集帧并记录时间戳
    timestamps = []
    frame_sizes = []
    print(f"开始采集 {num_frames} 帧...")

    start = time.perf_counter()
    for i in range(num_frames):
        ret, frame = cap.read()
        if not ret:
            print(f"❌ 第 {i} 帧读取失败")
            break
        timestamps.append(time.perf_counter())
        frame_sizes.append(frame.nbytes)

    cap.release()

    if len(timestamps) < 2:
        print("❌ 帧数不足，无法统计")
        return

    elapsed = timestamps[-1] - timestamps[0]

    # ── 统计分析 ──
    intervals = [
        (timestamps[i] - timestamps[i - 1]) * 1000
        for i in range(1, len(timestamps))
    ]

    avg_interval = sum(intervals) / len(intervals)
    avg_fps = 1000.0 / avg_interval
    overall_fps = (len(timestamps) - 1) / (timestamps[-1] - timestamps[0])

    # 帧间隔分布（按 5ms 一个桶）
    hist = collections.Counter(int(i // 5) * 5 for i in intervals)

    print(f"""
┌─────────────────────────────────────────────┐
│           📊 摄像头帧率测试结果               │
├─────────────────────────────────────────────┤
│ 分辨率       │ {actual_w} × {actual_h}
│ 编码格式     │ {fourcc_str}
│ 测试帧数     │ {len(timestamps)}
│ 总耗时       │ {elapsed:.2f} s
│ 平均帧率     │ {avg_fps:.1f} fps  (按平均帧间隔)
│ 整体帧率     │ {overall_fps:.1f} fps  (按总时间)
│ 平均帧间隔   │ {avg_interval:.1f} ms
│ 最小帧间隔   │ {min(intervals):.1f} ms
│ 最大帧间隔   │ {max(intervals):.1f} ms
│ 帧间隔标准差 │ {sum((i - avg_interval)**2 for i in intervals) / len(intervals):.1f} ms
│ 单帧大小     │ {sum(frame_sizes) / len(frame_sizes) / 1024:.1f} KB  (平均)
├─────────────────────────────────────────────┤
│ 帧间隔分布 (ms):                             │
""")

    for ms in sorted(hist):
        bar = "█" * (hist[ms] * 40 // max(hist.values()))
        print(f"  {ms:4d}ms  {bar:40s} {hist[ms]} 帧")

    print("└─────────────────────────────────────────────┘")

    # 结论
    if avg_fps >= 28:
        print("✅ 帧率正常，接近标称 30fps")
    elif avg_fps >= 20:
        print("⚠️  帧率偏低 (20-28)，可能受 USB 带宽或 CPU 限制")
    elif avg_fps >= 8:
        print("🔸 帧率较低 (~10fps)，属于该廉价摄像头的硬件限制")
    else:
        print("❌ 帧率异常低")


if __name__ == "__main__":
    w = int(sys.argv[1]) if len(sys.argv) > 1 else 1280
    h = int(sys.argv[2]) if len(sys.argv) > 2 else 720
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 100
    test_camera(device=0, width=w, height=h, num_frames=n)
