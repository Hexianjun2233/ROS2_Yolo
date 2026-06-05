#!/usr/bin/env python3
"""
跟踪 ID 切换分析脚本

从 rosbag 中读取 /tracking/tracks，分析:
  1. 总帧数 / 活跃轨迹数
  2. 轨迹 ID 生命周期 (出现 → 消失)
  3. ID 切换次数: 当一条轨迹消失后短时间内有新轨迹在同一区域出现
  4. 丢失重获次数: 轨迹消失 >3s 后重新出现 (应触发 ID 切换)

用法:
  python3 scripts/analyze_tracks.py <bag_path>

依赖:
  pip install rosbags  (或使用 ros2 bag 的 Python API)
"""

import argparse
import sys
from collections import defaultdict
from pathlib import Path

# ── 尝试导入 rosbags (独立于 ROS2 环境) ──────────────────────────────
try:
    from rosbags.rosbag2 import Reader
    from rosbags.typesys import Stores, get_typestore
    HAS_ROSBAGS = True
except ImportError:
    HAS_ROSBAGS = False


def iou(bbox_a, bbox_b):
    """计算归一化坐标下的 IoU (Intersection over Union).

    bbox 格式: [x1, y1, x2, y2] (归一化 0~1)
    """
    x1 = max(bbox_a[0], bbox_b[0])
    y1 = max(bbox_a[1], bbox_b[1])
    x2 = min(bbox_a[2], bbox_b[2])
    y2 = min(bbox_a[3], bbox_b[3])

    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, bbox_a[2] - bbox_a[0]) * max(0.0, bbox_a[3] - bbox_a[1])
    area_b = max(0.0, bbox_b[2] - bbox_b[0]) * max(0.0, bbox_b[3] - bbox_b[1])
    union = area_a + area_b - inter

    return inter / union if union > 1e-12 else 0.0


def analyze_tracks(bag_path: str):
    """
    分析 rosbag 中的跟踪数据。

    思路:
      1. 遍历每帧 /tracking/tracks
      2. 记录每条轨迹的时间线: {track_id: [(t_ns, bbox_xyxy), ...]}
      3. ID 切换检测:
         - 找出已终止的轨迹 (最后出现时间 t_end)
         - 找出新出现的轨迹 (首次出现时间 t_start)
         - 如果 t_start 在 (t_end, t_end + 4s] 内，
           且新轨迹首帧 bbox 与旧轨迹末帧 bbox IoU > 0.3，
           则为一次 ID 切换
      4. 丢失重获检测:
         - 同一 track_id 连续消失时间 > 3s 后又出现 → 触发告警
           (正常应切换 ID，不应出现同 ID 重获)
    """
    print(f"\n{'='*60}")
    print(f"  ByteTrack 跟踪 ID 切换分析")
    print(f"  Bag: {bag_path}")
    print(f"{'='*60}\n")

    # ── 解析 record ─────────────────────────────────────────────────
    frames = _read_bag(bag_path)
    if not frames:
        print("ERROR: No /tracking/tracks messages found in bag!")
        return

    print(f"Total frames with tracks: {len(frames)}")

    # ── 构建轨迹时间线 ──────────────────────────────────────────────
    # timeline: {track_id: [(t_ns, bbox_xyxy), ...]} 按时间排序
    timeline = defaultdict(list)
    all_t_ids = set()

    for t_ns, tracks in frames:
        for t in tracks:
            tid = t['track_id']
            bbox = t['bbox_xyxy']
            timeline[tid].append((t_ns, bbox))
            all_t_ids.add(tid)

    print(f"Total unique track IDs: {len(all_t_ids)}")

    # 按时间排序每条轨迹
    for tid in timeline:
        timeline[tid].sort(key=lambda x: x[0])

    # ── 统计轨迹生命周期 ────────────────────────────────────────────
    print(f"\n{'─'*60}")
    print(f"  Track Lifecycle Summary (top 20 by duration)")
    print(f"{'─'*60}")
    print(f"{'ID':>5s}  {'Start (s)':>10s}  {'End (s)':>10s}  {'Dur (s)':>8s}  {'Frames':>7s}")
    print(f"{'─'*55}")

    lifecycles = []
    for tid, events in timeline.items():
        t0_ns = events[0][0]
        t1_ns = events[-1][0]
        dur_s = (t1_ns - t0_ns) / 1e9
        n_frames = len(events)
        lifecycles.append((tid, t0_ns / 1e9, t1_ns / 1e9, dur_s, n_frames))

    lifecycles.sort(key=lambda x: x[3], reverse=True)
    for tid, t0, t1, dur, n in lifecycles[:20]:
        print(f"{tid:5d}  {t0:10.2f}  {t1:10.2f}  {dur:8.2f}  {n:7d}")

    if len(lifecycles) > 20:
        print(f"  ... and {len(lifecycles) - 20} more tracks")

    # ── ID 切换检测 ─────────────────────────────────────────────────
    print(f"\n{'─'*60}")
    print(f"  ID Switch Detection")
    print(f"  (new track appears near where an old track just vanished)")
    print(f"{'─'*60}")

    # 对每条已终止轨迹，查找是否在其消失后很快有新轨迹出现在相近位置
    MAX_GAP_NS = 4_000_000_000   # 4 秒内
    IOU_THRESHOLD = 0.3          # 空间重叠阈值

    id_switches = []

    for tid_old, events_old in timeline.items():
        t_end_ns = events_old[-1][0]
        bbox_end = events_old[-1][1]

        for tid_new, events_new in timeline.items():
            if tid_new == tid_old:
                continue
            t_start_ns = events_new[0][0]

            # 新轨迹必须在旧轨迹结束后出现
            if t_start_ns <= t_end_ns:
                continue
            # 时间间隔限制
            if t_start_ns - t_end_ns > MAX_GAP_NS:
                continue

            bbox_start = events_new[0][1]
            overlap = iou(bbox_end, bbox_start)

            if overlap > IOU_THRESHOLD:
                gap_s = (t_start_ns - t_end_ns) / 1e9
                id_switches.append({
                    'old_id': tid_old,
                    'new_id': tid_new,
                    'gap_s': gap_s,
                    'iou': overlap,
                    't_end': t_end_ns / 1e9,
                    't_start': t_start_ns / 1e9,
                })

    # 去重 (同一对 old→new 可能因多帧检测到多次)
    seen_pairs = set()
    unique_switches = []
    for sw in id_switches:
        key = (sw['old_id'], sw['new_id'])
        if key not in seen_pairs:
            seen_pairs.add(key)
            unique_switches.append(sw)

    unique_switches.sort(key=lambda x: x['t_start'])

    if unique_switches:
        print(f"Found {len(unique_switches)} potential ID switch(es):")
        print(f"  {'Old ID':>7s} → {'New ID':>7s}  {'Gap(s)':>8s}  {'IoU':>6s}  {'End@':>8s}  {'Start@':>8s}")
        print(f"  {'─'*55}")
        for sw in unique_switches:
            print(
                f"  {sw['old_id']:7d} → {sw['new_id']:7d}  "
                f"{sw['gap_s']:8.2f}  {sw['iou']:6.2f}  "
                f"{sw['t_end']:8.2f}  {sw['t_start']:8.2f}"
            )
    else:
        print("No ID switches detected in the recorded data.")

    # ── 丢失重获分析 ─────────────────────────────────────────────────
    print(f"\n{'─'*60}")
    print(f"  Lost-Reacquire Analysis")
    print(f"  (same ID disappears >3s then reappears — should NOT happen)")
    print(f"{'─'*60}")

    LOST_THRESHOLD_NS = 3_000_000_000  # 3 秒

    reacquire_events = []
    for tid, events in timeline.items():
        max_gap_ns = 0
        max_gap_pair = None
        for i in range(len(events) - 1):
            gap = events[i + 1][0] - events[i][0]
            if gap > max_gap_ns:
                max_gap_ns = gap
                max_gap_pair = (events[i], events[i + 1])

        if max_gap_ns > LOST_THRESHOLD_NS:
            gap_s = max_gap_ns / 1e9
            # 前后 IoU
            iou_val = iou(max_gap_pair[0][1], max_gap_pair[1][1])
            reacquire_events.append({
                'track_id': tid,
                'gap_s': gap_s,
                'iou': iou_val,
                't_before': max_gap_pair[0][0] / 1e9,
                't_after': max_gap_pair[1][0] / 1e9,
            })

    if reacquire_events:
        print(f"WARNING: {len(reacquire_events)} track(s) had gaps > 3s with SAME ID!")
        print(f"  (This means max_lost was too large — ID should have switched)")
        print(f"  {'Track ID':>9s}  {'Gap(s)':>8s}  {'IoU':>6s}  {'Before@':>8s}  {'After@':>8s}")
        print(f"  {'─'*50}")
        for r in reacquire_events:
            print(
                f"  {r['track_id']:9d}  {r['gap_s']:8.2f}  "
                f"{r['iou']:6.2f}  {r['t_before']:8.2f}  {r['t_after']:8.2f}"
            )
    else:
        print("OK: No lost-reacquire events found (>3s gap with same ID).")
        print("    Lost-reacquire logic is working correctly.")

    # ── 摘要 ────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  Summary")
    print(f"{'='*60}")
    print(f"  Total frames analyzed:     {len(frames)}")
    print(f"  Total unique track IDs:    {len(all_t_ids)}")
    print(f"  ID switches detected:      {len(unique_switches)}")
    print(f"  Lost-reacquire violations: {len(reacquire_events)}")
    print(f"{'='*60}\n")


def _register_vision_msgs(typestore):
    """将 vision_msgs 自定义类型注册到 rosbags typestore。"""
    from pathlib import Path
    from rosbags.typesys.idl import get_types_from_idl

    vision_dir = Path('/opt/ros/humble/share/vision_msgs/msg')
    idl_content = ''
    for idl_file in sorted(vision_dir.glob('*.idl')):
        idl_content += idl_file.read_text() + '\n'
    types = get_types_from_idl(idl_content)
    typestore.register(types)


def _read_bag(bag_path: str):
    """
    读取 rosbag，提取 /tracking/tracks 消息。

    Returns:
        list of (t_ns, tracks):
            tracks = [{'track_id': int, 'bbox_xyxy': [x1,y1,x2,y2]}, ...]
    """
    if not HAS_ROSBAGS:
        print("ERROR: 'rosbags' package not installed.")
        print("Install: pip install rosbags")
        sys.exit(1)

    bag_path = str(Path(bag_path).resolve())

    # 初始化 typestore，注册 vision_msgs 自定义类型
    typestore = get_typestore(Stores.ROS2_HUMBLE)
    _register_vision_msgs(typestore)

    frames = []

    with Reader(bag_path) as reader:
        # 查找 /tracking/tracks topic
        connections = [c for c in reader.connections
                       if c.topic == '/tracking/tracks']
        if not connections:
            print(f"No /tracking/tracks topic found in bag.")
            print(f"Available topics: {[c.topic for c in reader.connections]}")
            return []

        for connection, timestamp, rawdata in reader.messages(
                connections=connections):
            msg = typestore.deserialize_cdr(rawdata, connection.msgtype)

            t_ns = timestamp  # rosbags timestamp is in ns

            tracks = []
            for d2d in msg.detections:
                cx = d2d.bbox.center.position.x
                cy = d2d.bbox.center.position.y
                w = d2d.bbox.size_x
                h = d2d.bbox.size_y

                x1 = cx - w / 2.0
                y1 = cy - h / 2.0
                x2 = cx + w / 2.0
                y2 = cy + h / 2.0

                track_id = int(d2d.id) if d2d.id else 0

                tracks.append({
                    'track_id': track_id,
                    'bbox_xyxy': [x1, y1, x2, y2],
                })

            frames.append((t_ns, tracks))

    return frames


# ── 入口 ──────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description='Analyze ByteTrack ID switches from rosbag'
    )
    parser.add_argument(
        'bag_path',
        help='Path to the rosbag directory (e.g., bags/tracking_demo_20260604_120000)'
    )
    args = parser.parse_args()

    if not Path(args.bag_path).exists():
        print(f"ERROR: Bag path not found: {args.bag_path}")
        sys.exit(1)

    analyze_tracks(args.bag_path)


if __name__ == '__main__':
    main()
