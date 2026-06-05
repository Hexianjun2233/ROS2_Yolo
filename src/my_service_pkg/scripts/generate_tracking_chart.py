#!/usr/bin/env python3
"""
生成跟踪 ID 稳定性分析图表，可直接插入 Word。

用法:
    python3 scripts/generate_tracking_chart.py ~/ros2/bags/tracking_demo_XXXX
输出:
    tracking_report.png  — 跟踪 ID 稳定性分析图 (300 DPI)
"""

import argparse
import sys
from pathlib import Path
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import matplotlib.ticker as ticker

# ── rosbags ──────────────────────────────────────────────────────
from rosbags.rosbag2 import Reader
from rosbags.typesys import Stores, get_typestore
from rosbags.typesys.idl import get_types_from_idl


def register_vision_msgs(typestore):
    vision_dir = Path('/opt/ros/humble/share/vision_msgs/msg')
    idl_content = ''
    for idl_file in sorted(vision_dir.glob('*.idl')):
        idl_content += idl_file.read_text() + '\n'
    types = get_types_from_idl(idl_content)
    typestore.register(types)


def iou(bbox_a, bbox_b):
    x1 = max(bbox_a[0], bbox_b[0])
    y1 = max(bbox_a[1], bbox_b[1])
    x2 = min(bbox_a[2], bbox_b[2])
    y2 = min(bbox_a[3], bbox_b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, bbox_a[2] - bbox_a[0]) * max(0.0, bbox_a[3] - bbox_a[1])
    area_b = max(0.0, bbox_b[2] - bbox_b[0]) * max(0.0, bbox_b[3] - bbox_b[1])
    union = area_a + area_b - inter
    return inter / union if union > 1e-12 else 0.0


def analyze_bag(bag_path: str):
    """分析 bag，返回所有统计数据。"""
    typestore = get_typestore(Stores.ROS2_HUMBLE)
    register_vision_msgs(typestore)

    # 读取 /tracking/tracks
    timeline = defaultdict(list)
    frame_count = 0
    with Reader(bag_path) as reader:
        connections = [c for c in reader.connections if c.topic == '/tracking/tracks']
        for connection, timestamp, rawdata in reader.messages(connections=connections):
            msg = typestore.deserialize_cdr(rawdata, connection.msgtype)
            frame_count += 1
            for d2d in msg.detections:
                cx = d2d.bbox.center.position.x
                cy = d2d.bbox.center.position.y
                w = d2d.bbox.size_x
                h = d2d.bbox.size_y
                x1 = cx - w / 2.0
                y1 = cy - h / 2.0
                x2 = cx + w / 2.0
                y2 = cy + h / 2.0
                tid = int(d2d.id) if d2d.id else 0
                timeline[tid].append((timestamp, [x1, y1, x2, y2]))

    for tid in timeline:
        timeline[tid].sort(key=lambda x: x[0])

    # 轨迹生命周期
    lifecycles = []
    for tid, events in timeline.items():
        t0 = events[0][0]
        t1 = events[-1][0]
        dur = (t1 - t0) / 1e9
        n = len(events)
        lifecycles.append({'id': tid, 'start_s': t0 / 1e9, 'end_s': t1 / 1e9, 'dur_s': dur, 'frames': n})
    lifecycles.sort(key=lambda x: x['dur_s'], reverse=True)

    # ID 切换检测
    MAX_GAP_NS = 4_000_000_000
    IOU_THRESHOLD = 0.3
    id_switches = []
    for tid_old, events_old in timeline.items():
        t_end = events_old[-1][0]
        bbox_end = events_old[-1][1]
        for tid_new, events_new in timeline.items():
            if tid_new == tid_old:
                continue
            t_start = events_new[0][0]
            if t_start <= t_end or t_start - t_end > MAX_GAP_NS:
                continue
            overlap = iou(bbox_end, events_new[0][1])
            if overlap > IOU_THRESHOLD:
                id_switches.append({'old': tid_old, 'new': tid_new, 'gap_s': (t_start - t_end) / 1e9, 'iou': overlap})
    # 去重
    seen = set()
    unique_switches = []
    for sw in id_switches:
        k = (sw['old'], sw['new'])
        if k not in seen:
            seen.add(k)
            unique_switches.append(sw)

    # 丢失重获检测
    LOST_THRESHOLD_NS = 3_000_000_000
    violations = []
    for tid, events in timeline.items():
        for i in range(len(events) - 1):
            gap = events[i + 1][0] - events[i][0]
            if gap > LOST_THRESHOLD_NS:
                violations.append({'id': tid, 'gap_s': gap / 1e9})
                break

    return {
        'total_frames': frame_count,
        'unique_ids': len(timeline),
        'lifecycles': lifecycles,
        'switches': unique_switches,
        'violations': violations,
    }


def generate_chart(data: dict, output_path: str):
    """生成专业图表并保存到 output_path。"""
    # ── 中文字体 ──────────────────────────────────────────────────
    plt.rcParams['font.family'] = 'sans-serif'
    # 尝试多个中文字体
    for font in ['WenQuanYi Micro Hei', 'Noto Sans CJK SC', 'SimHei', 'WenQuanYi Zen Hei',
                  'DejaVu Sans', 'Arial']:
        try:
            plt.rcParams['font.sans-serif'] = [font]
            break
        except Exception:
            continue
    plt.rcParams['axes.unicode_minus'] = False

    fig = plt.figure(figsize=(16, 10), dpi=300)
    fig.suptitle('ByteTrack Multi-Object Tracking - ID Stability Report',
                 fontsize=16, fontweight='bold', y=0.99)

    # ── 色板 ──────────────────────────────────────────────────────
    C_BLUE = '#2563EB'
    C_GREEN = '#16A34A'
    C_ORANGE = '#EA580C'
    C_RED = '#DC2626'
    C_GRAY = '#6B7280'
    C_LIGHT = '#F3F4F6'

    # ═══════════════════════════════════════════════════════════════
    # 左上: 关键指标卡片
    # ═══════════════════════════════════════════════════════════════
    ax_metrics = fig.add_axes([0.05, 0.55, 0.28, 0.40])
    ax_metrics.axis('off')

    cards = [
        ('Total Frames', f'{data["total_frames"]:,}', C_BLUE),
        ('Unique IDs', str(data['unique_ids']), C_GREEN),
        ('ID Switches', str(len(data['switches'])), C_ORANGE),
        ('Lost-Reacquire Violations', str(len(data['violations'])),
         C_RED if data['violations'] else C_GREEN),
    ]

    for i, (label, value, color) in enumerate(cards):
        y_top = 0.92 - i * 0.21
        # label
        ax_metrics.text(0.05, y_top, label, transform=ax_metrics.transAxes,
                         fontsize=9, color=C_GRAY, va='top')
        # value (with clear separation below label)
        ax_metrics.text(0.05, y_top - 0.07, value, transform=ax_metrics.transAxes,
                         fontsize=22, color=color, fontweight='bold', va='top')

    # ═══════════════════════════════════════════════════════════════
    # 右上: 轨迹时长瀑布图 (Top 15)
    # ═══════════════════════════════════════════════════════════════
    ax_bars = fig.add_axes([0.35, 0.10, 0.62, 0.84])
    top = data['lifecycles'][:15]
    ids = [str(lc['id']) for lc in top]
    durs = [lc['dur_s'] for lc in top]
    colors = []
    for lc in top:
        if lc['dur_s'] > 20:
            colors.append(C_GREEN)
        elif lc['dur_s'] > 5:
            colors.append(C_BLUE)
        else:
            colors.append(C_ORANGE)

    bars = ax_bars.barh(range(len(ids)), durs, color=colors, height=0.7, edgecolor='white', linewidth=0.5)
    ax_bars.set_yticks(range(len(ids)))
    ax_bars.set_yticklabels([f'ID #{i}' for i in ids], fontsize=9)
    ax_bars.invert_yaxis()
    ax_bars.set_xlabel('Duration (seconds)', fontsize=11, color=C_GRAY)
    ax_bars.set_title('Track Duration (Top 15)', fontsize=11, fontweight='bold', loc='left', pad=6)
    ax_bars.grid(axis='x', alpha=0.3, linewidth=0.5)
    ax_bars.spines['top'].set_visible(False)
    ax_bars.spines['right'].set_visible(False)

    # 数值标签
    for bar, dur in zip(bars, durs):
        ax_bars.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2,
                      f'{dur:.1f}s', va='center', fontsize=8, color=C_GRAY)

    # 图例
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor=C_GREEN, markersize=10, label='Stable (>20s)'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor=C_BLUE, markersize=10, label='Medium (5-20s)'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor=C_ORANGE, markersize=10, label='Short (<5s)'),
    ]
    ax_bars.legend(handles=legend_elements, loc='lower right', fontsize=9, framealpha=0.9)

    # ═══════════════════════════════════════════════════════════════
    # 左下: ID 切换详情
    # ═══════════════════════════════════════════════════════════════
    ax_switch = fig.add_axes([0.05, 0.10, 0.26, 0.55])
    ax_switch.axis('off')
    ax_switch.set_title('ID Switch Details', fontsize=11, fontweight='bold', loc='left', pad=6)

    if data['switches']:
        y = 0.88
        for sw in data['switches']:
            ax_switch.text(0.02, y,
                            f'ID {sw["old"]} → ID {sw["new"]}\n'
                            f'{sw["gap_s"]:.1f}s gap, IoU={sw["iou"]:.2f}',
                            transform=ax_switch.transAxes, fontsize=9, color=C_GRAY,
                            va='top', linespacing=1.5)
            y -= 0.14
    else:
        ax_switch.text(0.02, 0.88, 'No switches detected', transform=ax_switch.transAxes,
                        fontsize=10, color=C_GREEN, va='top')

    # ═══════════════════════════════════════════════════════════════
    # 底部注释
    # ═══════════════════════════════════════════════════════════════
    fig.text(0.02, 0.02,
             f'ByteTrack Algorithm | Kalman Filter (8-state CV) + Hungarian Matching | '
             f'Generated from rosbag analysis',
             fontsize=7, color='#9CA3AF')

    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.close()
    print(f'Chart saved: {output_path}')


def main():
    parser = argparse.ArgumentParser(description='Generate tracking ID stability chart')
    parser.add_argument('bag_path', help='Path to rosbag directory')
    parser.add_argument('-o', '--output', default='tracking_report.png', help='Output image path')
    args = parser.parse_args()

    bag_path = str(Path(args.bag_path).resolve())
    if not Path(bag_path).exists():
        print(f'ERROR: Bag path not found: {bag_path}')
        sys.exit(1)

    print(f'Analyzing: {bag_path}')
    data = analyze_bag(bag_path)
    print(f'  Frames: {data["total_frames"]}, IDs: {data["unique_ids"]}, '
          f'Switches: {len(data["switches"])}, Violations: {len(data["violations"])}')

    output = str(Path(args.output).resolve())
    generate_chart(data, output)


if __name__ == '__main__':
    main()
