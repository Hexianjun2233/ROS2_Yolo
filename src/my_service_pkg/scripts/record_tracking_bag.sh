#!/usr/bin/env bash
# ============================================================================
# 录制 tracking rosbag: 60 秒
#
# 用途: 录制标注画面 + 跟踪数据用于离线分析
# 录制主题:
#   /tracking/image_annotated  标注画面 (含彩色 track_id 框)
#   /tracking/tracks           跟踪结果 (含 track_id)
#   /detection/bbox            检测结果 (辅助对比)
#
# 用法:
#   1. 先启动 launch (终端 1):  ros2 launch my_service_pkg yolo_demo.launch.py
#   2. 再录制 (终端 2):        bash scripts/record_tracking_bag.sh
#
# 输出: tracking_demo_<timestamp>/
# ============================================================================

set -euo pipefail

# 录制时长 (秒)
DURATION=${1:-60}

# 输出目录 & 文件名
OUT_DIR="${HOME}/ros2/bags"
mkdir -p "${OUT_DIR}"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
BAG_NAME="tracking_demo_${TIMESTAMP}"

# 录制的话题
TOPICS=(
    /tracking/image_annotated
    /tracking/tracks
    /detection/bbox
)

echo "============================================"
echo " Rosbag Recording: ByteTrack Tracking Demo"
echo "============================================"
echo " Duration:  ${DURATION} seconds"
echo " Topics:   ${TOPICS[*]}"
echo " Output:   ${OUT_DIR}/${BAG_NAME}"
echo ""
echo " Make sure the launch file is running first!"
echo "============================================"
echo ""
echo "Recording starts in 3 seconds..."
sleep 3

# 录制 (ros2 bag record)
ros2 bag record \
    --output "${OUT_DIR}/${BAG_NAME}" \
    --max-bag-duration "${DURATION}" \
    "${TOPICS[@]}"

echo ""
echo "============================================"
echo " Recording complete!"
echo " Output: ${OUT_DIR}/${BAG_NAME}"
echo ""
echo " To replay & view:"
echo "   ros2 bag play ${OUT_DIR}/${BAG_NAME}"
echo ""
echo " To analyze ID switches:"
echo "   python3 scripts/analyze_tracks.py ${OUT_DIR}/${BAG_NAME}"
echo "============================================"
