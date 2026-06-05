# ROS2 YOLOv8 + ByteTrack 多目标跟踪

基于 YOLOv8 ONNX Runtime 目标检测 + ByteTrack（卡尔曼滤波 + 匈牙利匹配）多目标跟踪的 ROS2 完整管线。

## 数据流

```
┌──────────────┐     ┌────────────────┐     ┌──────────────────┐     ┌───────────────────────┐
│  camera      │────▶│  yolo_detector │────▶│  tracking_node   │────▶│  tracking_visualizer  │
│  /camera/    │     │  /detection/   │     │  /tracking/      │     │  /tracking/           │
│  image_raw/  │     │  bbox          │     │  tracks          │     │  image_annotated      │
│  compressed  │     │                │     │                  │     │  (彩色框 + track_id)   │
└──────────────┘     └────────────────┘     └──────────────────┘     └───────────────────────┘
        │                      │                      │
  JPEG 压缩              检测框 + 置信度          track_id + bbox
  30fps                   ONNX Runtime              Kalman + ByteTrack
```

## 环境要求

- Ubuntu 22.04
- ROS2 Humble
- Python 3.10
- USB 摄像头 / Droidcam 虚拟摄像头

### Python 依赖

```bash
pip3 install opencv-python numpy onnxruntime scipy cv_bridge ultralytics rosbags
```

## 文件结构

```
src/my_service_pkg/
├── my_service_pkg/
│   ├── camera_publisher.py       # 摄像头节点 (raw + compressed JPEG)
│   ├── yolo_detector.py          # YOLOv8 ONNX 检测节点
│   ├── byte_tracker.py           # ByteTrack 核心算法 (Kalman + Hungarian)
│   ├── tracking_node.py          # 跟踪节点 (订阅检测, 输出 tracks)
│   ├── tracking_visualizer.py    # 可视化节点 (彩色框 + track_id)
│   ├── service_node.py           # ROS2 Service 示例
│   └── client_node.py            # ROS2 Client 示例
├── launch/
│   ├── yolo_demo.launch.py       # 完整检测+跟踪管线
│   └── camera_demo.launch.py     # 仅摄像头 + image_transport
├── config/
│   └── camera_params.yaml        # 摄像头参数 (usb_cam)
├── scripts/
│   ├── record_tracking_bag.sh    # 录制 60s rosbag
│   └── analyze_tracks.py         # ID 稳定性分析
├── setup.py
└── package.xml
```

## 节点说明

### 1. camera_publisher — 摄像头发布

| 发布话题 | 类型 | QoS |
|---|---|---|
| `/camera/image_raw` | `sensor_msgs/Image` | BEST_EFFORT |
| `/camera/image_raw/compressed` | `sensor_msgs/CompressedImage` (JPEG) | RELIABLE |

参数：`width`, `height`, `fps`, `device`, `jpeg_quality`

### 2. yolo_detector — YOLOv8 检测

| 订阅 | 发布 |
|---|---|
| `/camera/image_raw/compressed` | `/detection/bbox`, `/detection/image_annotated` |

参数：

| 参数 | 默认值 | 说明 |
|---|---|---|
| `model_path` | `best.onnx` | ONNX 模型路径 |
| `conf_threshold` | 0.4 | 检测置信度阈值 |
| `imgsz` | 416 | 输入尺寸 |

支持 ESP32 类 COCO 模型和单类微调模型，自动从 ONNX 输出 shape 推断类别数。

### 3. tracking_node — ByteTrack 跟踪

| 订阅 | 发布 |
|---|---|
| `/detection/bbox` | `/tracking/tracks` |

核心算法：8 状态 Kalman 滤波器 + ByteTrack 两阶段匹配 + 匈牙利算法。

参数：

| 参数 | 默认值 | 说明 |
|---|---|---|
| `track_high_thresh` | 0.5 | 高分检测阈值 |
| `track_low_thresh` | 0.1 | 低分检测阈值 |
| `high_match_thresh` | 0.7 | 首次 IoU 匹配阈值 |
| `low_match_thresh` | 0.3 | 二次 IoU 匹配阈值 |
| `max_lost` | 30 | 最大丢失帧数 (~1s @30fps) |
| `min_hits` | 1 | 确认最少命中帧数 |

### 4. tracking_visualizer — 可视化

| 订阅 | 发布 |
|---|---|
| `/camera/image_raw/compressed` 或 `/camera/image_raw` | `/tracking/image_annotated` |

特性：
- 60 种高区分度颜色（HSV 黄金角分布）
- 抗闪烁：track 消失 500ms 内保持展示
- 兼容 raw + compressed 两种输入

## 快速启动

### 编译

```bash
cd ~/ros2
source /opt/ros/humble/setup.bash
colcon build --packages-select my_service_pkg --symlink-install
source install/setup.bash
```

### 启动完整管线

```bash
cd ~/ros2
source install/setup.bash
ros2 launch my_service_pkg yolo_demo.launch.py
```

### 查看画面

```bash
# 检测画面
ros2 run rqt_image_view rqt_image_view /detection/image_annotated

# 跟踪画面
ros2 run rqt_image_view rqt_image_view /tracking/image_annotated
```

## 使用自训练模型

```bash
cd ~/self_train_yolo
source venv/bin/activate

# 导出 ONNX
python -c "
from ultralytics import YOLO
model = YOLO('runs/detect/esp32_finetune/weights/best.pt')
model.export(format='onnx', imgsz=416, opset=12, simplify=True)
"

# 修改 yolo_demo.launch.py 中的 model_path:
# 'model_path': '/home/youlv/self_train_yolo/runs/detect/esp32_finetune/weights/best.onnx',
```

## rosbag 录制与回放

### 录制 60s

```bash
# 终端 1: 启动管线
cd ~/ros2 && source install/setup.bash
ros2 launch my_service_pkg yolo_demo.launch.py

# 终端 2: 录制
cd ~/ros2 && source install/setup.bash
bash src/my_service_pkg/scripts/record_tracking_bag.sh 60
```

录制话题：`/tracking/image_annotated` + `/tracking/tracks` + `/detection/bbox`

输出位置：`~/ros2/bags/tracking_demo_<timestamp>/`

### 回放

```bash
cd ~/ros2 && source install/setup.bash
ros2 bag play ~/ros2/bags/tracking_demo_XXXX --loop
```

### 查看回放画面

```bash
ros2 run rqt_image_view rqt_image_view /tracking/image_annotated
```

## ID 稳定性分析

```bash
cd ~/ros2
python3 src/my_service_pkg/scripts/analyze_tracks.py ~/ros2/bags/tracking_demo_XXXX
```

报告内容：

| 指标 | 说明 |
|---|---|
| Total frames analyzed | 有 track 的总帧数 |
| Total unique track IDs | 唯一 ID 数量 |
| Track Lifecycle | 每条轨迹存活时长和帧数 |
| ID switches detected | ID 切换次数（旧 ID 消失 → 新 ID 出现在相近位置） |
| Lost-reacquire violations | 丢失重获违规次数（同 ID 消失 >3s 后又出现，应为 0） |

### 评估标准

- **Lost-reacquire violations = 0** ✓ 目标离开 3s 后重新进入，ID 正确切换
- **ID switches** 属于正常现象：目标临时被遮挡或出画面后重入，max_lost 超时后自然切换

## 算法说明

### ByteTrack 两阶段匹配

```
每帧执行:
1. 按置信度拆分为 high(≥0.5) / low(0.1~0.5) 两组
2. 所有轨迹 Kalman 预测
3. 第一关联: high dets ↔ all tracks (IoU 阈值高)
4. 第二关联: low dets  ↔ unmatched tracks (IoU 阈值低)
5. 未匹配 high → 新建 tentative 轨迹
6. 未匹配轨迹 → mark_lost
7. lost_count > max_lost → 删除轨迹
8. 返回已确认且活跃的轨迹
```

### Kalman 滤波器

- 8 状态: `[cx, cy, w, h, vx, vy, vw, vh]`
- 恒定速度模型
- 过程噪声 Q = 0.001（位置）/ 0.00001（速度）
- 观测噪声 R = 0.05

### 轨迹状态机

```
tentative → (hit_streak ≥ min_hits) → confirmed
任意状态 → (lost_count > max_lost) → deleted
```

## 已知问题 & 参数调优

| 症状 | 原因 | 解决 |
|---|---|---|
| `/tracking/image_annotated` 无画面 | 话题 QoS 不匹配 / 节点崩溃 / 只订阅 compressed 但 bag 只有 raw | 检查日志，visualizer 已兼容双通道 |
| 框颜色频繁变化 (闪烁) | track_id 每帧切换 | 降低 Kalman Q/R，提高 match_thresh，min_hits=1 |
| 无跟踪框有检测框 | track_high_thresh 高于检测置信度 | 降低 track_high_thresh 或提高 conf_threshold |
| 离开再回来 ID 没变 | max_lost 过大 | max_lost ≤ 30 帧 (1s @30fps)，离 3s 后必换 |

## 参考

- ByteTrack: [arxiv.org/abs/2110.06864](https://arxiv.org/abs/2110.06864)
- YOLOv8: [github.com/ultralytics/ultralytics](https://github.com/ultralytics/ultralytics)
- vision_msgs: [github.com/ros-perception/vision_msgs](https://github.com/ros-perception/vision_msgs)
