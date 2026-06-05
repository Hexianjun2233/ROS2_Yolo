#!/usr/bin/env python3
"""
ByteTrack 多目标跟踪算法实现 (Kalman Filter + Hungarian Matching)

核心设计:
  - 8 状态 Kalman 滤波器: [cx, cy, w, h, vx, vy, vw, vh]
  - ByteTrack 两阶段关联策略:
      1. 高分检测框 ↔ 所有轨迹 (IoU 阈值高)
      2. 低分检测框 ↔ 未匹配轨迹 (IoU 阈值低)
  - 匈牙利算法 (scipy) 求最优匹配，无 scipy 时退化为贪心匹配
  - 丢失重获逻辑: lost_count > max_lost → 轨迹删除，
    重新出现时创建新 track_id (完成 ID 切换)
"""

import numpy as np

# ── 可选依赖: scipy 匈牙利算法 ──────────────────────────────────────────
try:
    from scipy.optimize import linear_sum_assignment
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False


# ==========================================================================
# 几何工具函数
# ==========================================================================

def bbox_xyxy_to_cxcywh(bbox):
    """[x1, y1, x2, y2] → [cx, cy, w, h]"""
    return np.array([
        (bbox[0] + bbox[2]) / 2.0,
        (bbox[1] + bbox[3]) / 2.0,
        max(bbox[2] - bbox[0], 1e-6),
        max(bbox[3] - bbox[1], 1e-6),
    ])


def bbox_cxcywh_to_xyxy(state):
    """[cx, cy, w, h] → [x1, y1, x2, y2]"""
    cx, cy, w, h = state
    return np.array([
        cx - w / 2.0, cy - h / 2.0,
        cx + w / 2.0, cy + h / 2.0,
    ])


def iou(bbox_a, bbox_b):
    """
    计算两个 bbox 的 IoU (Intersection over Union).

    Args:
        bbox_a, bbox_b: [x1, y1, x2, y2]

    Returns:
        float: IoU ∈ [0, 1]
    """
    x1 = max(bbox_a[0], bbox_b[0])
    y1 = max(bbox_a[1], bbox_b[1])
    x2 = min(bbox_a[2], bbox_b[2])
    y2 = min(bbox_a[3], bbox_b[3])

    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter = inter_w * inter_h

    area_a = max(0.0, bbox_a[2] - bbox_a[0]) * max(0.0, bbox_a[3] - bbox_a[1])
    area_b = max(0.0, bbox_b[2] - bbox_b[0]) * max(0.0, bbox_b[3] - bbox_b[1])
    union = area_a + area_b - inter

    return inter / union if union > 1e-12 else 0.0


def iou_cost_matrix(det_bboxes, track_bboxes):
    """
    计算检测框与轨迹框之间的 1 - IoU 代价矩阵。

    Args:
        det_bboxes:  list of [x1,y1,x2,y2]
        track_bboxes: list of [x1,y1,x2,y2]

    Returns:
        np.ndarray shape (N_det, N_track): 1 - IoU
    """
    n_det = len(det_bboxes)
    n_trk = len(track_bboxes)
    cost = np.ones((n_det, n_trk), dtype=np.float32)

    for i in range(n_det):
        for j in range(n_trk):
            cost[i, j] = 1.0 - iou(det_bboxes[i], track_bboxes[j])

    return cost


# ==========================================================================
# 匹配算法
# ==========================================================================

def linear_assignment(cost_matrix, threshold):
    """
    匈牙利算法 (最优) 或贪心匹配 (fallback)。

    Args:
        cost_matrix: np.ndarray (N_det, N_trk), 代价 = 1 - IoU
        threshold:   float, 匹配代价上限 (< threshold 才算匹配成功)

    Returns:
        matched:      list of (det_idx, trk_idx)
        unmatched_det: list of det_idx
        unmatched_trk: list of trk_idx
    """
    if cost_matrix.size == 0:
        return [], list(range(cost_matrix.shape[0])), list(range(cost_matrix.shape[1]))

    if HAS_SCIPY:
        row_ind, col_ind = linear_sum_assignment(cost_matrix)
    else:
        row_ind, col_ind = _greedy_assignment(cost_matrix)

    matched = []
    unmatched_det = set(range(cost_matrix.shape[0]))
    unmatched_trk = set(range(cost_matrix.shape[1]))

    for r, c in zip(row_ind, col_ind):
        if cost_matrix[r, c] < threshold:
            matched.append((r, c))
            unmatched_det.discard(r)
            unmatched_trk.discard(c)

    return matched, list(unmatched_det), list(unmatched_trk)


def _greedy_assignment(cost_matrix):
    """贪心匹配：每次取代价最小的 (det, trk) 对。"""
    cost = cost_matrix.copy()
    rows, cols = [], []
    n = min(cost.shape[0], cost.shape[1])

    for _ in range(n):
        if cost.size == 0:
            break
        idx = np.argmin(cost)
        i, j = idx // cost.shape[1], idx % cost.shape[1]
        if np.isinf(cost[i, j]):
            break
        rows.append(i)
        cols.append(j)
        cost[i, :] = np.inf
        cost[:, j] = np.inf

    return np.array(rows, dtype=int), np.array(cols, dtype=int)


# ==========================================================================
# Kalman 滤波器 (8 状态: 位置 + 速度)
# ==========================================================================

class KalmanFilter:
    """
    8 状态恒定速度 Kalman 滤波器，用于目标边界框跟踪。

    状态向量:  [cx, cy, w, h, vx, vy, vw, vh]
    观测向量:  [cx, cy, w, h]

    模型:
        x_{t+1} = F * x_t + w_t    (w_t ~ N(0, Q))
        z_t     = H * x_t + v_t    (v_t ~ N(0, R))
    """

    def __init__(self):
        self.dim_x = 8
        self.dim_z = 4

        # 状态转移矩阵: 位置 += 速度 (dt=1 帧)
        self.F = np.eye(self.dim_x, dtype=np.float64)
        self.F[0, 4] = 1.0
        self.F[1, 5] = 1.0
        self.F[2, 6] = 1.0
        self.F[3, 7] = 1.0

        # 观测矩阵: 只观测位置
        self.H = np.zeros((self.dim_z, self.dim_x), dtype=np.float64)
        self.H[0, 0] = 1.0
        self.H[1, 1] = 1.0
        self.H[2, 2] = 1.0
        self.H[3, 3] = 1.0

        # 过程噪声协方差: 位置 0.005, 速度 0.0005 (低噪声 = 平滑预测)
        self.Q = np.eye(self.dim_x, dtype=np.float64) * 0.001
        self.Q[4:, 4:] *= 0.01

        # 观测噪声协方差: 适度信任观测
        self.R = np.eye(self.dim_z, dtype=np.float64) * 0.05

        # 状态 & 协方差 (初始化时设置)
        self.x = np.zeros(self.dim_x, dtype=np.float64)
        # P 初值: 位置 1.0, 速度 0.1 (低初始不确定性 → Kalman 快速收敛)
        self.P = np.eye(self.dim_x, dtype=np.float64)
        self.P[:4, :4] = 1.0
        self.P[4:, 4:] = 0.1
        self._initialized = False

    def init(self, measurement):
        """
        用首次观测初始化滤波器。

        Args:
            measurement: [cx, cy, w, h]
        """
        self.x[:4] = measurement
        self.x[4:] = 0.0                          # 初速度设 0
        self.P[:4, :4] = np.eye(4) * 0.5          # 位置初始不确定性: 中等
        self.P[4:, 4:] = np.eye(4) * 0.05         # 速度初始不确定性: 较低
        self._initialized = True

    def predict(self):
        """预测下一帧状态，返回预测观测 [cx, cy, w, h]."""
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.x[:4].copy()

    def update(self, z):
        """
        用观测 z = [cx, cy, w, h] 更新状态。

        Returns:
            更新后的后验观测 [cx, cy, w, h]
        """
        y = z - self.H @ self.x                  # 新息 (innovation)
        S = self.H @ self.P @ self.H.T + self.R   # 新息协方差
        K = self.P @ self.H.T @ np.linalg.pinv(S) # Kalman 增益
        self.x = self.x + K @ y
        I_KH = np.eye(self.dim_x) - K @ self.H
        self.P = I_KH @ self.P @ I_KH.T + K @ self.R @ K.T  # Joseph 形式 (数值稳定)
        return self.x[:4].copy()


# ==========================================================================
# 单目标轨迹 STrack
# ==========================================================================

class STrack:
    """
    单条目标轨迹。

    状态机:
        tentative → (hit_streak >= min_hits) → confirmed
        任意状态 → (lost_count > max_lost) → deleted (从 tracker 移除)
    """

    _next_id = 0

    def __init__(self, bbox_xyxy, score, cls_id):
        """
        Args:
            bbox_xyxy: [x1, y1, x2, y2]
            score:     float, 检测置信度
            cls_id:    str, 类别 ID
        """
        STrack._next_id += 1
        self.track_id = STrack._next_id
        self.cls_id = cls_id
        self.score = score

        # Kalman 滤波器
        self.kf = KalmanFilter()
        measurement = bbox_xyxy_to_cxcywh(bbox_xyxy)
        self.kf.init(measurement)

        # 状态管理
        self.lost_count = 0          # 连续丢失帧数
        self.hit_streak = 0          # 连续命中帧数
        self.is_confirmed = False    # 是否确认 (tentative → confirmed)
        self._predicted_bbox = None  # 缓存最近预测

    # ── 预测 ────────────────────────────────────────────────────────
    def predict(self):
        """Kalman 预测一步，返回预测 bbox [x1,y1,x2,y2]."""
        state = self.kf.predict()                       # [cx, cy, w, h]
        self._predicted_bbox = bbox_cxcywh_to_xyxy(state)
        return self._predicted_bbox

    # ── 更新 ────────────────────────────────────────────────────────
    def update(self, bbox_xyxy, score=None):
        """用新检测框更新轨迹。"""
        measurement = bbox_xyxy_to_cxcywh(bbox_xyxy)
        self.kf.update(measurement)
        self.lost_count = 0
        self.hit_streak += 1
        if score is not None:
            self.score = score
        # 重新计算预测 bbox (更新后)
        state = self.kf.x[:4]
        self._predicted_bbox = bbox_cxcywh_to_xyxy(state)

    # ── 丢失标记 ────────────────────────────────────────────────────
    def mark_lost(self):
        """标记本帧未匹配到检测。"""
        self.lost_count += 1
        self.hit_streak = 0

    # ── 属性 ────────────────────────────────────────────────────────
    @property
    def bbox(self):
        """当前最优估计 bbox [x1,y1,x2,y2]."""
        return self._predicted_bbox

    @property
    def is_active(self):
        """是否活跃 (本帧被匹配过或确认且丢失 < 1 帧)。"""
        return self.is_confirmed and self.lost_count == 0

    @classmethod
    def reset_id_counter(cls):
        """重置全局 ID 计数器 (用于 rosbag 回放测试)。"""
        cls._next_id = 0


# ==========================================================================
# ByteTrack 多目标跟踪器
# ==========================================================================

class ByteTracker:
    """
    ByteTrack: 利用低分检测框增强跟踪鲁棒性的多目标跟踪器。

    算法流程 (每帧):
        1. 按置信度拆分为 high / low 两组检测框
        2. 对所有轨迹执行 Kalman 预测
        3. 第一关联: high ←→ all tracks (IoU_thresh 高)
        4. 第二关联: low  ←→ unmatched tracks (IoU_thresh 低)
        5. 未匹配 high 检测 → 新建轨迹 (tentative)
        6. 未匹配轨迹 → mark_lost
        7. lost_count > max_lost → 删除轨迹
        8. 返回已确认且活跃的轨迹

    丢失重获逻辑:
        轨迹连续丢失超过 max_lost 帧后被彻底删除。
        同一目标重新出现时，创建新 STrack → 获得新 track_id (完成 ID 切换)。
        设置 max_lost < 3s × fps 即可满足 "离开 3s 后 ID 切换" 的要求。
    """

    def __init__(self,
                 track_high_thresh: float = 0.5,
                 track_low_thresh: float = 0.1,
                 high_match_thresh: float = 0.7,
                 low_match_thresh: float = 0.3,
                 max_lost: int = 30,
                 min_hits: int = 3):
        """
        Args:
            track_high_thresh: 高分检测阈值 (用于首次匹配 + 新建轨迹)
            track_low_thresh:  低分检测阈值 (用于二次匹配，不新建轨迹)
            high_match_thresh: 首次 IoU 匹配阈值 (1 - IoU < 此值才匹配)
            low_match_thresh:  二次 IoU 匹配阈值
            max_lost:          最大丢失帧数 (超此值删除轨迹)
            min_hits:          轨迹确认所需最少命中帧数 (tentative → confirmed)
        """
        self.track_high_thresh = track_high_thresh
        self.track_low_thresh = track_low_thresh
        self.high_match_thresh = high_match_thresh
        self.low_match_thresh = low_match_thresh
        self.max_lost = max_lost
        self.min_hits = min_hits

        self.tracks: list[STrack] = []  # 所有轨迹 (含 tentative)

    # ── 主更新 ──────────────────────────────────────────────────────
    def update(self, detections):
        """
        输入一帧检测，输出当前活跃轨迹。

        Args:
            detections: list of dict or tuple:
                {
                    'bbox':  np.array([x1, y1, x2, y2]),
                    'score': float,
                    'cls_id': str,
                }

        Returns:
            list of dict:
                {
                    'track_id': int,
                    'bbox':     np.array([x1, y1, x2, y2]),
                    'cls_id':   str,
                }
        """
        # ── 1. 拆分高分 / 低分检测 ──
        det_high, det_low = [], []
        for d in detections:
            if d['score'] >= self.track_high_thresh:
                det_high.append(d)
            elif d['score'] >= self.track_low_thresh:
                det_low.append(d)

        # ── 2. 所有轨迹 Kalman 预测 ──
        for t in self.tracks:
            t.predict()

        # ── 3. 第一关联: high dets ↔ all tracks ──
        matched_1, unmatched_high, unmatched_trk_idx = self._match(
            det_high, self.tracks, self.high_match_thresh
        )

        # 更新匹配成功的轨迹
        for det_idx, trk_idx in matched_1:
            self.tracks[trk_idx].update(
                det_high[det_idx]['bbox'],
                score=det_high[det_idx]['score']
            )

        # ── 4. 第二关联: low dets ↔ unmatched tracks ──
        unmatched_trk = [self.tracks[i] for i in unmatched_trk_idx]
        if det_low and unmatched_trk:
            matched_2, _, unmatched_trk2_local = self._match(
                det_low, unmatched_trk, self.low_match_thresh
            )

            # Map local index → global track index
            for det_idx, local_trk_idx in matched_2:
                global_idx = unmatched_trk_idx[local_trk_idx]
                self.tracks[global_idx].update(
                    det_low[det_idx]['bbox'],
                    score=det_low[det_idx]['score']
                )

            # 更新未匹配轨迹列表
            matched_local_set = {local_trk_idx for _, local_trk_idx in matched_2}
            unmatched_trk_idx = [
                unmatched_trk_idx[i] for i in unmatched_trk2_local
            ]

        # ── 5. 未匹配轨迹标记丢失 ──
        for trk_idx in unmatched_trk_idx:
            self.tracks[trk_idx].mark_lost()

        # ── 6. 未匹配高分配检测 → 新建轨迹 ──
        for det_idx in unmatched_high:
            new_track = STrack(
                det_high[det_idx]['bbox'],
                det_high[det_idx]['score'],
                det_high[det_idx]['cls_id'],
            )
            self.tracks.append(new_track)

        # ── 7. 确认 tentative 轨迹 ──
        for t in self.tracks:
            if not t.is_confirmed and t.hit_streak >= self.min_hits:
                t.is_confirmed = True

        # ── 8. 删除丢失过久的轨迹 ──
        self.tracks = [t for t in self.tracks if t.lost_count <= self.max_lost]

        # ── 9. 返回活跃轨迹 ──
        return [
            {
                'track_id': t.track_id,
                'bbox':     t.bbox.copy(),
                'cls_id':   t.cls_id,
            }
            for t in self.tracks
            if t.is_active
        ]

    # ── 内部: 匹配 ──────────────────────────────────────────────────
    def _match(self, detections, tracks, threshold):
        """
        匈牙利匹配 detections ↔ tracks。

        Returns:
            matched:        list of (det_idx, trk_idx)
            unmatched_det:  list of det_idx
            unmatched_trk:  list of trk_idx
        """
        if not detections or not tracks:
            return (
                [],
                list(range(len(detections))),
                list(range(len(tracks))),
            )

        det_bboxes = [d['bbox'] for d in detections]
        trk_bboxes = [t.bbox for t in tracks]

        cost = iou_cost_matrix(det_bboxes, trk_bboxes)
        return linear_assignment(cost, threshold)
