# -*- coding: utf-8 -*-
"""简易 IoU 跟踪器（ByteTrack 不可用时的兜底）。

贪心匹配：当前帧的 person 框与上一帧的轨迹按 IoU 从大到小配对，配不上的新建轨迹。
正式版用 ultralytics 的 ByteTrack（`model.track(tracker="bytetrack.yaml")`，依赖 `lap`）。
"""

from __future__ import annotations

import numpy as np


def iou_mat(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + bb[None, :] - inter, 1e-9)


class SimpleTracker:
    def __init__(self, iou_thr: float = 0.3, max_age: int = 30):
        self.iou_thr = iou_thr
        self.max_age = max_age
        self.tracks: dict[int, dict] = {}
        self._next_id = 1

    def update(self, boxes: np.ndarray, frame_idx: int) -> list[int]:
        alive = {tid: t for tid, t in self.tracks.items() if frame_idx - t["last"] <= self.max_age}
        assigned: list[int] = [-1] * len(boxes)
        if len(boxes) and alive:
            tids = list(alive)
            tboxes = np.array([alive[t]["box"] for t in tids], dtype=float)
            m = iou_mat(boxes, tboxes)
            used_t, used_b = set(), set()
            for flat in np.argsort(-m, axis=None):
                i, j = divmod(int(flat), m.shape[1])
                if i in used_b or j in used_t or m[i, j] < self.iou_thr:
                    continue
                assigned[i] = tids[j]
                used_b.add(i); used_t.add(j)
                alive[tids[j]]["box"] = boxes[i]
                alive[tids[j]]["last"] = frame_idx
        for i, box in enumerate(boxes):
            if assigned[i] == -1:
                tid = self._next_id
                self._next_id += 1
                self.tracks[tid] = {"box": box, "last": frame_idx}
                assigned[i] = tid
        for tid in list(self.tracks):
            if frame_idx - self.tracks[tid]["last"] > self.max_age:
                del self.tracks[tid]
        return assigned
