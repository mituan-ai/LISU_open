"""锚、背景差异与参照值。

- 候选锚：先限定在进程坐标相近的训练记录中（IndPenSim 批次时间 ±12 h，钢包当前温度 ±10 °C，浓密不限），
  再取背景差异最小的 64 条；进程坐标范围内没有锚、或背景为空时没有候选。
- 背景差异 d_bg = ||phi_B(h) - phi_B(r)||_2 / sqrt(dim phi_B)，只比较背景变量（全部变量 − 根源 − 连锁变化，
  无法归因的偏离留在背景中）的均值、末值、斜率与时间位置；预报任务中目标自身的历史值始终计入背景。
- 参照值 y_r = y(r) + y0(h) - y0(r)：软测量 y0 = 0；预报 y0 为目标的当前值。

本模块只处理数值数组：锚的标签是训练标签，不接触任何待判记录的标签。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class AnchorPool:
    phi: np.ndarray  # (N, 3d + 1) 锚的标准化摘要特征
    y: np.ndarray  # (N,) 锚的实测目标（标准化单位）
    y0: np.ndarray  # (N,) 锚的目标基准值（原始尺度；软测量为 0）
    progress: np.ndarray | None  # (N,) 进程坐标（原始尺度）
    unit: np.ndarray  # (N,) 锚所属单元
    ends: np.ndarray  # (N,) 锚在数据集中的窗口末端（供描述记录用）
    feature_names: tuple[str, ...]
    y_std: float  # 目标标准差（把基准值之差换算到标准化单位）
    half_width: float | None
    time_in_background: bool
    always_background: tuple[str, ...] = ()

    def background_columns(self, background: list[str] | tuple[str, ...]) -> np.ndarray:
        d = len(self.feature_names)
        names = set(background) | set(self.always_background)
        cols = [k * d + j for j, n in enumerate(self.feature_names) if n in names for k in range(3)]
        if self.time_in_background and cols:
            cols.append(3 * d)
        return np.asarray(sorted(cols), dtype=np.int64)

    def candidates(
        self, phi_h: np.ndarray, progress_h: float | None, background: list[str] | tuple[str, ...], k: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """返回候选锚的下标与背景差异（按差异升序，至多 k 条）。"""

        cols = self.background_columns(background)
        if cols.size == 0:  # 背景为空：无从比较，不提问
            return np.zeros(0, dtype=np.int64), np.zeros(0)
        pool = np.arange(len(self.y))
        if self.progress is not None and progress_h is not None and self.half_width is not None:
            pool = pool[np.abs(self.progress - float(progress_h)) <= self.half_width]
        if pool.size == 0:
            return np.zeros(0, dtype=np.int64), np.zeros(0)
        diff = self.phi[np.ix_(pool, cols)] - np.asarray(phi_h, dtype=np.float64)[cols]
        dist = np.sqrt((diff**2).mean(axis=1))
        order = np.argsort(dist, kind="stable")[:k]
        return pool[order], dist[order]

    def reference(self, idx: np.ndarray, y0_h: float) -> np.ndarray:
        """参照值 y_r（标准化单位）。"""

        return self.y[idx] + (float(y0_h) - self.y0[idx]) / self.y_std
