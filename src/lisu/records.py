"""记录（窗口）层面的数据集约定：目标列、时间位置、进程坐标、目标基准值与单元。

- 钢包：时间位置为过程内步号换算的小时数（名义 5 分钟一步）；进程坐标与目标基准值都取当前温度
  （窗口末步的温度，MinMax 尺度）；单元为过程；目标为第 5 步温度。
- 浓密：连续过程，时间位置恒为 0；不设进程坐标；单元为 episode；目标为 10 分钟后的底流浓度。
- IndPenSim：时间位置为批次已运行小时 ``time_h``，进程坐标也取它；单元为批次；目标为离线青霉素浓度。

函数既接受 ``StreamDataset`` 与窗口末端，也接受直接给出的窗口数组（测试流），后者见 ``*_from_windows``。
"""

from __future__ import annotations

import numpy as np

from lisu.data import StreamDataset

TARGET_INDEX = {"ladle_preheating": 4, "thickener_dewatering": 0, "indpensim": 0}
FORECAST = {"ladle_preheating": True, "thickener_dewatering": False, "indpensim": False}
HISTORY_FEATURE = {"ladle_preheating": "温度"}  # 预报任务中目标自身的历史值，始终计入背景
STEP_HOURS = {"ladle_preheating": 5.0 / 60.0}


def time_position(data: StreamDataset, ends: np.ndarray) -> np.ndarray:
    ends = np.asarray(ends, dtype=np.int64)
    starts = np.asarray([s.start for s in data.segments])[data.segment_index(ends)]
    if data.name == "ladle_preheating":
        return (ends - starts) * STEP_HOURS[data.name]
    if data.name == "thickener_dewatering":
        return np.zeros(len(ends), dtype=np.float64)
    if data.name == "indpensim":
        return data.values[ends, data.feature_names.index("time_h")].astype(np.float64)
    raise KeyError(data.name)


def targets(data: StreamDataset, ends: np.ndarray) -> np.ndarray:
    return data.targets[np.asarray(ends), TARGET_INDEX[data.name]].astype(np.float64)


def baseline_from_windows(name: str, feature_names: tuple[str, ...], windows: np.ndarray) -> np.ndarray:
    """目标基准值 y0：预报任务取目标的当前值（窗口末步），软测量取 0。"""

    windows = np.asarray(windows)
    if FORECAST[name]:
        return windows[:, -1, feature_names.index(HISTORY_FEATURE[name])].astype(np.float64)
    return np.zeros(len(windows), dtype=np.float64)


def progress_from_windows(
    name: str, feature_names: tuple[str, ...], windows: np.ndarray, time_pos: np.ndarray, kind: str | None
) -> np.ndarray | None:
    """进程坐标：``time`` 取时间位置；``current_target`` 取目标的当前值；``None`` 不设。"""

    if kind is None:
        return None
    if kind == "time":
        return np.asarray(time_pos, dtype=np.float64)
    if kind == "current_target":
        return baseline_from_windows(name, feature_names, windows)
    raise KeyError(kind)
