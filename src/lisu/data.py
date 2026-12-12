"""逐段流数据集、划分与归一化。

每个数据集目录提供 ``data.npz``：全部段（批次、episode 或过程）的逐步记录按顺序拼接，
``segment_start``、``segment_stop`` 为各段的全局行号 [start, stop)，``segment_role`` 为 train / validation / test。
以行号 t 为窗口末端，窗口为同段内的 [t - L + 1, t]。无标签处目标为 NaN。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from lisu.io import resolve_path


@dataclass(frozen=True)
class Segment:
    start: int  # 全局行号 [start, stop)
    stop: int


@dataclass(frozen=True)
class StreamDataset:
    name: str
    feature_names: tuple[str, ...]
    target_names: tuple[str, ...]
    window_size: int
    values: np.ndarray  # (T, d)
    targets: np.ndarray  # (T, p)，无标签处为 NaN
    segments: tuple[Segment, ...]
    roles: np.ndarray  # (S,) 各段的划分
    scaling: tuple[np.ndarray, np.ndarray] | None = None  # MinMax 缩放输入的 (min, max)，换回物理量纲用

    @property
    def labelled(self) -> np.ndarray:
        return np.isfinite(self.targets).all(axis=1)

    def ends(self, segment_ids: np.ndarray, *, labelled: bool = False) -> np.ndarray:
        """所选段内可作窗口末端的全局行号。"""

        parts = [
            np.arange(self.segments[int(i)].start + self.window_size - 1, self.segments[int(i)].stop)
            for i in np.asarray(segment_ids, dtype=np.int64)
        ]
        ends = np.concatenate(parts) if parts else np.zeros(0, dtype=np.int64)
        return ends[self.labelled[ends]] if labelled else ends

    def segment_index(self, rows: np.ndarray) -> np.ndarray:
        starts = np.asarray([segment.start for segment in self.segments])
        return np.searchsorted(starts, rows, side="right") - 1

    def windows(self, ends: np.ndarray) -> np.ndarray:
        offsets = np.arange(-self.window_size + 1, 1)
        return self.values[np.asarray(ends)[:, None] + offsets]


@dataclass(frozen=True)
class Split:
    """各划分的段号。"""

    train: np.ndarray
    validation: np.ndarray
    test: np.ndarray


@dataclass(frozen=True)
class Normalization:
    input_mean: np.ndarray
    input_std: np.ndarray
    target_mean: np.ndarray
    target_std: np.ndarray

    @classmethod
    def fit(cls, values: np.ndarray, targets: np.ndarray) -> Normalization:
        x = np.asarray(values, dtype=np.float64)
        y = np.asarray(targets, dtype=np.float64)
        mean, std = x.mean(axis=0), x.std(axis=0)
        # 训练中恒定的变量用 |mean| 缩放（均值为零时用 1），测试时的变化表示为相对偏差
        constant = std <= 1e-8 * np.maximum(np.abs(mean), 1.0)
        std = np.where(constant, np.where(np.abs(mean) > 0, np.abs(mean), 1.0), std)
        return cls(
            input_mean=mean.astype(np.float32),
            input_std=std.astype(np.float32),
            target_mean=y.mean(axis=0).astype(np.float32),
            target_std=np.maximum(y.std(axis=0), 1e-12).astype(np.float32),
        )

    def inputs(self, values: np.ndarray) -> np.ndarray:
        return ((values - self.input_mean) / self.input_std).astype(np.float32)

    def targets(self, values: np.ndarray) -> np.ndarray:
        return ((values - self.target_mean) / self.target_std).astype(np.float32)


def load_dataset(config: dict[str, Any]) -> StreamDataset:
    with np.load(resolve_path(config["path"]) / "data.npz") as z:
        scaling = (z["feature_min"], z["feature_max"]) if "feature_min" in z.files else None
        starts, stops = z["segment_start"], z["segment_stop"]
        return StreamDataset(
            str(config["name"]),
            tuple(str(n) for n in z["feature_names"]),
            tuple(str(n) for n in z["target_names"]),
            int(z["window_size"]),
            z["values"],
            z["targets"],
            tuple(Segment(int(a), int(b)) for a, b in zip(starts, stops, strict=True)),
            z["segment_role"].astype(str),
            scaling,
        )


def build_split(dataset: StreamDataset) -> Split:
    def role(name: str) -> np.ndarray:
        return np.flatnonzero(dataset.roles == name).astype(np.int64)

    return Split(train=role("train"), validation=role("validation"), test=role("test"))


def filter_ends(dataset: StreamDataset, ends: np.ndarray, rule: dict[str, Any] | None) -> np.ndarray:
    """``rule = {feature, max}`` 时只保留窗口内该输入始终不超过 ``max`` 的窗口。只看输入，不看目标。"""

    ends = np.asarray(ends, dtype=np.int64)
    if not rule:
        return ends
    j = dataset.feature_names.index(str(rule["feature"]))
    w = dataset.windows(ends)[:, :, j]
    return ends[np.all(w <= float(rule["max"]), axis=1)]


def pool_ends(dataset: StreamDataset, split: Split, config: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """训练段与验证段的有标签窗口末端（按 ``train_filter`` 筛选）。"""

    rule = config.get("train_filter")
    train = filter_ends(dataset, dataset.ends(split.train, labelled=True), rule)
    validation = filter_ends(dataset, dataset.ends(split.validation, labelled=True), rule)
    return train, validation
