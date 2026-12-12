"""把记录整理成大模型可读的文字（提示词中的 [工艺说明]、[变量表]、[记录]）。

文字只来自三处：数据集目录的 ``PROCESS.md``；``task_spec.json`` 中变量的名称、单位、角色、说明与
``prompt`` 字段（过程名、目标名称与单位、预测时点、采样说明、时间位置的名称）；记录本身与训练输入的统计量。
不含任何数值模型的输出与待判记录的标签。数值一律换算为物理量纲（钢包数据做过 MinMax 缩放，按数据集给出的
范围换回）。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def _fmt(x: float) -> str:
    if not np.isfinite(x):
        return "nan"
    if x == 0:
        return "0"
    return f"{x:.4g}"


class Describer:
    def __init__(
        self,
        dataset_dir: Path,
        feature_names: tuple[str, ...],
        pool_windows: np.ndarray,
        pool_time: np.ndarray,
        *,
        scaling: tuple[np.ndarray, np.ndarray] | None = None,
        target_feature: str | None = None,
        same_time_half_width: float | None = None,
    ) -> None:
        """``scaling`` 为 MinMax 缩放输入的 (min, max)；``target_feature`` 为与目标同一缩放的输入（钢包温度）。"""
        dataset_dir = Path(dataset_dir)
        spec = json.loads((dataset_dir / "task_spec.json").read_text(encoding="utf-8"))
        self.prompt = dict(spec["prompt"])
        self.process_text = (dataset_dir / "PROCESS.md").read_text(encoding="utf-8").strip()
        by_name = {v["name"]: v for v in spec["variables"]}
        self.feature_names = tuple(feature_names)
        self.vars = [
            (
                f,
                str(by_name.get(f, {}).get("unit", "")),
                "；".join(
                    x
                    for x in (
                        str(by_name.get(f, {}).get("role", "")),
                        str(by_name.get(f, {}).get("description", "")),
                    )
                    if x
                ),
            )
            for f in self.feature_names
        ]
        if scaling is not None:
            lo, hi = (np.asarray(v, dtype=np.float64) for v in scaling)
            self.lo, self.span = lo, hi - lo
        else:
            self.lo = np.zeros(len(self.feature_names))
            self.span = np.ones(len(self.feature_names))
        self.target_feature = None
        if scaling is not None and target_feature is not None:
            self.target_feature = self.feature_names.index(target_feature)
        raw = self.raw(pool_windows)
        self.pool_means = raw.mean(axis=1)
        self.pool_time = np.asarray(pool_time, dtype=np.float64)
        self.half_width = same_time_half_width
        sd = raw.std(axis=(0, 1))
        self.constant = sd <= 1e-8 * np.maximum(np.abs(raw.mean(axis=(0, 1))), 1.0)
        self.constant_value = raw[0, 0, :]

    # ---- 量纲 ----
    def raw(self, windows: np.ndarray) -> np.ndarray:
        return np.asarray(windows, dtype=np.float64) * self.span + self.lo

    def target_raw(self, y) -> np.ndarray:
        """目标（数据集尺度）换回物理量纲。只有钢包做过缩放（目标与温度输入同一缩放）。"""

        y = np.asarray(y, dtype=np.float64)
        if self.target_feature is None:
            return y
        return y * self.span[self.target_feature] + self.lo[self.target_feature]

    # ---- 文本 ----
    def variable_table(self, time_pos: float | None = None) -> str:
        """名称 | 单位 | 含义 | 训练期范围与典型值。同时刻范围的数据集按记录的时间位置取邻域。"""

        means = self.pool_means
        scope = "训练期"
        if self.half_width is not None and time_pos is not None:
            t = float(np.clip(time_pos, self.pool_time.min(), self.pool_time.max()))
            near = np.abs(self.pool_time - t) <= self.half_width
            means = means[near]
            label, unit = self.prompt.get("time_label") or "时间位置", self.prompt.get("time_unit") or ""
            scope = f"训练期同一{label}（±{self.half_width:g} {unit}）"
        lines = [f"名称 | 单位 | 含义 | {scope}窗口均值的范围与中位数"]
        for j, (name, unit, meaning) in enumerate(self.vars):
            if self.constant[j]:
                rng = f"训练中恒为 {_fmt(self.constant_value[j])}"
            else:
                rng = (
                    f"{_fmt(means[:, j].min())}–{_fmt(means[:, j].max())}（中位 {_fmt(float(np.median(means[:, j])))}）"
                )
            lines.append(f"{name} | {unit} | {meaning} | {rng}")
        return "\n".join(lines)

    def record(self, window: np.ndarray, time_pos: float) -> str:
        """一条记录：时间位置；每个变量的首值、末值、均值、斜率（窗口首末之间的线性趋势）。"""

        w = self.raw(np.asarray(window)[None])[0]  # (L, d)
        length = len(w)
        c = np.arange(length) - (length - 1) / 2
        slope = (c @ w) / (c @ c) * (length - 1)
        head = f"窗口共 {length} 条记录（{self.prompt['sampling']}），末条为当前时刻。"
        if self.prompt.get("time_label"):
            head += f"{self.prompt['time_label']}：{float(time_pos):.1f} {self.prompt['time_unit']}。"
        lines = [head, "变量 | 首值 | 末值 | 均值 | 窗口内变化趋势（首末拟合差）"]
        for j, (name, _, _) in enumerate(self.vars):
            lines.append(f"{name} | {_fmt(w[0, j])} | {_fmt(w[-1, j])} | {_fmt(w[:, j].mean())} | {_fmt(slope[j])}")
        return "\n".join(lines)
