"""摘要特征 phi(h) 与盲区特征 delta(h)。

phi：每个变量在窗口内的均值、末值与斜率（窗口首末之间的线性趋势，按窗口总变化量计），另加时间位置；
按训练窗口的均值与标准差标准化。训练中恒定的摘要量按名义尺度 sigma_nom 缩放（默认该变量名义值，
即训练均值绝对值的 10%；名义值为 0 时取 1；可按数据集给定 ``nominal_scale``）。phi 用于 RBF 与背景差异。

delta：记 d_j 为变量 j 的窗口均值超出训练范围的有符号部分（范围内为 0），sigma_j 为训练窗口均值的
标准差（恒定输入取 sigma_nom），取饱和形式 bar_delta_j = d_j / sqrt(sigma_j^2 + d_j^2)，
按整条记录再饱和一次 d = bar_delta / sqrt(1 + ||bar_delta||^2)，再附 d 与归一化时间位置的乘积。
训练范围取训练池有标签窗口的均值极值；输入按共同时间曲线变化的批次过程（IndPenSim）只取时间位置相近的
训练窗口（``mode='same_time'``）。训练窗口上 delta 恒为 0。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

STATS = ("mean", "last", "slope")


def raw_summary(windows: np.ndarray, time_position: np.ndarray) -> np.ndarray:
    """windows (N, L, d)，time_position (N,) -> (N, 3d + 1)：[均值 | 末值 | 斜率 | 时间位置]。"""

    x = np.asarray(windows, dtype=np.float64)
    n, length, _ = x.shape
    steps = np.arange(length, dtype=np.float64)
    centred = steps - steps.mean()
    slope = np.einsum("l,nld->nd", centred, x) / np.sum(centred**2) * (length - 1)
    return np.concatenate(
        [x.mean(axis=1), x[:, -1, :], slope, np.asarray(time_position, dtype=np.float64)[:, None]], axis=1
    )


def summary_names(feature_names: tuple[str, ...]) -> list[str]:
    return [f"{f}:{s}" for s in STATS for f in feature_names] + ["time_position"]


def _nominal(centre: np.ndarray, constant: np.ndarray, nominal_fraction: float, nominal_scale: float | None):
    nominal = np.where(np.abs(centre) > 0, nominal_fraction * np.abs(centre), 1.0)
    if nominal_scale is not None:
        nominal = np.where(constant, float(nominal_scale), nominal)
    return nominal


@dataclass(frozen=True)
class SummaryScaler:
    names: tuple[str, ...]
    centre: np.ndarray
    scale: np.ndarray
    constant: np.ndarray  # 训练中恒定的摘要量

    @classmethod
    def fit(
        cls,
        raw: np.ndarray,
        names: list[str],
        *,
        nominal_fraction: float = 0.1,
        nominal_scale: float | None = None,
    ) -> SummaryScaler:
        raw = np.asarray(raw, dtype=np.float64)
        centre, std = raw.mean(axis=0), raw.std(axis=0)
        constant = std <= 1e-8 * np.maximum(np.abs(centre), 1.0)
        nominal = _nominal(centre, constant, nominal_fraction, nominal_scale)
        # 斜率在训练中恒为 0 时，名义尺度取同一变量均值的名义尺度
        d = (len(names) - 1) // 3
        for j in range(2 * d, 3 * d):
            if constant[j]:
                nominal[j] = nominal[j - 2 * d]
        scale = np.where(constant, nominal, std)
        return cls(
            names=tuple(names),
            centre=centre,
            scale=scale,
            constant=constant,
        )

    def phi(self, raw: np.ndarray) -> np.ndarray:
        return (np.asarray(raw, dtype=np.float64) - self.centre) / self.scale


@dataclass(frozen=True)
class BlindFeatures:
    """盲区特征 delta(h) = [d, d * t~]（无时间位置的数据集只有 d）。"""

    names: tuple[str, ...]  # 进入 delta 的变量
    columns: np.ndarray  # 这些变量在输入特征中的下标
    scale: np.ndarray  # sigma_j（恒定输入为 sigma_nom）
    constant: np.ndarray
    mode: str  # "global" 或 "same_time"
    low: np.ndarray  # 全局训练范围（窗口均值）
    high: np.ndarray
    train_means: np.ndarray  # (N, d') 训练池窗口均值，同时刻范围用
    train_time: np.ndarray  # (N,)
    half_width: float
    time_max: float
    use_time: bool

    @classmethod
    def fit(
        cls,
        windows: np.ndarray,
        time_pos: np.ndarray,
        feature_names: tuple[str, ...],
        *,
        mode: str = "global",
        half_width: float = 0.0,
        exclude: tuple[str, ...] = (),
        nominal_fraction: float = 0.1,
        nominal_scale: float | None = None,
        use_time: bool = True,
    ) -> BlindFeatures:
        columns = np.array([j for j, n in enumerate(feature_names) if n not in set(exclude)], dtype=np.int64)
        means = np.asarray(windows, dtype=np.float64).mean(axis=1)[:, columns]
        centre, std = means.mean(axis=0), means.std(axis=0)
        constant = std <= 1e-8 * np.maximum(np.abs(centre), 1.0)
        scale = np.where(constant, _nominal(centre, constant, nominal_fraction, nominal_scale), std)
        t = np.asarray(time_pos, dtype=np.float64)
        return cls(
            names=tuple(feature_names[j] for j in columns),
            columns=columns,
            scale=scale,
            constant=constant,
            mode=mode,
            low=means.min(axis=0),
            high=means.max(axis=0),
            train_means=means,
            train_time=t,
            half_width=float(half_width),
            time_max=float(max(t.max(), 1e-12)) if use_time else 1.0,
            use_time=bool(use_time),
        )

    def _range(self, time_pos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """每条查询记录的训练范围 (N, d')。"""

        n = len(time_pos)
        if self.mode == "global":
            return np.broadcast_to(self.low, (n, len(self.low))), np.broadcast_to(self.high, (n, len(self.high)))
        if self.mode != "same_time":
            raise KeyError(self.mode)
        t = np.clip(np.asarray(time_pos, dtype=np.float64), self.train_time.min(), self.train_time.max())
        lo = np.empty((n, len(self.low)))
        hi = np.empty((n, len(self.high)))
        for i in range(0, n, 256):
            near = np.abs(self.train_time[None, :] - t[i : i + 256, None]) <= self.half_width  # (b, N)
            vals = self.train_means[None, :, :]
            lo[i : i + 256] = np.where(near[:, :, None], vals, np.inf).min(axis=1)
            hi[i : i + 256] = np.where(near[:, :, None], vals, -np.inf).max(axis=1)
        return lo, hi

    def excess(self, windows: np.ndarray, time_pos: np.ndarray) -> np.ndarray:
        """有符号超出量 d_j (N, d')，原始尺度。"""

        means = np.asarray(windows, dtype=np.float64).mean(axis=1)[:, self.columns]
        lo, hi = self._range(np.asarray(time_pos, dtype=np.float64))
        return means - np.clip(means, lo, hi)

    def saturated(self, windows: np.ndarray, time_pos: np.ndarray) -> np.ndarray:
        """bar_delta_j = d_j / sqrt(sigma_j^2 + d_j^2) (N, d')。"""

        d = self.excess(windows, time_pos)
        return d / np.sqrt(self.scale**2 + d**2)

    def delta(self, windows: np.ndarray, time_pos: np.ndarray) -> np.ndarray:
        """delta = [d, d * t~]，d = bar_delta / sqrt(1 + ||bar_delta||^2)：单个变量与整条记录的盲区影响
        都不超过目标尺度。"""

        bar = self.saturated(windows, time_pos)
        bar = bar / np.sqrt(1.0 + (bar**2).sum(axis=1, keepdims=True))
        if not self.use_time:
            return bar
        t = np.clip(np.asarray(time_pos, dtype=np.float64) / self.time_max, 0.0, None)
        return np.concatenate([bar, bar * t[:, None]], axis=1)
