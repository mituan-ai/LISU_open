"""为一个数据集组装 LISU：专用模型、摘要与盲区特征、过程假设（精确高斯过程）、锚池与记录描述。

只用训练池（训练段 + 验证段；钢包按 ``train_filter`` 筛选）的输入与标签。``include_segments`` 可把训练池限制在
部分单元上（标定留出），此时特征尺度、训练范围、条件数据与锚都只取自这些单元。
``stream_inputs`` 把一条测试流的窗口转换为在线流程的输入；它不接触这些窗口的标签。
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from lisu.config import dataset_config, lisu_config
from lisu.data import Split, StreamDataset, build_split, load_dataset, pool_ends
from lisu.io import read_json, resolve_path, write_json
from lisu.methods.anchors import AnchorPool
from lisu.methods.describe import Describer
from lisu.methods.hypothesis import FeatureMaker, Hyper, ProcessHypothesis, RecordFeatures, fit_hyper, kernel
from lisu.methods.online import StreamInputs
from lisu.methods.summary import BlindFeatures, SummaryScaler, raw_summary, summary_names
from lisu.records import (
    FORECAST,
    HISTORY_FEATURE,
    baseline_from_windows,
    progress_from_windows,
    targets,
    time_position,
)
from lisu.training import Specialist, checkpoint_path, load_specialist

# 先验协方差先按这一共享程度构造，再换成各候选（见 ``hypotheses``）
INITIAL_SHARING = 0.5


@dataclass
class DatasetContext:
    name: str
    config: dict[str, Any]
    settings: dict[str, Any]  # configs/lisu.yaml 中该数据集的设置
    params: dict[str, Any]  # configs/lisu.yaml 的方法参数
    data: StreamDataset
    split: Split
    specialist: Specialist
    fm: FeatureMaker
    hp: Hyper
    gp: ProcessHypothesis
    pool: AnchorPool
    describer: Describer

    @property
    def feature_names(self) -> tuple[str, ...]:
        return self.data.feature_names

    @property
    def progress_kind(self) -> str | None:
        prog = self.settings.get("progress")
        return None if prog is None else str(prog["kind"])


def load_data(name: str, regime: str = "") -> tuple[dict[str, Any], StreamDataset, Split]:
    config = dataset_config(name, regime)
    data = load_dataset(config)
    return config, data, build_split(data)


def build_context(
    name: str,
    seed: int,
    *,
    loaded: tuple[dict[str, Any], StreamDataset, Split],
    include_segments: np.ndarray | None = None,
    hyper: Hyper | None = None,
) -> DatasetContext:
    """``hyper`` 不给出时取缓存（检查点旁的 ``*_hyper.json``），缺失时在验证段上拟合并写入缓存。"""

    config, data, split = loaded
    regime = str(config.get("regime", ""))
    params = lisu_config()
    settings = params["datasets"][name]
    train_ends, val_ends = pool_ends(data, split, config)
    if include_segments is not None:
        keep = np.asarray(include_segments)
        train_ends = train_ends[np.isin(data.segment_index(train_ends), keep)]
        val_ends = val_ends[np.isin(data.segment_index(val_ends), keep)]
    ends = np.concatenate([train_ends, val_ends])
    is_val = np.r_[np.zeros(len(train_ends), bool), np.ones(len(val_ends), bool)]
    windows = data.windows(ends)
    t = time_position(data, ends)
    y = targets(data, ends)
    spec = load_specialist(name, seed, regime)
    pred = spec.predict(data, ends)
    psi = spec.features(data, ends)
    names = data.feature_names
    nominal_fraction = float(params["nominal_fraction"])
    nominal_scale = settings.get("nominal_scale")
    rng = settings["delta_range"]
    use_time = bool(settings["time_in_background"])
    psi_std = psi.std(axis=0)
    fm = FeatureMaker(
        psi_mean=psi.mean(axis=0),
        psi_std=np.where(psi_std > 1e-8, psi_std, 1.0),
        summary=SummaryScaler.fit(
            raw_summary(windows, t),
            summary_names(names),
            nominal_fraction=nominal_fraction,
            nominal_scale=nominal_scale,
        ),
        blind=BlindFeatures.fit(
            windows,
            t,
            names,
            mode=str(rng["mode"]),
            half_width=float(rng.get("half_width", 0.0)),
            exclude=tuple(settings.get("delta_exclude", ())),
            nominal_fraction=nominal_fraction,
            nominal_scale=nominal_scale,
            use_time=use_time,
        ),
        y_mean=float(y.mean()),
        y_std=float(y.std()),
    )
    feats = fm.make(psi, windows, t, pred, unit=data.segment_index(ends))
    resid = fm.y(y) - feats.mean
    tau = float(params["tau_delta"])
    if hyper is None:
        hyper = _cached_hyper(name, seed, regime, feats.take(is_val), resid[is_val], tau)
    hp = replace(hyper, tau_delta=tau, blind_shared=INITIAL_SHARING)
    gp = ProcessHypothesis(feats, hp)
    prog = settings.get("progress")
    kind = None if prog is None else str(prog["kind"])
    pool = AnchorPool(
        phi=feats.phi,
        y=fm.y(y),
        y0=baseline_from_windows(name, names, windows),
        progress=progress_from_windows(name, names, windows, t, kind),
        unit=data.segment_index(ends),
        ends=ends,
        feature_names=names,
        y_std=fm.y_std,
        half_width=None if prog is None else float(prog["half_width"]),
        time_in_background=use_time,
        always_background=(HISTORY_FEATURE[name],) if FORECAST[name] else (),
    )
    describer = Describer(
        resolve_path(config["path"]),
        names,
        windows,
        t,
        scaling=data.scaling,
        target_feature=HISTORY_FEATURE.get(name),
        same_time_half_width=float(rng["half_width"]) if rng["mode"] == "same_time" else None,
    )
    return DatasetContext(name, config, settings, params, data, split, spec, fm, hp, gp, pool, describer)


def _cached_hyper(name: str, seed: int, regime: str, fit: RecordFeatures, resid: np.ndarray, tau: float) -> Hyper:
    """超参数只依赖训练池与专用模型：同一检查点只在验证段上拟合一次。训练上 delta = 0，共享程度不影响拟合。"""

    path = checkpoint_path(name, seed, regime).with_name(f"seed{seed}_hyper.json")
    if path.exists():
        return Hyper(**read_json(path))
    hp = fit_hyper(fit, resid, tau)
    write_json(path, hp.as_dict())
    return hp


STREAM_UNIT_OFFSET = 10**6


@dataclass
class PreparedStream:
    inputs: StreamInputs
    features: RecordFeatures
    prediction: np.ndarray  # 专用模型预测（数据集尺度）


def stream_inputs(ctx: DatasetContext, windows: np.ndarray, time_pos: np.ndarray, unit: np.ndarray) -> PreparedStream:
    """一组按流顺序排列的窗口 -> 在线流程的输入（先验均值与协方差等）。不使用标签。"""

    windows = np.asarray(windows)
    pred = ctx.specialist.predict_windows(windows)
    psi = ctx.specialist.features_windows(windows)
    # 流上的单元编号加偏移，与训练池的单元编号不重合
    feats = ctx.fm.make(psi, windows, time_pos, pred, unit=STREAM_UNIT_OFFSET + np.asarray(unit))
    mu0, cov0 = ctx.gp.posterior(feats)
    psi_cov, psi_var = ctx.gp.psi_weight_moments(feats)
    inputs = StreamInputs(
        unit=np.asarray(unit),
        mu0=mu0,
        cov0=cov0,
        phi=feats.phi,
        progress=progress_from_windows(ctx.name, ctx.feature_names, windows, time_pos, ctx.progress_kind),
        y0=baseline_from_windows(ctx.name, ctx.feature_names, windows),
        bar_delta=ctx.fm.blind.saturated(windows, time_pos),
        blind_names=ctx.fm.blind.names,
        delta=feats.delta,
        tau_delta=ctx.hp.tau_delta,
        blind_shared=ctx.hp.blind_shared,
        psi_cov=psi_cov,
        psi_var=psi_var,
    )
    return PreparedStream(inputs, feats, pred)


def hypotheses(ctx: DatasetContext, inputs: StreamInputs, features: RecordFeatures) -> list[StreamInputs]:
    """共享程度 nu 的各候选（``sharing_prior``，均匀先验）：盲区核 tau^2 DD'[nu + (1 - nu) c_rbf] 对 nu 线性，
    训练上 delta = 0，条件化不受影响，所以各候选的先验协方差只差盲区部分。"""

    hp = ctx.hp
    k1 = kernel(features, features, replace(hp, blind_shared=1.0), parts=True)[1]
    k0 = kernel(features, features, replace(hp, blind_shared=0.0), parts=True)[1]
    base = hp.blind_shared * k1 + (1.0 - hp.blind_shared) * k0
    out = []
    for nu in ctx.params["sharing_prior"]:
        blind = float(nu) * k1 + (1.0 - float(nu)) * k0
        out.append(replace(inputs, cov0=inputs.cov0 - base + blind, blind_shared=float(nu)))
    return out


class HandOver:
    """把 ``StreamInputs`` 交给 ``run_stream`` 时只交出一次先验协方差：``run_stream`` 读取 ``cov0``
    后自行复制，这里随即丢掉引用，原矩阵在复制完成后即可释放（只省内存）。其余字段原样转发。"""

    def __init__(self, inputs: StreamInputs) -> None:
        self._inputs = inputs
        self._cov0 = inputs.cov0

    @property
    def cov0(self) -> np.ndarray:
        cov, self._cov0 = self._cov0, None
        if cov is None:
            raise RuntimeError("cov0 has already been handed over")
        return cov

    def __getattr__(self, name: str):
        return getattr(self._inputs, name)


def hand_over(inputs: list[StreamInputs]) -> list[HandOver]:
    """调用方须同时丢掉自己对这些 ``StreamInputs`` 的引用，内存才会释放。"""

    out = [HandOver(c) for c in inputs]
    for c in inputs:
        object.__setattr__(c, "cov0", None)
    return out
