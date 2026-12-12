"""测试流：读取、运行与评分。

- IndPenSim 与浓密：``streams.json`` 列出每条流依次由哪些单元（批次、episode）组成，以及每个单元内各段的长度；
  单元的窗口、时间位置与目标在 ``test_units.npz`` 中。
- 钢包：8 个测试过程按时间顺序拼成一条流，被该工况训练筛选排除的窗口为变更段（post），保留的为常规段。

段标签：regular（不变单元）、pre（变更单元的变化之前）、transition（变化后不足半个窗口）、post、recovered（恢复常规）。
流的分组（regular、effective、stress、control）与段标签只用于评分，不进入方法，也不提供给大模型。
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass

import numpy as np

from lisu.config import dataset_config
from lisu.context import DatasetContext, hand_over, hypotheses, stream_inputs
from lisu.data import filter_ends
from lisu.deploy import load_reliability, make_oracle, training_constants
from lisu.io import read_json, resolve_path
from lisu.llm import LLMConfig
from lisu.methods.online import OnlineConfig, run_stream
from lisu.records import targets, time_position

# 评分的物理单位：浓密为原始值 × 100 的百分数；钢包温度为 MinMax 尺度 × 667 °C
UNITS = {"ladle_preheating": ("°C", 667.0), "thickener_dewatering": ("%", 100.0), "indpensim": ("g/L", 1.0)}
_PREPARE = threading.Lock()  # 先验构造串行：几条流并发时限制峰值内存


@dataclass
class Stream:
    sid: str
    group: str
    regime: str
    windows: np.ndarray  # (N, L, d)
    time_pos: np.ndarray  # (N,)
    y: np.ndarray  # (N,) 真值，只用于评分
    unit: np.ndarray  # (N,) 单元编号（同单元连续）
    segment: np.ndarray  # (N,) 段标签，只用于评分


def stream_index(name: str) -> dict[str, dict]:
    return read_json(resolve_path(dataset_config(name)["path"]) / "streams.json")["streams"]


def load_stream(name: str, sid: str, loaded=None) -> Stream:
    """``loaded`` 为钢包该流训练工况的 ``context.load_data`` 结果。"""

    spec = stream_index(name)[sid]
    if name == "ladle_preheating":
        return _ladle_stream(sid, spec, loaded)
    xs, ts, ys, units, segs = [], [], [], [], []
    with np.load(resolve_path(dataset_config(name)["path"]) / "test_units.npz") as z:
        for k, (uid, runs) in enumerate(spec["units"]):
            xs.append(z[f"{uid}_x"])
            ts.append(z[f"{uid}_t"])
            ys.append(z[f"{uid}_y"])
            units.append(np.full(len(ys[-1]), k))
            segs.append(np.concatenate([np.full(n, label, dtype=object) for label, n in runs]))
    cat = np.concatenate
    return Stream(sid, spec["group"], "", cat(xs), cat(ts), cat(ys), cat(units), cat(segs))


def _ladle_stream(sid: str, spec: dict, loaded) -> Stream:
    config, data, split = loaded
    order = sorted((int(u) for u in split.test), key=lambda u: data.segments[u].start)
    ends = [data.ends(np.asarray([u]), labelled=True) for u in order]
    ends_all = np.concatenate(ends)
    kept = set(filter_ends(data, ends_all, config["train_filter"]).tolist())
    return Stream(
        sid,
        spec["group"],
        spec["regime"],
        data.windows(ends_all).astype(np.float64),
        time_position(data, ends_all),
        targets(data, ends_all),
        np.concatenate([np.full(len(e), k) for k, e in enumerate(ends)]),
        np.array(["regular" if e in kept else "post" for e in ends_all.tolist()], dtype=object),
    )


def run(ctx: DatasetContext, stream: Stream, llm: LLMConfig) -> tuple[dict[str, np.ndarray], dict]:
    """在一条流上运行 LISU：返回到达时的专用模型预测与 LISU 预测（数据集尺度），以及提问与归因记录。"""

    t0 = time.perf_counter()
    with _PREPARE:
        prep = stream_inputs(ctx, stream.windows, stream.time_pos, stream.unit)
        comps = hypotheses(ctx, prep.inputs, prep.features)
        prep.inputs.cov0 = None  # 各候选已各自持有协方差
    rel = load_reliability(ctx.name, training_constants(ctx), stream.regime)
    oracle = make_oracle(ctx, stream.windows, stream.time_pos, llm)
    res = run_stream(
        hand_over(comps),
        ctx.pool,
        rel,
        OnlineConfig.from_mapping(ctx.params),
        oracle.attribute,
        oracle.judge,
        ctx.feature_names,
    )
    del comps
    arrays = {
        "y": stream.y,
        "segment": stream.segment.astype(str),
        "unit": stream.unit,
        "gru": prep.prediction,
        "lisu": ctx.fm.y_inverse(res.arrival_mean),
        "lisu_var": (res.arrival_var + ctx.hp.sigma_eta**2) * ctx.fm.y_std**2,
    }
    record = {
        "n_records": len(stream.y),
        "n_asks": res.n_asks,
        "n_valid": int(sum(a["a"] is not None for a in res.asks)),
        "n_attributions": len(res.attributions),
        "sharing_weights": res.weights,
        "seconds": time.perf_counter() - t0,
        "asks": res.asks,
        "attributions": res.attributions,
    }
    return arrays, record


def scored(name: str, group: str, segment: np.ndarray) -> list[tuple[str, np.ndarray]]:
    """评分子集：变更流取变更段（post），常规流取全流；钢包一条流分别给出常规段与变更段。"""

    if name == "ladle_preheating":
        return [("regular", segment == "regular"), ("post", segment == "post")]
    if group == "regular":
        return [("all", np.ones(len(segment), bool))]
    return [("post", segment == "post")]


def metrics(name: str, y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    scale = UNITS[name][1]
    e = (p - y) * scale
    ss = float(np.sum((y - y.mean()) ** 2))
    return {
        "MAE": float(np.mean(np.abs(e))),
        "RMSE": float(np.sqrt(np.mean(e**2))),
        "R2": float(1.0 - np.sum((p - y) ** 2) / ss) if ss > 0 else float("nan"),
    }
