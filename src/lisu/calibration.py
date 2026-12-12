"""可靠度标定的流程：分组留出、抽样、归因、随机选锚、两种顺序的对照，以及分层拟合。

只用训练池（训练段 + 验证段）的输入与标签：
- 训练单元按单元的输入均值聚成 ``calibration_groups`` 组，整组轮流留出；
  变量表、训练范围与锚只取自其余各组（``build_context(include_segments=...)``）。
- 每个留出单元均匀抽取至多 ``per_unit`` 条记录（按时间顺序）。归因照部署方式执行：单元内第一条记录归因，
  之后出现自上次归因以来未见过的超范围变量时重新归因，否则沿用。
- 在候选锚（进程坐标范围内按背景差异取 64 条）中均匀随机取一条作对照，两种顺序各问一次。
- 真值与参照值按全训练池的目标尺度标准化（与部署所用的尺度相同）。

拟合与分层见 ``methods/calibrate.py``。
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

from lisu.config import lisu_config
from lisu.context import DatasetContext, build_context, stream_inputs
from lisu.data import StreamDataset, pool_ends
from lisu.methods import calibrate as C
from lisu.methods.attribution import Attribution
from lisu.methods.oracle import LLMOracle, PromptBuilder
from lisu.records import FORECAST, targets, time_position


def unit_groups(data: StreamDataset, pool_segments: np.ndarray, pool_ends_: np.ndarray, k: int, seed: int = 0) -> dict:
    """按单元的输入均值聚成 k 组：返回 {段号: 组号}。"""

    from scipy.cluster.vq import kmeans2

    seg = data.segment_index(pool_ends_)
    units = [u for u in np.asarray(pool_segments) if np.any(seg == u)]
    means = np.stack([data.windows(pool_ends_[seg == u]).mean(axis=(0, 1)) for u in units])
    sd = means.std(axis=0)
    z = (means[:, sd > 1e-12] - means[:, sd > 1e-12].mean(axis=0)) / sd[sd > 1e-12]
    _, labels = kmeans2(z, k, seed=seed, minit="++")
    return {int(u): int(g) for u, g in zip(units, labels, strict=True)}


@dataclass
class GroupPlan:
    group: int
    ctx: DatasetContext  # 只含其余各组的上下文
    windows: np.ndarray  # (n, L, d) 抽中的留出记录
    time_pos: np.ndarray
    unit: np.ndarray  # 段号
    y_std: np.ndarray  # 真值，按全训练池尺度标准化
    phi: np.ndarray
    progress: np.ndarray | None
    y0: np.ndarray
    attribute_at: np.ndarray  # (n,) 该记录所用归因的记录下标（单元内第一条或出现新超范围变量的记录）


def plan_groups(name: str, seed: int, *, per_unit: int, loaded, rng_seed: int = 0):
    config, data, split = loaded
    ctx_full = build_context(name, seed, loaded=loaded)
    tr, va = pool_ends(data, split, config)
    ends_all = np.concatenate([tr, va])
    segs = np.concatenate([split.train, split.validation])
    groups = unit_groups(data, segs, ends_all, int(ctx_full.params["calibration_groups"]))
    rng = np.random.default_rng(rng_seed)
    seg_of = data.segment_index(ends_all)
    plans = []
    for g in sorted(set(groups.values())):
        held = sorted(u for u, gg in groups.items() if gg == g)
        keep = np.array([u for u, gg in groups.items() if gg != g])
        ctx = build_context(name, seed, include_segments=keep, hyper=ctx_full.hp, loaded=loaded)
        picked = []
        for u in held:
            e = ends_all[seg_of == u]
            if e.size:
                picked.append(np.sort(rng.choice(e, size=min(per_unit, e.size), replace=False)))
        ends = np.concatenate(picked)
        w = data.windows(ends).astype(np.float64)
        t = time_position(data, ends)
        unit = data.segment_index(ends)
        prep = stream_inputs(ctx, w, t, unit)
        bar = prep.inputs.bar_delta
        names = prep.inputs.blind_names
        at = np.empty(len(ends), dtype=int)
        seen: dict[int, tuple[int, set]] = {}
        for i in range(len(ends)):
            oor = {names[j] for j in np.flatnonzero(bar[i] != 0)}
            u = int(unit[i])
            if u not in seen or not oor <= seen[u][1]:
                seen[u] = (i, set(oor))
            else:
                seen[u][1].update(oor)
            at[i] = seen[u][0]
        y_std = ctx_full.fm.y(targets(data, ends))
        plans.append(GroupPlan(g, ctx, w, t, unit, y_std, prep.inputs.phi, prep.inputs.progress, prep.inputs.y0, at))
    return ctx_full, groups, plans


def pick_anchor(plan: GroupPlan, i: int, att: Attribution, k: int, rng: np.random.Generator):
    """候选锚中均匀随机取一条；返回 (锚下标, 背景差异, 参照值（组上下文尺度）) 或 None（没有候选）。"""

    pool = plan.ctx.pool
    prog = None if plan.progress is None else plan.progress[i]
    idx, dist = pool.candidates(plan.phi[i], prog, att.background(plan.ctx.feature_names), k)
    if idx.size == 0:
        return None
    j = int(rng.integers(idx.size))
    r = int(idx[j])
    return r, float(dist[j]), float(pool.reference(np.array([r]), plan.y0[i])[0])


def make_oracle(plan: GroupPlan, config) -> LLMOracle:
    ctx = plan.ctx

    def record(i: int):
        return plan.windows[i], float(plan.time_pos[i])

    def anchor(r: int):
        e = ctx.pool.ends[r : r + 1]
        return ctx.data.windows(e)[0], float(time_position(ctx.data, e)[0]), float(targets(ctx.data, e)[0])

    builder = PromptBuilder(ctx.describer, forecast=FORECAST[ctx.name])
    return LLMOracle(builder, config, ctx.feature_names, record, anchor)


def run_group(
    plan: GroupPlan, oracle: LLMOracle, ctx_full: DatasetContext, *, rng_seed: int, workers: int
) -> list[dict]:
    """一个留出组：先归因（各触发记录并行），再对每条记录随机选锚、两种顺序对照（并行）。"""

    at = sorted(set(plan.attribute_at.tolist()))
    with ThreadPoolExecutor(workers) as pool:
        atts = dict(zip(at, pool.map(oracle.attribute, at), strict=True))
    anchors = int(ctx_full.params["anchors_per_record"])
    rows, jobs = [], []
    for i in range(len(plan.y_std)):
        att = atts[int(plan.attribute_at[i])]
        pick = pick_anchor(plan, i, att, anchors, np.random.default_rng([rng_seed, plan.group, i]))
        row = {"unit": int(plan.unit[i]), "roots": list(att.roots), "y": float(plan.y_std[i])}
        if pick is None:
            rows.append({**row, "asked": False})
            continue
        r, d_bg, y_r_group = pick
        # 组上下文的标准化值 -> 全训练池的标准化值
        y_r = float(ctx_full.fm.y(np.array([y_r_group * plan.ctx.fm.y_std + plan.ctx.fm.y_mean]))[0])
        rows.append({**row, "i": i, "r": r, "d_bg": d_bg, "y_r_group": y_r_group, "y_r": y_r, "asked": True})
        jobs.append(len(rows) - 1)

    def judge(k: int):
        x = rows[k]
        return oracle.judge(x["i"], x["r"], x["y_r_group"], atts[int(plan.attribute_at[x["i"]])])

    with ThreadPoolExecutor(max(workers // 2, 1)) as pool:
        verdicts = list(pool.map(judge, jobs))
    for k, a in zip(jobs, verdicts, strict=True):
        rows[k]["a"] = a
    return rows


def fit_calibration(rows: list[dict], alpha: float) -> dict:
    """全体拟合与按第一根源分层（分辨率固定为全体的估计）。"""

    asked = [r for r in rows if r["asked"]]
    d = np.array([r["d_bg"] for r in asked])
    y = np.array([r["y"] for r in asked])
    yr = np.array([r["y_r"] for r in asked])
    a = np.array([-1 if r["a"] is None else r["a"] for r in asked])
    valid = a >= 0
    units = np.array([r["unit"] for r in asked])
    strata = np.array([C.root_stratum(r["roots"]) for r in asked], dtype=object)
    pooled = C.fit(d, y, yr, a, valid, units, alpha=alpha)
    by_root = C.fit_strata(d, y, yr, a, valid, units, strata, alpha=alpha, s_fixed=pooled.s)
    return {
        "pooled": pooled.params(),
        "strata": {k: c.params() for k, c in by_root.items()},
        "summary": {
            "pooled": pooled.as_dict(),
            "strata": {k: {**c.as_dict(), "eligible": C.eligible(c)} for k, c in by_root.items()},
            "deployed_rho_max": C.deployed_rho_max(by_root),
            "n_asked": len(asked),
            "accuracy_valid": float(np.mean(a[valid] == (y[valid] > yr[valid]))) if valid.any() else None,
        },
    }


def calibrate(name: str, seed: int, loaded, config, *, workers: int = 16, log=print) -> dict:
    """在训练池上标定一个数据集（训练工况）的可靠度。"""

    cfg, data, split = loaded
    n_units = len(np.unique(data.segment_index(np.concatenate(pool_ends(data, split, cfg)))))
    params = lisu_config()
    per_unit = int(np.ceil(int(params["calibration_records"]) / n_units))
    ctx_full, groups, plans = plan_groups(name, seed, per_unit=per_unit, loaded=loaded)
    rows = []
    for plan in plans:
        rows += run_group(plan, make_oracle(plan, config), ctx_full, rng_seed=seed, workers=workers)
        log(f"group {plan.group}: {len(plan.y_std)} records, {len(set(plan.attribute_at.tolist()))} attributions")
    return {
        "dataset": name,
        "model": config.model,
        "seed": seed,
        "sigma_eta": ctx_full.hp.sigma_eta,
        "fit": fit_calibration(rows, float(params["calibration_alpha"])),
        "rows": rows,
    }
