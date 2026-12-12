"""沿一条流在线运行 LISU：门控、归因、选对、判定与秩一更新。

记录按流的顺序到达。每条记录到达时先记下当时的后验预测（部署时真正可用的预测），再处理提问：
- 过程假设：共享程度 nu 的几个候选同时维护，权重按每个有效判定在各候选下的预测概率作贝叶斯更新，
  预测取混合；
- U_t：同单元最近 ``recent`` 条未问过的记录；
- 信息目标：一次判定对（候选，共享系数 theta）的信息量，theta = (w_psi, w_delta) 为 psi 与盲区两个有限秩部分
  的权重，与记录一同维护联合协方差；
- 门控：信息量的闭式上界。U_t 中所有记录的门控值都低于 epsilon 时不归因、不提问；
- 归因：单元内沿用上一次的结果；单元内尚无归因、出现新的超范围变量（自上次归因以来未出现过的
  bar_delta_j != 0），或距上次归因满 ``reattribute_every`` 条记录时重新归因；
- 选对：候选锚由 ``AnchorPool`` 给出，分数为有效判定的期望信息量乘以 q；最大分数不低于 epsilon 才问，
  每步至多 B 次，每条记录至多问一次；
- 判定：``judge(h, r, y_r, attribution)`` 返回 1（高于参照）、0（低于）或 None（弃判）；
- 更新：有效判定后作同矩秩一更新，可靠度取 rho(d_bg)。

判定与归因都以可调用对象传入（部署时为大模型）。本模块不接触任何待判记录的标签。
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import solve_triangular

from lisu.methods import judgment as J
from lisu.methods.anchors import AnchorPool
from lisu.methods.attribution import Attribution


@dataclass(frozen=True)
class OnlineConfig:
    epsilon: float = 0.02
    budget: int = 2
    recent: int = 20
    anchors: int = 64
    reattribute_every: int = 10

    @classmethod
    def from_mapping(cls, cfg: dict) -> OnlineConfig:
        return cls(
            epsilon=float(cfg["epsilon"]),
            budget=int(cfg["budget_per_step"]),
            recent=int(cfg["recent_unjudged"]),
            anchors=int(cfg["anchors_per_record"]),
            reattribute_every=int(cfg["reattribute_every"]),
        )


@dataclass(frozen=True)
class Reliability:
    """部署所用的判定参数：``select(att)`` 按归因给出 (标定层名, rho(d))，rho_max 为可靠度的上确界（门控用），
    s_eff 为等效分辨率，q 为有效判定率。"""

    select: Callable[[Attribution], tuple[str, Callable[[np.ndarray], np.ndarray]]]
    rho_max: float
    s_eff: float
    q: float


@dataclass
class StreamInputs:
    unit: np.ndarray  # (N,) 单元编号，同单元记录连续
    mu0: np.ndarray  # (N,) 先验均值（标准化单位）
    cov0: np.ndarray  # (N, N) 先验协方差
    phi: np.ndarray  # (N, 3d + 1) 标准化摘要特征
    progress: np.ndarray | None  # (N,) 进程坐标
    y0: np.ndarray  # (N,) 目标基准值（原始尺度）
    bar_delta: np.ndarray  # (N, d') 饱和后的盲区特征（重新归因的触发条件用）
    blind_names: tuple[str, ...]
    delta: np.ndarray  # (N, D_delta) 核中的盲区特征 delta(h)（含乘时间项）
    tau_delta: float
    blind_shared: float  # 共享程度 nu
    psi_cov: np.ndarray  # (N, D_psi) Cov(f, w_psi)，以训练池为条件
    psi_var: np.ndarray  # (D_psi, D_psi) Var(w_psi)，以训练池为条件


class SharedState:
    """共享系数 theta = (w_psi, w_delta) 与记录的联合二阶矩：C = Cov(f, theta)（N × P），P = Var(theta)（P × P）。

    每次有效判定的同矩秩一更新 Sigma <- Sigma - kappa Sigma(., h) Sigma(h, .) 同样作用于 (f, theta) 的联合协方差：
    C <- C - kappa Sigma(., h) c_h^T，P <- P - kappa c_h c_h^T，c_h = C[h]。
    v_b(h) = c_h^T P^+ c_h 为知道 theta 后能解释的 f(h) 方差。w_psi 与 w_delta 以训练池为条件后不相关
    （训练上 delta = 0）；w_delta 只取盲区影响的共享部分（方差 nu tau^2 I）。
    """

    def __init__(self, inputs: StreamInputs) -> None:
        d = np.asarray(inputs.delta, dtype=np.float64)
        s = inputs.blind_shared * inputs.tau_delta**2
        d_psi = inputs.psi_var.shape[0]
        var = np.zeros((d_psi + d.shape[1], d_psi + d.shape[1]))
        var[:d_psi, :d_psi] = inputs.psi_var
        var[d_psi:, d_psi:] = np.diag(np.full(d.shape[1], s))
        cov = np.hstack([inputs.psi_cov, s * d])
        # 白化：theta' = W^T theta，W = V Lambda^{-1/2}（丢掉 Var(theta) 中相对为零的方向，它们不带信息）。
        # v_b 对可逆的线性变换不变，于是 C' = C W、P' = I，之后 P' 只作秩一更新，用 Cholesky 求 v_b。
        lam, vec = np.linalg.eigh(0.5 * (var + var.T))
        keep = lam > 1e-10 * max(float(lam.max(initial=0.0)), 1e-300)
        self.C = cov @ (vec[:, keep] / np.sqrt(lam[keep]))
        self.P = np.eye(int(keep.sum()))
        self._map: np.ndarray | None = None  # M 使 v_b = ||M c||^2

    def _whitener(self) -> np.ndarray:
        """返回 M，使 c^T P^+ c = ||M c||^2：P 正定时 M = L^{-1}（Cholesky），否则取特征分解的伪逆平方根。"""

        if self._map is None:
            p = 0.5 * (self.P + self.P.T)
            try:
                low = np.linalg.cholesky(p)
                self._map = solve_triangular(low, np.eye(len(p)), lower=True, check_finite=False)
            except np.linalg.LinAlgError:  # 数值上失去正定性时退回特征分解
                lam, vec = np.linalg.eigh(p)
                keep = lam > 1e-12 * max(float(lam.max(initial=0.0)), 1e-300)
                self._map = (vec[:, keep] / np.sqrt(lam[keep])).T
        return self._map

    def explained(self, idx, v: np.ndarray) -> np.ndarray:
        """v_b，截断到 [0, v]。"""

        c = self.C[idx]
        if c.shape[1] == 0:
            return np.zeros(len(c))
        x = self._whitener() @ c.T
        return np.clip((x**2).sum(0), 0.0, v)

    def update(self, col: np.ndarray, h: int, kappa: float) -> None:
        """``col`` 为更新前的 Sigma(., h)，kappa = g^2 - H。"""

        c_h = self.C[h].copy()
        self.C -= kappa * np.outer(col, c_h)
        self.P -= kappa * np.outer(c_h, c_h)
        self._map = None


@dataclass
class StreamResult:
    arrival_mean: np.ndarray  # (N,) 到达时的后验均值（标准化单位）
    arrival_var: np.ndarray
    gate_open: np.ndarray  # (N,) 该步门控是否打开
    asks: list[dict] = field(default_factory=list)
    attributions: list[dict] = field(default_factory=list)
    weights: list[float] = field(default_factory=list)  # 各共享程度候选的最终权重

    @property
    def n_asks(self) -> int:
        return len(self.asks)


def run_stream(
    inputs: list[StreamInputs],
    pool: AnchorPool,
    rel: Reliability,
    cfg: OnlineConfig,
    attributor: Callable[[int], Attribution],
    judge: Callable[[int, int, float, Attribution], int | None],
    feature_names: tuple[str, ...],
) -> StreamResult:
    """沿一条流运行。``inputs`` 为共享程度的各候选（均匀先验）。"""

    comps = list(inputs)
    n_comp = len(comps)
    weights = np.full(n_comp, 1.0 / n_comp)
    weights = weights / weights.sum()
    base = comps[0]
    n = len(base.mu0)
    mus = [np.array(c.mu0, dtype=np.float64, copy=True) for c in comps]
    covs = [np.array(c.cov0, dtype=np.float64, copy=True) for c in comps]
    asked = np.zeros(n, dtype=bool)
    arrival_mean, arrival_var = np.empty(n), np.empty(n)
    gate_open = np.zeros(n, dtype=bool)
    result = StreamResult(arrival_mean, arrival_var, gate_open)
    state: dict[int, dict] = {}
    cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    pending: dict[int, list[int]] = {}
    trackers = [SharedState(c) for c in comps]
    s2 = rel.s_eff**2

    def target_var(m: int, idx) -> np.ndarray:
        return trackers[m].explained(idx, np.diag(covs[m])[idx])

    def gate_values(idx) -> np.ndarray:
        """q min{C(rho0), rho0^2 [I(Y; 候选) + sum_m w_m I(Y; theta | m)]}。"""

        v = np.array([np.diag(covs[m])[idx] for m in range(n_comp)])
        mu_ = np.array([mus[m][idx] for m in range(n_comp)])
        vt = np.array([np.clip(target_var(m, idx), 0.0, v[m]) for m in range(n_comp)])
        mean = weights @ mu_
        var_mix = weights @ (v + (mu_ - mean) ** 2)
        info_model = 0.5 * np.log(var_mix + s2) - weights @ (0.5 * np.log(v + s2))
        info_theta = weights @ (0.5 * np.log1p(vt / (s2 + v - vt)))
        return rel.q * np.minimum(J.capacity(rel.rho_max), rel.rho_max**2 * (np.maximum(info_model, 0) + info_theta))

    for t in range(n):
        vals = np.array([covs[m][t, t] for m in range(n_comp)])
        means = np.array([mus[m][t] for m in range(n_comp)])
        arrival_mean[t] = weights @ means
        arrival_var[t] = weights @ (vals + (means - arrival_mean[t]) ** 2)
        u = int(base.unit[t])
        st = state.setdefault(u, {"att": None, "version": -1, "since": 0, "seen": set()})
        st["since"] += 1
        queue = pending.setdefault(u, [])
        queue.append(t)
        recent = [i for i in reversed(queue) if not asked[i]][: cfg.recent]
        bounds = gate_values(recent)
        if bounds.max(initial=0.0) < cfg.epsilon:
            continue
        gate_open[t] = True

        oor = {base.blind_names[j] for j in np.flatnonzero(base.bar_delta[t] != 0)}
        if st["att"] is None or not oor <= st["seen"] or st["since"] >= cfg.reattribute_every:
            att = attributor(t)
            st.update(att=att, version=st["version"] + 1, since=0, seen=set(oor))
            result.attributions.append(
                {"t": t, "roots": list(att.roots), "driven": list(att.driven), "unexplained": list(att.unexplained)}
            )
        else:
            st["seen"] |= oor
        att, version = st["att"], st["version"]
        background = att.background(feature_names)
        stratum, rho_fn = rel.select(att)

        live = [h for h, b in zip(recent, bounds, strict=True) if b >= cfg.epsilon]
        for _ in range(cfg.budget):
            best = None
            v_t = [dict(zip(live, target_var(m, live), strict=True)) if live else {} for m in range(n_comp)]
            for h in live:
                if asked[h]:
                    continue
                key = (h, version)
                if key not in cache:
                    idx, dist = pool.candidates(
                        base.phi[h],
                        None if base.progress is None else base.progress[h],
                        background,
                        cfg.anchors,
                    )
                    cache[key] = (idx, dist, pool.reference(idx, base.y0[h]))
                idx, dist, y_r = cache[key]
                if idx.size == 0:
                    continue
                rho = rho_fn(dist)
                parts = [
                    J.answer_parts(mus[m][h], covs[m][h, h], v_t[m][h], y_r, rho, rel.s_eff) for m in range(n_comp)
                ]
                p_mix = sum(w * pc[0] for w, pc in zip(weights, parts, strict=True))
                cond = sum(w * pc[1] for w, pc in zip(weights, parts, strict=True))
                score = rel.q * np.maximum(J.h2(p_mix) - cond, 0.0)
                k = int(np.argmax(score))
                if best is None or score[k] > best[0]:
                    p_k = np.array([pc[0][k] for pc in parts])
                    best = (float(score[k]), h, int(idx[k]), float(dist[k]), float(y_r[k]), float(rho[k]), p_k)
            if best is None or best[0] < cfg.epsilon:
                break
            score, h, r, dist, y_r, rho, p_k = best
            asked[h] = True
            a = judge(h, r, y_r, att)
            record = {"t": t, "h": h, "r": r, "d_bg": dist, "y_r": y_r, "rho": rho, "stratum": stratum, "a": a}
            if a is not None:
                for m in range(n_comp):
                    col = covs[m][:, h].copy()
                    g, hh = J.update_inplace(mus[m], covs[m], h, int(a), y_r, rho, rel.s_eff)
                    trackers[m].update(col, h, g**2 - hh)
                lik = p_k if a == 1 else 1 - p_k  # 各候选下这个回答的预测概率
                weights = weights * lik / float(weights @ lik)
                record["weights"] = weights.tolist()
            result.asks.append(record)

    result.weights = weights.tolist()
    return result
