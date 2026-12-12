"""可靠度标定。

似然：P(a = 1 | y*, r, a != 弃判) = (1 - rho)/2 + rho * Phi((y* - y_r)/s)，ln rho = omega0 - omega1 * d_bg，
omega = (ln rho0, 1/lambda)，omega0 <= 0，omega1 >= 0。
- MAP 用弱先验：rho0 ~ Beta(2, 2)；omega1 * median(d) ~ Exp(1)；ln s ~ N(ln 0.3, 1.5)。
- 协方差按训练单元聚类估计（夹心估计，同一单元的判定彼此相关），乘小样本因子 G/(G-1)。
- 部署取同时下界 ln rho_hat(d) = omega0 - omega1 d - sqrt(2 F_{2,G-1,1-alpha} (1,-d) Sigma (1,-d)^T)，
  即 omega 椭圆上对 exp(omega0 - omega1 d) 的下确界，对所有 d 同时成立；它对 d 不一定单调，
  门控用其在 [0, d_max] 上的最大值。
- 有效判定率 q 取有效判定（两种顺序一致且非弃判）的比例。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtr
from scipy.stats import f as f_dist


@dataclass(frozen=True)
class Calibration:
    omega0: float
    omega1: float
    s: float
    q: float
    cov_omega: np.ndarray  # (2, 2)
    crit: float  # 2 F_{2, G-1, 1-alpha}
    n_valid: int
    n_total: int
    n_units: int
    d_max: float

    @property
    def rho0(self) -> float:
        return float(np.exp(self.omega0))

    def rho(self, d) -> np.ndarray:
        return np.exp(self.omega0 - self.omega1 * np.asarray(d, dtype=np.float64))

    def rho_lower(self, d) -> np.ndarray:
        d = np.asarray(d, dtype=np.float64)
        x = np.stack([np.ones_like(d), -d], axis=-1)
        half = np.sqrt(np.maximum(self.crit * np.einsum("...i,ij,...j->...", x, self.cov_omega, x), 0.0))
        return np.clip(np.exp(self.omega0 - self.omega1 * d - half), 0.0, 1.0 - 1e-9)

    def rho_lower_max(self) -> float:
        grid = np.linspace(0.0, max(self.d_max, 1e-6), 401)
        return float(self.rho_lower(grid).max())

    def params(self) -> dict:
        """可由 ``Calibration.from_params`` 还原的全部字段。"""

        return {
            "omega0": self.omega0,
            "omega1": self.omega1,
            "s": self.s,
            "q": self.q,
            "cov_omega": np.asarray(self.cov_omega).tolist(),
            "crit": self.crit,
            "n_valid": self.n_valid,
            "n_total": self.n_total,
            "n_units": self.n_units,
            "d_max": self.d_max,
        }

    @classmethod
    def from_params(cls, p: dict) -> Calibration:
        return cls(
            float(p["omega0"]),
            float(p["omega1"]),
            float(p["s"]),
            float(p["q"]),
            np.asarray(p["cov_omega"], dtype=np.float64),
            float(p["crit"]),
            int(p["n_valid"]),
            int(p["n_total"]),
            int(p["n_units"]),
            float(p["d_max"]),
        )

    def as_dict(self) -> dict:
        return {
            "rho0": self.rho0,
            "lambda": float(1 / self.omega1) if self.omega1 > 0 else float("inf"),
            "s": self.s,
            "q": self.q,
            "cov_omega": self.cov_omega.tolist(),
            "crit": self.crit,
            "n_valid": self.n_valid,
            "n_total": self.n_total,
            "n_units": self.n_units,
            "rho_lower_at": {f"{d:.2f}": float(self.rho_lower(d)) for d in (0.0, 0.25, 0.5, 1.0, 2.0)},
            "rho_lower_max": self.rho_lower_max(),
        }


def _loglik_terms(theta: np.ndarray, d, y, yr, a) -> np.ndarray:
    omega0, omega1, log_s = theta
    rho = np.clip(np.exp(omega0 - omega1 * d), 0.0, 1.0 - 1e-9)
    p = np.clip((1 - rho) / 2 + rho * ndtr((y - yr) / np.exp(log_s)), 1e-12, 1 - 1e-12)
    return a * np.log(p) + (1 - a) * np.log(1 - p)


def _log_prior(theta: np.ndarray, d_med: float) -> float:
    omega0, omega1, log_s = theta
    rho0 = np.exp(omega0)
    # rho0 ~ Beta(2, 2)：p(rho0) ∝ rho0 (1 - rho0)，换元 d rho0 / d omega0 = rho0
    lp = 2 * omega0 + np.log(max(1 - rho0, 1e-12))
    # omega1 * median(d) ~ Exp(1)，取线性延拓：可行域 omega1 >= 0 上与原式相同，
    # 估计落在边界 omega1 = 0 时，数值 Hessian 不再跨过 max(omega1, 0) 的折点而虚增曲率
    lp += -omega1 * d_med
    lp += -0.5 * ((log_s - np.log(0.3)) / 1.5) ** 2
    return float(lp)


def _num_grad(fun, x: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    g = np.zeros_like(x)
    for i in range(len(x)):
        e = np.zeros_like(x)
        e[i] = eps
        g[i] = (fun(x + e) - fun(x - e)) / (2 * eps)
    return g


def _num_hess(fun, x: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    n = len(x)
    h = np.zeros((n, n))
    for i in range(n):
        for j in range(i, n):
            ei, ej = np.zeros(n), np.zeros(n)
            ei[i], ej[j] = eps, eps
            h[i, j] = h[j, i] = (fun(x + ei + ej) - fun(x + ei - ej) - fun(x - ei + ej) + fun(x - ei - ej)) / (
                4 * eps**2
            )
    return h


def fit(d, y, yr, a, valid, units, *, alpha: float = 0.1, s_fixed: float | None = None) -> Calibration:
    """d, y, yr：每次提问的背景差异、待判记录真值、参照值（标准化单位）；a：有效判定（1 高 / 0 低）；
    valid：是否为有效判定；units：每次提问所属的训练单元（聚类协方差用）。
    ``s_fixed``：分辨率固定为给定值，只估计 omega（分层时用全体判定的分辨率，各层只估可靠度）。"""

    d, y, yr = (np.asarray(t, dtype=np.float64) for t in (d, y, yr))
    a, valid, units = np.asarray(a, dtype=np.float64), np.asarray(valid, dtype=bool), np.asarray(units)
    de, ye, yre, ae, ue = d[valid], y[valid], yr[valid], a[valid], units[valid]
    d_med = max(float(np.median(d)) if len(d) else 1.0, 1e-3)
    q = float(valid.mean()) if len(valid) else 0.0
    groups = np.unique(ue)
    n_units = len(groups)
    if len(de) < 5 or n_units < 3:
        return Calibration(
            -20.0,
            0.0,
            0.3,
            q,
            np.zeros((2, 2)),
            0.0,  # 样本不足：rho 取 e^-20，不单独使用（见 eligible）
            int(valid.sum()),
            len(d),
            n_units,
            float(d.max()) if len(d) else 1.0,
        )

    k = 3 if s_fixed is None else 2

    def full(th):
        return th if s_fixed is None else np.r_[th, np.log(s_fixed)]

    def neg_post(th):
        theta_ = full(th)
        return -float(_loglik_terms(theta_, de, ye, yre, ae).sum()) - _log_prior(theta_, d_med)

    bounds = [(-8.0, -1e-6), (0.0, 50.0), (np.log(1e-3), np.log(10.0))][:k]
    starts = (
        [np.log(0.6), 1.0 / d_med, np.log(0.3)],
        [np.log(0.9), 0.1 / d_med, np.log(0.1)],
        [np.log(0.3), 3.0 / d_med, np.log(1.0)],
    )
    best = min(
        (minimize(neg_post, np.array(s0[:k]), method="L-BFGS-B", bounds=bounds) for s0 in starts),
        key=lambda r: r.fun,
    )
    th = best.x
    theta = full(th)
    hess = _num_hess(neg_post, th)
    meat = np.zeros((k, k))
    for g in groups:
        m = ue == g
        sc = _num_grad(lambda t_, m=m: float(_loglik_terms(full(t_), de[m], ye[m], yre[m], ae[m]).sum()), th)
        meat += np.outer(sc, sc)
    meat *= n_units / max(n_units - 1, 1)
    try:
        bread = np.linalg.inv(hess)
    except np.linalg.LinAlgError:
        bread = np.linalg.pinv(hess)
    cov = bread @ meat @ bread
    crit = 2.0 * float(f_dist.ppf(1 - alpha, 2, max(n_units - 1, 1)))
    return Calibration(
        float(theta[0]),
        float(theta[1]),
        float(np.exp(theta[2])),
        q,
        cov[:2, :2],
        crit,
        int(valid.sum()),
        len(d),
        n_units,
        float(d.max()),
    )


def fit_strata(
    d, y, yr, a, valid, units, strata, *, alpha: float = 0.1, s_fixed: float | None = None
) -> dict[str, Calibration]:
    """按根源类型分层估计。"""

    strata = np.asarray(strata, dtype=object)
    out = {}
    for name in sorted(set(strata.tolist()), key=str):
        m = strata == name
        out[str(name)] = fit(
            np.asarray(d)[m],
            np.asarray(y)[m],
            np.asarray(yr)[m],
            np.asarray(a)[m],
            np.asarray(valid)[m],
            np.asarray(units)[m],
            alpha=alpha,
            s_fixed=s_fixed,
        )
    return out


MIN_STRATUM_VALID = 20  # 一层至少有这么多有效判定、且来自至少 3 个单元，才单独使用


def eligible(cal: Calibration) -> bool:
    return cal.n_valid >= MIN_STRATUM_VALID and cal.n_units >= 3


def root_stratum(roots) -> str:
    """分层键：第一根源；没有根源时为 none。"""

    return str(roots[0]) if len(roots) else "none"


def deployed_rho(strata: dict[str, Calibration], key: str, never_varied: bool = False):
    """部署所用的可靠度 rho_hat(d)：根源或其连锁变化中有训练中从未变化的变量（``never_varied``）时，取各合格层
    同时下界的逐点最小值；否则第一根源有足够样本的层时取该层的同时下界，样本不足时同样取最小值。
    返回 (所用的层名, 函数)。"""

    ok = {k: c for k, c in strata.items() if eligible(c)}
    if key in ok and not never_varied:
        return key, ok[key].rho_lower
    if not ok:
        return "none_eligible", lambda d: np.zeros(np.shape(d))
    cals = list(ok.values())
    return "lowest", lambda d: np.min([c.rho_lower(d) for c in cals], axis=0)


def deployed_rho_max(strata: dict[str, Calibration]) -> float:
    """门控用的可靠度上界：各合格层同时下界的最大值中取最大（门控在归因之前计算）。"""

    vals = [c.rho_lower_max() for c in strata.values() if eligible(c)]
    return max(vals, default=0.0)
