"""过程假设：以训练数据为条件的高斯过程。

f(h) = m(h) + g(h)，先验均值 m(h) 为冻结专用模型的预测，g 的核为
    k(h, h') = a * psi~(h)^T psi~(h') / D_psi
               + tau_delta^2 delta(h)^T delta(h') [nu + (1 - nu) c(h, h')]
               + tau_g^2 c(h, h') 1[同一单元],
    c(h, h') = exp(-||phi(h) - phi(h')||^2 / (2 ell^2 D_phi)),
psi~ 为按训练窗口标准化的主干特征，phi、delta 见 ``summary.py``，nu 为盲区影响跨记录共享的占比。
全部在标准化目标单位（训练目标标准差为 1）下计算。

超参数 (a, tau_g, ell, sigma_eta) 由专用模型未拟合的验证段上残差的边际似然（加弱对数正态先验）确定。
后验均值取专用模型预测（专用模型已用过训练标签，不重复拟合）；协方差只让 psi 部分以训练池为条件，
psi 部分的不确定性随输出层的拟合而缩小。tau_delta 无法由训练数据估计（训练中 delta 恒为 0），取训练目标的标准差。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import minimize

from lisu.methods.summary import BlindFeatures, SummaryScaler, raw_summary


@dataclass(frozen=True)
class RecordFeatures:
    """一组记录的数值表示（标准化单位）。"""

    psi: np.ndarray  # (N, D_psi)，已标准化
    phi: np.ndarray  # (N, D_phi)
    delta: np.ndarray  # (N, D_delta)
    mean: np.ndarray  # (N,) 专用模型预测，标准化目标单位
    unit: np.ndarray  # (N,) 所属单元（批次、episode、过程）

    def take(self, index) -> RecordFeatures:
        return RecordFeatures(self.psi[index], self.phi[index], self.delta[index], self.mean[index], self.unit[index])

    def __len__(self) -> int:
        return len(self.mean)


@dataclass(frozen=True)
class Hyper:
    a: float
    tau_g: float
    ell: float
    sigma_eta: float
    tau_delta: float
    blind_shared: float = 1.0  # 盲区影响中跨记录共享的先验方差占比 nu

    def as_dict(self) -> dict[str, float]:
        return {k: float(v) for k, v in self.__dict__.items()}


def _sqdist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.maximum((a**2).sum(1)[:, None] + (b**2).sum(1)[None, :] - 2 * a @ b.T, 0.0)


def kernel(x: RecordFeatures, y: RecordFeatures, hp: Hyper, *, parts: bool = False):
    """psi、盲区与残差三部分之和；``parts`` 时分别返回。"""

    lin = hp.a * (x.psi @ y.psi.T) / x.psi.shape[1]
    corr = np.exp(-_sqdist(x.phi, y.phi) / (2 * hp.ell**2 * x.phi.shape[1]))
    dd = x.delta @ y.delta.T
    nu = hp.blind_shared
    dlt = hp.tau_delta**2 * dd * (nu + (1 - nu) * corr) if nu < 1 else hp.tau_delta**2 * dd
    rbf = hp.tau_g**2 * corr * (np.asarray(x.unit)[:, None] == np.asarray(y.unit)[None, :])
    return (lin, dlt, rbf) if parts else lin + dlt + rbf


_PRIOR = {  # 标准化目标单位下的弱对数正态先验：(对数中心, 对数标准差)
    "a": (np.log(0.1), 2.0),
    "tau_g": (np.log(0.3), 2.0),
    "ell": (np.log(1.0), 1.5),
    "sigma_eta": (np.log(0.2), 2.0),
}


def fit_hyper(fit: RecordFeatures, resid: np.ndarray, tau_delta: float) -> Hyper:
    """在 ``fit`` 记录（验证段，专用模型未拟合）上按边际似然 + 弱先验估计超参数。"""

    names = ("a", "tau_g", "ell", "sigma_eta")
    resid = np.asarray(resid, dtype=np.float64)

    def unpack(theta):
        return Hyper(*np.exp(theta), tau_delta=tau_delta)

    def objective(theta):
        hp = unpack(theta)
        k = kernel(fit, fit, hp) + (hp.sigma_eta**2 + 1e-8) * np.eye(len(fit))
        try:
            c, low = cho_factor(k, lower=True, overwrite_a=True)
        except np.linalg.LinAlgError:
            return 1e10
        alpha = cho_solve((c, low), resid)
        nll = 0.5 * resid @ alpha + np.log(np.diag(c)).sum() + 0.5 * len(fit) * np.log(2 * np.pi)
        prior = sum(0.5 * ((t - _PRIOR[n][0]) / _PRIOR[n][1]) ** 2 for t, n in zip(theta, names, strict=True))
        return nll + prior

    sd = max(float(np.std(resid)), 1e-3)
    starts = [
        np.array([_PRIOR[n][0] for n in names]),
        np.log([0.5, 0.5, 2.0, sd]),
        np.log([0.05, 0.1, 0.5, sd / 2]),
    ]
    best = min(
        (minimize(objective, s, method="L-BFGS-B", bounds=[(-12, 6)] * 4) for s in starts),
        key=lambda r: r.fun,
    )
    return unpack(best.x)


class ProcessHypothesis:
    """以训练池为条件的过程假设 (mu_0, Sigma_0)。"""

    def __init__(self, cond: RecordFeatures, hp: Hyper) -> None:
        self.cond, self.hp = cond, hp
        k = kernel(cond, cond, hp)
        k[np.diag_indices_from(k)] += hp.sigma_eta**2 + 1e-8
        self.chol = cho_factor(k, lower=True, overwrite_a=True)

    def _psi_cross(self, q: RecordFeatures) -> np.ndarray:
        """k(q, X) 中以训练数据为条件的部分（psi 部分）。"""

        return kernel(q, self.cond, self.hp, parts=True)[0]

    def posterior(self, q: RecordFeatures) -> tuple[np.ndarray, np.ndarray]:
        """查询记录的先验均值（专用模型预测，标准化单位）与协方差。"""

        v = solve_triangular(self.chol[0], self._psi_cross(q).T, lower=True, check_finite=False)
        cov = kernel(q, q, self.hp) - v.T @ v
        return q.mean.copy(), 0.5 * (cov + cov.T)

    def psi_weight_moments(self, q: RecordFeatures) -> tuple[np.ndarray, np.ndarray]:
        """psi 部分的权重 w_psi（g_psi(h) = psi~(h)^T w_psi，先验 N(0, a/D I)）以训练池为条件的二阶矩。

        返回 (Cov(f(q), w_psi)，形状 (M, D)；Var(w_psi)，形状 (D, D))：
        Cov = s2 psi~(q) - s2 k_psi(q, X) K^-1 Psi~_X，Var = s2 I - s2^2 Psi~_X^T K^-1 Psi~_X，s2 = a / D。
        """

        d = self.cond.psi.shape[1]
        s2 = self.hp.a / d
        if not hasattr(self, "_kinv_psi"):
            self._kinv_psi = cho_solve(self.chol, self.cond.psi)  # (N, D)
        cov = s2 * q.psi - s2 * self._psi_cross(q) @ self._kinv_psi
        var = s2 * np.eye(d) - s2**2 * self.cond.psi.T @ self._kinv_psi
        return cov, 0.5 * (var + var.T)


@dataclass(frozen=True)
class FeatureMaker:
    """把窗口、时间位置与专用模型输出转换为 ``RecordFeatures``。"""

    psi_mean: np.ndarray
    psi_std: np.ndarray
    summary: SummaryScaler
    blind: BlindFeatures
    y_mean: float
    y_std: float

    def make(
        self, psi: np.ndarray, windows: np.ndarray, time_pos: np.ndarray, prediction: np.ndarray, unit: np.ndarray
    ) -> RecordFeatures:
        return RecordFeatures(
            psi=(np.asarray(psi, dtype=np.float64) - self.psi_mean) / self.psi_std,
            phi=self.summary.phi(raw_summary(windows, time_pos)),
            delta=self.blind.delta(windows, time_pos),
            mean=self.y(prediction),
            unit=np.asarray(unit),
        )

    def y(self, values: np.ndarray) -> np.ndarray:
        return (np.asarray(values, dtype=np.float64) - self.y_mean) / self.y_std

    def y_inverse(self, values: np.ndarray) -> np.ndarray:
        return np.asarray(values, dtype=np.float64) * self.y_std + self.y_mean
