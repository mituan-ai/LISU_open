"""判定似然下的选对分数、门控所用的信道容量与同矩秩一更新。

判定似然：P(a = 1 | f) = (1 - rho)/2 + rho Phi((f - y_r)/s_eff)。全部在标准化目标单位（训练目标标准差为 1）下计算。
参照值 y_r 已换算好（软测量为锚的实测值；预报为 y(r) + y0(h) - y0(r)），本模块不区分两类任务。
"""

from __future__ import annotations

import numpy as np
from scipy.linalg.blas import dger
from scipy.special import ndtr

_GH_X, _GH_W = np.polynomial.hermite_e.hermegauss(32)
_GH_W = _GH_W / _GH_W.sum()
SQRT2PI = np.sqrt(2 * np.pi)


def phi(x):
    return np.exp(-0.5 * np.square(x)) / SQRT2PI


def h2(p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p))


def capacity(rho):
    """交叉概率 (1 - rho)/2 的二元对称信道的容量 ln2 - h2((1 + rho)/2)。"""

    return np.log(2.0) - h2((1 + np.asarray(rho, dtype=np.float64)) / 2)


def blind_split(v, v_b, s_eff):
    """盲区信息量的等效参数：(v_b, sqrt(s_eff^2 + v_u))，v_u = v - v_b 为知道盲区系数后仍剩的方差。"""

    v = np.maximum(np.asarray(v, dtype=np.float64), 0.0)
    v_b = np.clip(np.asarray(v_b, dtype=np.float64), 0.0, v)
    return v_b, np.sqrt(s_eff**2 + v - v_b)


def answer_parts(mu, v, v_t, y_r, rho, s_eff):
    """一次有效判定的 (P(a = 1), H(a | 目标))：目标可解释的方差为 v_t、剩余 v - v_t 并入等效分辨率。

    几个过程假设的混合下，一次判定关于（假设，共享系数）的信息量为 h2(sum w_m P_m) - sum w_m H_m。
    ``mu``、``v``、``v_t`` 为标量，``y_r``、``rho`` 可为数组。
    """

    v_t, s_t = blind_split(v, v_t, s_eff)
    y_r, rho = np.broadcast_arrays(np.asarray(y_r, dtype=np.float64), np.asarray(rho, dtype=np.float64))
    p = (1 - rho) / 2 + rho * ndtr((float(mu) - y_r) / np.sqrt(s_eff**2 + max(float(v), 0.0)))
    z = float(mu) + np.sqrt(float(v_t)) * _GH_X
    cond = h2((1 - rho[..., None]) / 2 + rho[..., None] * ndtr((z - y_r[..., None]) / float(s_t))) @ _GH_W
    return p, cond


def step_coefficients(
    mu_h: float, v_h: float, a: int, y_r: float, rho: float, s_eff: float
) -> tuple[float, float, float]:
    """有效判定 a 后的同矩一步系数：返回 (g, H, u)，Delta mu(x) = Sigma(x, h) g。"""

    sign = 2 * a - 1
    denom = np.sqrt(s_eff**2 + v_h)
    u = sign * (mu_h - y_r) / denom
    z = (1 - rho) / 2 + rho * ndtr(u)
    g = sign * rho * phi(u) / (z * denom)
    hh = -rho * u * phi(u) / (z * (s_eff**2 + v_h))
    return float(g), float(hh), float(u)


def update_inplace(mu: np.ndarray, cov: np.ndarray, h: int, a: int, y_r: float, rho: float, s_eff: float):
    """有效判定 a（1 高于 / 0 低于）后的同矩秩一更新，原地修改 mu 与 cov（BLAS 秩一更新，不另分配 N×N 内存）。
    返回 (g, H)。"""

    v = float(cov[h, h])
    if v <= 0:
        return 0.0, 0.0
    g, hh, _ = step_coefficients(float(mu[h]), v, a, y_r, rho, s_eff)
    col = cov[:, h].copy()
    mu += col * g
    if cov.flags.c_contiguous and cov.dtype == np.float64:
        dger(-(g**2 - hh), col, col, a=cov.T, overwrite_a=1)  # cov.T 为 F 连续视图；对称秩一更新，转置不影响
    else:
        cov -= np.multiply.outer(col, col * (g**2 - hh))
    return g, hh
