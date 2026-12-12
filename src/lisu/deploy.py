"""部署所需的组装：大模型配置、按标定文件选取的可靠度与大模型判定源。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from lisu.config import llm_entry
from lisu.io import ROOT
from lisu.llm import LLMConfig
from lisu.methods import calibrate as C
from lisu.methods.online import Reliability
from lisu.methods.oracle import LLMOracle, PromptBuilder
from lisu.records import FORECAST, targets, time_position
from lisu.training import context_key

CALIBRATION_DIR = ROOT / "outputs/calibration"


def llm_config() -> LLMConfig:
    return LLMConfig.from_mapping(llm_entry())


def calibration_path(name: str, regime: str = "") -> Path:
    return CALIBRATION_DIR / f"{context_key(name, regime)}.json"


def training_constants(ctx) -> frozenset:
    """训练池中恒定的输入（变量表中注明“训练中恒为 c”的变量）。"""

    return frozenset(n for n, c in zip(ctx.feature_names, ctx.describer.constant, strict=True) if c)


def load_reliability(name: str, constant: frozenset = frozenset(), regime: str = "") -> Reliability:
    """部署所用的可靠度：按第一根源选层；根源或连锁变化中有训练中恒定的变量（``constant``）时取最低一层；
    分辨率与 q 取全体估计。"""

    path = calibration_path(name, regime)
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist; calibrate first with scripts/calibrate.py")
    cal = json.loads(path.read_text(encoding="utf-8"))
    pooled = C.Calibration.from_params(cal["fit"]["pooled"])
    strata = {k: C.Calibration.from_params(p) for k, p in cal["fit"]["strata"].items()}
    s_eff = float(np.sqrt(pooled.s**2 + cal["sigma_eta"] ** 2))

    def select(att):
        return C.deployed_rho(strata, C.root_stratum(att.roots), bool(constant & {*att.roots, *att.driven}))

    return Reliability(select=select, rho_max=C.deployed_rho_max(strata), s_eff=s_eff, q=pooled.q)


def make_oracle(ctx, windows: np.ndarray, time_pos: np.ndarray, config: LLMConfig) -> LLMOracle:
    """大模型判定源：record(i) 为流上第 i 条记录，anchor(r) 为锚池第 r 条（窗口、时间位置、实测目标）。"""

    data, ends = ctx.data, ctx.pool.ends

    def record(i: int):
        return np.asarray(windows[i]), float(time_pos[i])

    def anchor(r: int):
        e = ends[r : r + 1]
        return data.windows(e)[0], float(time_position(data, e)[0]), float(targets(data, e)[0])

    builder = PromptBuilder(ctx.describer, forecast=FORECAST[ctx.name])
    return LLMOracle(builder, config, ctx.feature_names, record, anchor)
