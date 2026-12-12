"""配置读取：数据集、训练、LISU 参数与大模型登记表。"""

from __future__ import annotations

from typing import Any

from lisu.io import ROOT, expand_env, load_api_env_files, load_yaml

CONFIG_DIR = ROOT / "configs"


def dataset_config(name: str, regime: str = "") -> dict[str, Any]:
    """``regime`` 为数据集配置 ``regimes`` 中的训练工况（钢包 gas60、air04）：换训练池的筛选规则。"""

    config = load_yaml(CONFIG_DIR / "datasets" / f"{name}.yaml")
    if regime:
        config = {**config, "train_filter": config["regimes"][regime], "regime": regime}
    return config


def training_config() -> dict[str, Any]:
    return load_yaml(CONFIG_DIR / "training.yaml")


def lisu_config() -> dict[str, Any]:
    return load_yaml(CONFIG_DIR / "lisu.yaml")


def llm_entry() -> dict[str, Any]:
    """configs/llm.yaml 中的默认模型条目，地址与密钥变量名已展开。"""

    load_api_env_files()
    table = load_yaml(CONFIG_DIR / "llm.yaml")
    name = str(table["default"])
    return expand_env({**table.get("defaults", {}), **table["models"][name], "model": name})
