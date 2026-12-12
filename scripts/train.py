"""训练专用模型（GRU）。

    uv run python scripts/train.py --dataset thickener_dewatering [--seed 2024]
    uv run python scripts/train.py --dataset ladle_preheating --regime gas60

检查点写在 outputs/models/<数据集[+工况]>/seed<种子>.pt。钢包的三个测试流各用一个训练工况：
L1 为默认工况，L2 为 gas60，L3 为 air04。
"""

from __future__ import annotations

import argparse
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # cuBLAS 的确定性设置须在 CUDA 初始化前

from lisu.config import training_config  # noqa: E402
from lisu.context import load_data  # noqa: E402
from lisu.data import pool_ends  # noqa: E402
from lisu.io import ROOT  # noqa: E402
from lisu.training import checkpoint_path, save_specialist, train_specialist  # noqa: E402

DATASETS = ("indpensim", "thickener_dewatering", "ladle_preheating")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--regime", default="", help="钢包的其他训练工况：gas60 或 air04")
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--max-epochs", type=int, help="覆盖 configs/training.yaml 的轮数上限")
    args = parser.parse_args()
    config, data, split = load_data(args.dataset, args.regime)
    training = training_config()
    if args.max_epochs:
        training["max_epochs"] = args.max_epochs
    train_ends, validation_ends = pool_ends(data, split, config)
    spec = train_specialist(data, train_ends, validation_ends, training=training, seed=args.seed)
    path = checkpoint_path(args.dataset, args.seed, args.regime)
    save_specialist(spec, path, training["gru"])
    print(f"saved {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
