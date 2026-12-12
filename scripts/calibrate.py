"""在训练池上标定判定的可靠度（调用大模型；需先训练同一数据集与工况的专用模型）。

    uv run --extra llm python scripts/calibrate.py --dataset thickener_dewatering [--seed 2024]
    uv run --extra llm python scripts/calibrate.py --dataset ladle_preheating --regime gas60

标定只用训练数据：训练单元分组轮流留出，对留出记录与其余各组中的锚作两种顺序的对照判定。
结果写在 outputs/calibration/<数据集[+工况]>.json，同一数据集（工况）的各个种子共用。
"""

from __future__ import annotations

import argparse

from lisu.calibration import calibrate
from lisu.context import load_data
from lisu.deploy import calibration_path, llm_config
from lisu.io import ROOT, write_json

DATASETS = ("indpensim", "thickener_dewatering", "ladle_preheating")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--regime", default="", help="钢包的其他训练工况：gas60 或 air04")
    parser.add_argument("--seed", type=int, default=2024, help="专用模型的种子")
    parser.add_argument("--workers", type=int, default=16, help="并发的大模型请求数")
    args = parser.parse_args()
    report = calibrate(
        args.dataset, args.seed, load_data(args.dataset, args.regime), llm_config(), workers=args.workers
    )
    path = calibration_path(args.dataset, args.regime)
    write_json(path, report)
    s = report["fit"]["summary"]
    print(f"saved {path.relative_to(ROOT)}: {s['n_asked']} pairs, valid accuracy {s['accuracy_valid']:.3f}")


if __name__ == "__main__":
    main()
