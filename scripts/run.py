"""在测试流上运行 LISU 并评分（调用大模型；需先训练与标定）。

    uv run --extra llm python scripts/run.py --dataset thickener_dewatering [--streams T1 regular] [--seed 2024]

每条流的输出写在 outputs/runs/<数据集>/seed<种子>/<流>.npz（真值、段、GRU 与 LISU 的到达时预测）
与同名 .json（提问、归因与权重）；已完成的流跳过。最后按流打印 GRU 与 +LISU 的 MAE、RMSE、R²：
变更流取变更段，常规流取全流，钢包分别给出常规段与变更段。测试标签只在评分时使用。
"""

from __future__ import annotations

import argparse
import os

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_key, "1")  # 多条流在线程中并发，BLAS 取单线程

import threading  # noqa: E402
import traceback  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402

from lisu.context import build_context, load_data  # noqa: E402
from lisu.deploy import llm_config  # noqa: E402
from lisu.io import ROOT, write_json  # noqa: E402
from lisu.streams import UNITS, load_stream, metrics, run, scored, stream_index  # noqa: E402

DATASETS = ("indpensim", "thickener_dewatering", "ladle_preheating")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--streams", nargs="*", help="只跑这些流（默认全部）")
    parser.add_argument("--seed", type=int, default=2024, help="专用模型的种子")
    parser.add_argument("--workers", type=int, default=8, help="并发运行的流数")
    args = parser.parse_args()
    name = args.dataset
    index = stream_index(name)
    sids = args.streams or list(index)
    out = ROOT / "outputs/runs" / name / f"seed{args.seed}"
    llm = llm_config()
    contexts: dict[str, tuple] = {}
    lock = threading.Lock()

    def context(regime: str):
        with lock:  # 每个训练工况只组装一次上下文；先验构造也串行，限制峰值内存
            if regime not in contexts:
                loaded = load_data(name, regime)
                contexts[regime] = (loaded, build_context(name, args.seed, loaded=loaded))
            return contexts[regime]

    def work(sid: str) -> None:
        if (out / f"{sid}.json").exists():
            return
        try:
            loaded, ctx = context(index[sid].get("regime", ""))
            stream = load_stream(name, sid, loaded)
            arrays, record = run(ctx, stream, llm)
            out.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(out / f"{sid}.npz", **arrays)
            write_json(out / f"{sid}.json", {"stream": sid, "group": stream.group, **record})
            print(f"{sid}: {record['n_asks']} asks, {record['n_valid']} valid, {record['seconds']:.0f}s", flush=True)
        except Exception:
            print(f"{sid}: FAILED\n{traceback.format_exc()}", flush=True)

    with ThreadPoolExecutor(max(1, args.workers)) as pool:
        list(pool.map(work, sids))

    unit = UNITS[name][0]
    head = f"{'stream':10s} {'group':9s} {'subset':8s} {'n':>6s}"
    print(f"\n{head}  GRU MAE / RMSE / R2  ->  +LISU MAE / RMSE / R2  ({unit})")
    for sid in sids:
        if not (out / f"{sid}.npz").exists():
            continue
        z = np.load(out / f"{sid}.npz")
        group = index[sid]["group"]
        for subset, mask in scored(name, group, z["segment"]):
            if not mask.any():
                continue
            g, m = metrics(name, z["y"][mask], z["gru"][mask]), metrics(name, z["y"][mask], z["lisu"][mask])
            gru = f"{g['MAE']:.4g} / {g['RMSE']:.4g} / {g['R2']:.3f}"
            lisu = f"{m['MAE']:.4g} / {m['RMSE']:.4g} / {m['R2']:.3f}"
            print(f"{sid:10s} {group:9s} {subset:8s} {int(mask.sum()):6d}  {gru}  ->  {lisu}")


if __name__ == "__main__":
    main()
