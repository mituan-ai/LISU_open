<p align="center">
  <img src="./assets/readme/hero.zh-CN.svg" width="100%" alt="LISU：冻结的 GRU 只在没把握时请教大模型。示意图：工况变化后 GRU 偏离实测值，+LISU 请教几次大模型后回到实测值附近。">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.14-1D6B73?style=flat-square&logo=python&logoColor=white&labelColor=16191E" alt="Python 3.14">
  <img src="https://img.shields.io/badge/pytorch-2.15-C2410C?style=flat-square&logo=pytorch&logoColor=white&labelColor=16191E" alt="PyTorch 2.15">
  <img src="https://img.shields.io/badge/env-uv-6A6F77?style=flat-square&logo=uv&logoColor=white&labelColor=16191E" alt="uv">
  <img src="https://img.shields.io/badge/license-MIT-1D6B73?style=flat-square&labelColor=16191E" alt="MIT License">
  <br>
  <a href="./README.md">English</a> · <b>简体中文</b>
</p>

论文 *LLM-in-the-Loop Self-Updating of Industrial Predictors* 的代码。

GRU 训练一次后冻结，与通用大模型共用一个高斯过程。何时请教大模型、问哪条记录，由 GRU 自身的认知不确定性决定。
不用新工况的标签，也不重训。

<p align="center">
  <img src="./assets/readme/how-it-works.zh-CN.svg" width="100%" alt="每条记录：1 按 GRU 不确定性门控；2 大模型归因偏离根源；3 大模型判断该记录比背景相近、目标已知的训练记录更高还是更低；4 判定按标定可靠度作为软约束修正高斯过程。">
</p>

## 快速开始

```bash
uv sync --extra train --extra llm
cp configs/env/api.env configs/env/api.local.env   # 填 OpenAI 兼容接口的地址与密钥
uv run python scripts/train.py     --dataset thickener_dewatering
uv run python scripts/calibrate.py --dataset thickener_dewatering
uv run python scripts/run.py       --dataset thickener_dewatering --streams T1 regular
```

| 脚本 | 作用 | 输出 |
| --- | --- | --- |
| `train.py` | 训练 GRU | `outputs/models/` |
| `calibrate.py` | 在训练数据的分组留出上标定大模型判定的可靠度 | `outputs/calibration/` |
| `run.py` | 运行测试流，打印 GRU 与 +LISU 的 MAE / RMSE / R² | `outputs/runs/` |

- 加 `--max-epochs 2` 可快速跑通。没有 GPU 时用 CPU 训练。
- 不传 `--streams` 则运行全部测试流，已完成的流会跳过。
- 大模型看不到任何模型输出和测试标签，测试标签只用于评分。
- 大模型调用按提示词哈希缓存在 `outputs/llm_cache/`。默认判定模型为 `deepseek-flash`，思考档位 low（`configs/llm.yaml`）。

## 数据

| 数据集 | 任务 | 测试流 |
| --- | --- | ---: |
| `thickener_dewatering` | 30 分钟历史 → 10 分钟后的底流浓度（仿真） | 21 |
| `indpensim` | 120 步历史 → 离线青霉素浓度（IndPenSim） | 29 |
| `ladle_preheating` | 60 步历史 → 5 步后的钢包温度（现场数据） | 3 |

变更流的前几个单元保持原样，之后的单元发生变化。`streams.json` 把每条流标为 `regular`、`effective`、`stress`
或 `control`，标签只影响评分：变更流在变更段上评分，常规流在全流上评分，钢包流的两段分别评分。

钢包的 3 条测试流取自 8 个测试过程，被该流训练工况筛掉的窗口构成变更段。L1 用默认工况；L2、L3 需要单独训练和标定：

```bash
uv run python scripts/train.py     --dataset ladle_preheating --regime gas60   # L2
uv run python scripts/calibrate.py --dataset ladle_preheating --regime gas60
uv run python scripts/train.py     --dataset ladle_preheating --regime air04   # L3
uv run python scripts/calibrate.py --dataset ladle_preheating --regime air04
```

## 目录

```text
src/lisu/methods/     过程假设、门控、选对、提示词、标定、在线更新
src/lisu/             数据、GRU、训练、上下文组装、测试流
configs/              数据集、训练、LISU 参数、大模型登记表、API 模板
scripts/              train.py、calibrate.py、run.py
resources/datasets/   各数据集：
  data.npz                      训练数据
  PROCESS.md、task_spec.json    生成提示词所用的工艺说明与变量表
  streams.json、test_units.npz  测试流
```

## 许可

[MIT](./LICENSE)
