<p align="center">
  <img src="./assets/readme/hero.svg" width="100%" alt="LISU: a frozen GRU asks an LLM only when it is unsure. Schematic: after a regime change the GRU drifts, while +LISU returns to the measured values after a few LLM questions.">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.14-1D6B73?style=flat-square&logo=python&logoColor=white&labelColor=16191E" alt="Python 3.14">
  <img src="https://img.shields.io/badge/pytorch-2.15-C2410C?style=flat-square&logo=pytorch&logoColor=white&labelColor=16191E" alt="PyTorch 2.15">
  <img src="https://img.shields.io/badge/env-uv-6A6F77?style=flat-square&logo=uv&logoColor=white&labelColor=16191E" alt="uv">
  <img src="https://img.shields.io/badge/license-MIT-1D6B73?style=flat-square&labelColor=16191E" alt="MIT License">
  <br>
  <b>English</b> · <a href="./README.zh-CN.md">简体中文</a>
</p>

Code for *LLM-in-the-Loop Self-Updating of Industrial Predictors*.

The GRU is trained once and then frozen. It shares one Gaussian process with a general-purpose LLM, and its own
epistemic uncertainty decides when to ask the LLM and about which record. No labels from the new regime, no retraining.

<p align="center">
  <img src="./assets/readme/how-it-works.svg" width="100%" alt="Per record: 1 gate on GRU uncertainty, 2 LLM attributes the root cause, 3 LLM says whether the record is above or below a similar training record with a known target, 4 the answer, weighted by calibrated reliability, updates the Gaussian process as a soft constraint.">
</p>

## Quick start

```bash
uv sync --extra train --extra llm
cp configs/env/api.env configs/env/api.local.env   # OpenAI-compatible endpoint and key
uv run python scripts/train.py     --dataset thickener_dewatering
uv run python scripts/calibrate.py --dataset thickener_dewatering
uv run python scripts/run.py       --dataset thickener_dewatering --streams T1 regular
```

| Script | Does | Writes to |
| --- | --- | --- |
| `train.py` | trains the GRU | `outputs/models/` |
| `calibrate.py` | calibrates LLM reliability on held-out groups of training data | `outputs/calibration/` |
| `run.py` | runs the test streams, prints MAE / RMSE / R² for GRU and +LISU | `outputs/runs/` |

- `--max-epochs 2` gives a quick smoke run. Without a GPU, training falls back to CPU.
- Omit `--streams` to run every stream. Finished streams are skipped.
- The LLM never sees model outputs or test labels. Test labels are used only for scoring.
- LLM calls are cached by prompt hash in `outputs/llm_cache/`. The default judge is `deepseek-flash` with low reasoning effort (`configs/llm.yaml`).

## Data

| Dataset | Task | Streams |
| --- | --- | ---: |
| `thickener_dewatering` | 30-min history → underflow concentration 10 min ahead (simulated) | 21 |
| `indpensim` | 120-step history → offline penicillin concentration (IndPenSim) | 29 |
| `ladle_preheating` | 60-step history → ladle temperature 5 steps ahead (field data) | 3 |

A changed stream keeps its first units as they are and changes the rest. `streams.json` tags each stream
`regular`, `effective`, `stress` or `control`; the tag only affects scoring. Changed streams are scored on the
changed segment, regular streams on the whole stream, and ladle
streams on both segments separately.

The three ladle streams come from the eight test processes. Windows that the stream's training filter excluded form
the changed segment. L1 uses the default regime; L2 and L3 need their own GRU and calibration:

```bash
uv run python scripts/train.py     --dataset ladle_preheating --regime gas60   # L2
uv run python scripts/calibrate.py --dataset ladle_preheating --regime gas60
uv run python scripts/train.py     --dataset ladle_preheating --regime air04   # L3
uv run python scripts/calibrate.py --dataset ladle_preheating --regime air04
```

## Layout

```text
src/lisu/methods/     process hypothesis, gating, pair selection, prompts, calibration, online update
src/lisu/             data, GRU, training, context assembly, test streams
configs/              datasets, training, LISU parameters, LLM registry, API template
scripts/              train.py, calibrate.py, run.py
resources/datasets/   per dataset:
  data.npz                      training data
  PROCESS.md, task_spec.json    process notes and variable table the prompts are built from
  streams.json, test_units.npz  test streams
```

## License

[MIT](./LICENSE)
