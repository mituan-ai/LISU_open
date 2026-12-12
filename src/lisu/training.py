"""专用模型的训练、保存与读取（AdamW、验证 RMSE 早停、ReduceLROnPlateau）。

只训练单个目标列（``records.TARGET_INDEX``）；训练中恒定的输入在送入编码器前置零。
检查点在 outputs/models/<数据集[+工况]>/seed<种子>.pt。
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from lisu.data import Normalization, StreamDataset
from lisu.io import ROOT
from lisu.model import Forecaster
from lisu.records import TARGET_INDEX

MODELS = ROOT / "outputs/models"


@dataclass
class Specialist:
    model: Forecaster
    normalization: Normalization
    target_index: int
    device: torch.device

    @torch.no_grad()
    def _run(self, windows: np.ndarray, fn, batch: int = 512) -> np.ndarray:
        self.model.eval()
        out = []
        for i in range(0, len(windows), batch):
            x = self.normalization.inputs(np.asarray(windows[i : i + batch]))
            out.append(fn(torch.as_tensor(x, device=self.device)).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0,))

    def predict_windows(self, windows: np.ndarray) -> np.ndarray:
        """窗口数组 (N, L, d) 上的预测（数据集尺度）。"""

        z = self._run(windows, self.model)[:, 0]
        return z * float(self.normalization.target_std[self.target_index]) + float(
            self.normalization.target_mean[self.target_index]
        )

    def features_windows(self, windows: np.ndarray) -> np.ndarray:
        return self._run(windows, self.model.features).astype(np.float64)

    def predict(self, data: StreamDataset, ends: np.ndarray) -> np.ndarray:
        return self.predict_windows(data.windows(ends))

    def features(self, data: StreamDataset, ends: np.ndarray) -> np.ndarray:
        return self.features_windows(data.windows(ends))


def context_key(dataset: str, regime: str = "") -> str:
    """数据集与训练工况的标识（钢包 gas60、air04 的训练池不同）。"""

    return f"{dataset}+{regime}" if regime else dataset


def checkpoint_path(dataset: str, seed: int, regime: str = "") -> Path:
    return MODELS / context_key(dataset, regime) / f"seed{seed}.pt"


def _device(name: str = "cuda") -> torch.device:
    return torch.device(name if torch.cuda.is_available() else "cpu")


def train_specialist(
    data: StreamDataset,
    train_ends: np.ndarray,
    validation_ends: np.ndarray,
    *,
    training: dict[str, Any],
    seed: int,
    log=print,
) -> Specialist:
    """在训练窗口上训练，按验证窗口的 RMSE 早停。输入统计只取训练窗口覆盖的行。"""

    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    device = _device(training.get("device", "cuda"))
    j = TARGET_INDEX[data.name]
    rows = np.unique((np.asarray(train_ends)[:, None] + np.arange(-data.window_size + 1, 1)).reshape(-1))
    norm = Normalization.fit(data.values[rows], data.targets[train_ends])
    constant = data.values[rows].std(axis=0) <= 1e-8 * np.maximum(np.abs(data.values[rows].mean(axis=0)), 1.0)
    model = Forecaster(input_dim=len(data.feature_names), gru=training["gru"], keep=~constant).to(device)

    def tensors(ends):
        x = torch.as_tensor(norm.inputs(data.windows(ends)), device=device)
        y = torch.as_tensor(norm.targets(data.targets[ends])[:, j : j + 1], device=device)
        return x, y

    xt, yt = tensors(train_ends)
    xv, yv = tensors(validation_ends)
    opt = torch.optim.AdamW(model.parameters(), lr=training["learning_rate"], weight_decay=training["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, factor=training["scheduler_factor"], patience=training["scheduler_patience"], min_lr=training["min_lr"]
    )
    gen = torch.Generator(device="cpu").manual_seed(seed)
    best, best_state, wait = np.inf, None, 0
    loss_fn = nn.MSELoss()
    batch = int(training["batch_size"])
    for epoch in range(int(training["max_epochs"])):  # noqa: B007
        model.train()
        order = torch.randperm(len(xt), generator=gen).to(device)
        for i in range(0, len(xt), batch):
            idx = order[i : i + batch]
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xt[idx]), yt[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), training["gradient_clip_norm"])
            opt.step()
        model.eval()
        with torch.no_grad():
            pred = torch.cat([model(xv[k : k + 512]) for k in range(0, len(xv), 512)])
            val = float(torch.sqrt(torch.mean((pred - yv) ** 2)))
        sched.step(val)
        if val < best * (1 - training["early_stopping_rel_delta"]):
            best, best_state, wait = val, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= int(training["early_stopping_patience"]):
                break
    model.load_state_dict(best_state)
    log(f"{epoch + 1} epochs, best validation RMSE (standardized) {best:.4f}")
    return Specialist(model=model, normalization=norm, target_index=j, device=device)


def save_specialist(spec: Specialist, path: Path, gru: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "gru": dict(gru),
        "input_dim": int(spec.model.keep.numel()),
        "keep": spec.model.keep.detach().cpu().numpy(),
        "state_dict": {k: v.detach().cpu() for k, v in spec.model.state_dict().items()},
        "normalization": {k: np.asarray(v) for k, v in spec.normalization.__dict__.items()},
        "target_index": spec.target_index,
    }
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def load_specialist(dataset: str, seed: int, regime: str = "") -> Specialist:
    path = checkpoint_path(dataset, seed, regime)
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist; train it first with scripts/train.py")
    device = _device()
    obj = torch.load(path, weights_only=False, map_location=device)
    model = Forecaster(input_dim=obj["input_dim"], gru=obj["gru"], keep=obj["keep"])
    model.load_state_dict(obj["state_dict"])
    return Specialist(
        model=model.to(device),
        normalization=Normalization(**obj["normalization"]),
        target_index=int(obj["target_index"]),
        device=device,
    )
