"""专用预测模型：GRU 编码器 + 线性输出层。

LISU 只用编码器输出（输出层之前的特征）psi(h) 与输出层，二者在训练后冻结。
训练中恒定的输入在送入编码器前置零（``keep``），测试时的偏离只进入过程假设的 delta 部分。
"""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor, nn


class GRUEncoder(nn.Module):
    def __init__(self, *, input_dim: int, hidden_size: int, num_layers: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.output_dim = int(hidden_size)
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=float(dropout) if num_layers > 1 else 0.0,
        )

    def forward(self, inputs: Tensor) -> Tensor:
        _, hidden = self.gru(inputs)
        return hidden[-1]


class Forecaster(nn.Module):
    def __init__(self, *, input_dim: int, gru: dict, keep: np.ndarray) -> None:
        super().__init__()
        self.backbone = GRUEncoder(input_dim=input_dim, **gru)
        self.head = nn.Linear(self.backbone.output_dim, 1)
        self.register_buffer("keep", torch.as_tensor(np.asarray(keep, dtype=np.float32)))

    def features(self, x: Tensor) -> Tensor:
        """psi(h)：输出层之前的窗口表示。"""

        return self.backbone(x * self.keep)

    def forward(self, x: Tensor) -> Tensor:
        return self.head(self.features(x))
