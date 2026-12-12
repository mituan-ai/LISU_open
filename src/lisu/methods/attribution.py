"""根源归因的结果（大模型归因见 ``oracle.py``）。"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Attribution:
    roots: tuple[str, ...]
    driven: tuple[str, ...] = ()
    unexplained: tuple[str, ...] = ()
    reason: str = ""

    def background(self, names: tuple[str, ...]) -> list[str]:
        """背景 = 全部变量 − 根源 − 连锁变化（无法归因的偏离留在背景中）。"""

        excluded = set(self.roots) | set(self.driven)
        return [n for n in names if n not in excluded]
