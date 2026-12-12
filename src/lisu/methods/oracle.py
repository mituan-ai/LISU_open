"""根源归因与机理对照的大模型调用（三个数据集共用）。

- 大模型调用一律经本模块，按 (模型, 提示词) 的哈希缓存在 outputs/llm_cache/；同一提示词不重复调用。
- 对照判定按两种呈现顺序各问一次（并行），两次一致才计为有效判定，否则记弃判。
- 预报任务比较未来的变化量：给出已知记录的当前值与预测时点的实测值，问待判记录的变化更大还是更小；
  判定“变化更大”即 y*(h) > y(r) + y0(h) - y0(r)。
- 提示词只由 ``Describer`` 生成（PROCESS.md、task_spec 的变量与 prompt 字段、记录本身），
  不含数值模型输出，不含待判记录的标签。
"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from lisu.io import ROOT, sha256_text
from lisu.llm import LLMConfig, call_llm, parse_json_response, patiently
from lisu.methods.attribution import Attribution
from lisu.methods.describe import Describer

CACHE = ROOT / "outputs/llm_cache"
_LOCK = threading.Lock()

ATTRIBUTE = """# 根源归因
[角色] 你是{process}的工艺工程师，只依据工艺知识和下面的记录作判断。
[工艺说明]
{process_text}
[变量表]
{table}
[记录]
{record}
[任务] 1. 找出这条记录相对训练期偏离的根源：哪些是操作改变或外部扰动。
       2. 指出由这些根源带出的连锁变化。无法归因的偏离不要硬归，单独列出。
       变量名必须与变量表中的名称完全一致；没有偏离时各列表留空。
[输出] 只输出 JSON：{{"roots": [...], "driven": [...], "unexplained": [...], "reason": "一句话"}}"""

CONTRAST = """# 机理对照
[角色] 你是{process}的工艺工程师，只依据工艺知识和下面的记录作判断。
[工艺说明]
{process_text}
[变量表]
{table}
[根源与连锁变化] 待判记录相对训练期的根源：{roots}；连锁变化：{driven}；无法归因的偏离：{unexplained}。
{first_title}
{first}
{second_title}
{second}
[任务] {task}
       几处差异作用相反、无法判断哪一处占优时，回答无法判定。
[输出] 只输出 JSON：{{"decisive": "变量/阶段", "mechanism": "一句话", "verdict": "unknown_higher" | "unknown_lower" | "undecided"}}"""


def variable_names(items, names: tuple[str, ...]) -> tuple[str, ...]:
    """归因列表中的变量名（保持顺序、去重）。大模型偶尔不按要求只写变量名，而是写成带说明的句子
    （“煤气阀门开度：窗口内由 30% 升至 57%…”）或对象（{"variable": ..., "evidence": ...}）：
    句子取开头的变量名，开头不是变量名时取句中唯一出现的变量名；对象取其中第一个能这样识别的字符串。
    识别不出的条目丢弃。"""

    longest_first = sorted(names, key=len, reverse=True)

    def one(text: str) -> str | None:
        text = text.strip()
        if text in names:
            return text
        head = next((n for n in longest_first if text.startswith(n)), None)
        if head is not None:
            return head
        inside = [n for n in names if n in text]
        return inside[0] if len(inside) == 1 else None

    out: list[str] = []
    for item in items or []:
        texts = [v for v in item.values() if isinstance(v, str)] if isinstance(item, dict) else [item]
        name = next((n for t in texts if isinstance(t, str) and (n := one(t)) is not None), None)
        if name is not None and name not in out:
            out.append(name)
    return tuple(out)


def cache_key(prompt: str, config: LLMConfig) -> str:
    """（模型，思考档位，提示词）的哈希。"""

    return sha256_text(config.model + "\n" + config.mode + "\n" + prompt)


def _cached_call(prompt: str, config: LLMConfig) -> dict:
    key = cache_key(prompt, config)
    path = CACHE / f"{key}.json"
    if path.exists():
        return {**json.loads(path.read_text(encoding="utf-8")), "cached": True}
    reply = patiently(lambda: call_llm(prompt, config))
    try:
        parsed = parse_json_response(reply.text)
        error = None
    except Exception as exc:  # 无法解析的回答记为失败，不重试
        parsed, error = None, f"{type(exc).__name__}: {exc}"
    record = {
        "model": reply.model,
        "mode": config.mode,
        "prompt": prompt,
        "text": reply.text,
        "parsed": parsed,
        "error": error,
        "finish_reason": reply.finish_reason,
        "usage": reply.usage,
        "seconds": reply.seconds,
    }
    with _LOCK:
        CACHE.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
    return {**record, "cached": False}


def _cost_fields(rec: dict) -> dict:
    """一次调用的用量与耗时（缓存命中时为当初调用的数字，另记 cached）。"""

    return {"usage": rec.get("usage") or {}, "seconds": rec.get("seconds"), "cached": bool(rec.get("cached"))}


def combine(v0: str, v1: str) -> int | None:
    """两种顺序一致才计入：1 高、0 低、None 弃判。"""

    if v0 == v1 == "higher":
        return 1
    if v0 == v1 == "lower":
        return 0
    return None


class PromptBuilder:
    """只负责生成提示词（不调用大模型），便于检查提示词合规。"""

    def __init__(self, describer: Describer, *, forecast: bool) -> None:
        self.d, self.forecast = describer, forecast
        self.p = describer.prompt

    def attribute(self, window: np.ndarray, time_pos: float) -> str:
        return ATTRIBUTE.format(
            process=self.p["process_name"],
            process_text=self.d.process_text,
            table=self.d.variable_table(time_pos),
            record=self.d.record(window, time_pos),
        )

    def contrast(
        self,
        unknown: tuple[np.ndarray, float],
        known: tuple[np.ndarray, float, float],
        att: Attribution,
        order: int,
    ) -> str:
        """unknown = (窗口, 时间位置)；known = (窗口, 时间位置, 实测目标的导出尺度值)。order 0：待判记录在前。"""

        target, unit, when = self.p["target_name"], self.p["target_unit"], self.p["prediction_time"]
        w_u, t_u = unknown
        w_k, t_k, y_k = known
        y_known = float(self.d.target_raw(y_k))
        if self.forecast:
            j = self.d.target_feature
            cur_k = float(self.d.raw(np.asarray(w_k)[None])[0, -1, j])
            cur_u = float(self.d.raw(np.asarray(w_u)[None])[0, -1, j])
            change = y_known - cur_k
            known_title = (
                f"[已知记录] 当前{target}为 {cur_k:.4g} {unit}，{when}的实测值为 {y_known:.4g} {unit}，"
                f"即变化 {change:+.4g} {unit}。"
            )
            task = (
                f"说明两条记录之间的根源差异如何沿工艺机理影响{target}在{when}之前的变化，判断待判记录"
                f"（当前{target} {cur_u:.4g} {unit}）的变化比已知记录的变化 {change:+.4g} {unit} 大还是小；"
                f"变化更大回答 unknown_higher，更小回答 unknown_lower。"
            )
        else:
            known_title = f"[已知记录] {when}的{target}实测值为 {y_known:.4g} {unit}。"
            task = (
                f"说明两条记录之间的根源差异如何沿工艺机理影响{when}的{target}，判断待判记录的{target}"
                f"比已知记录的实测值 {y_known:.4g} {unit} 高还是低。"
            )
        titles = ("[待判记录] 目标未知。", known_title)
        bodies = (self.d.record(w_u, t_u), self.d.record(w_k, t_k))
        first, second = (0, 1) if order == 0 else (1, 0)
        return CONTRAST.format(
            process=self.p["process_name"],
            process_text=self.d.process_text,
            table=self.d.variable_table(t_u),
            roots="、".join(att.roots) or "无",
            driven="、".join(att.driven) or "无",
            unexplained="、".join(att.unexplained) or "无",
            first_title=titles[first],
            first=bodies[first],
            second_title=titles[second],
            second=bodies[second],
            task=task,
        )


class LLMOracle:
    """大模型归因与对照判定。``record(i)`` 给出待判记录的 (窗口, 时间位置)；
    ``anchor(r)`` 给出锚的 (窗口, 时间位置, 实测目标的导出尺度值)。"""

    def __init__(
        self,
        builder: PromptBuilder,
        config: LLMConfig,
        feature_names: tuple[str, ...],
        record: Callable[[int], tuple[np.ndarray, float]],
        anchor: Callable[[int], tuple[np.ndarray, float, float]],
    ) -> None:
        self.b, self.config, self.names = builder, config, tuple(feature_names)
        self.record, self.anchor = record, anchor
        self.log: list[dict] = []

    def attribute(self, index: int) -> Attribution:
        rec = _cached_call(self.b.attribute(*self.record(index)), self.config)
        p = rec.get("parsed") or {}

        def clean(key):
            return variable_names(p.get(key), self.names)

        att = Attribution(clean("roots"), clean("driven"), clean("unexplained"), str(p.get("reason", "")))
        self.log.append(
            {
                "kind": "attribute",
                "index": index,
                "error": rec.get("error"),
                "roots": list(att.roots),
                "driven": list(att.driven),
                "unexplained": list(att.unexplained),
                "reason": att.reason,
                **_cost_fields(rec),
            }
        )
        return att

    def _verdict(self, prompt: str) -> tuple[str, dict]:
        rec = _cached_call(prompt, self.config)
        p = rec.get("parsed") or {}
        verdict = str(p.get("verdict", "")).strip()
        v = {"unknown_higher": "higher", "unknown_lower": "lower", "undecided": "undecided"}.get(verdict, "failed")
        audit = {"decisive": p.get("decisive"), "mechanism": p.get("mechanism"), "error": rec.get("error")}
        return v, {**audit, **_cost_fields(rec)}

    def judge(self, h: int, r: int, y_r: float, att: Attribution) -> int | None:
        unknown, known = self.record(h), self.anchor(r)
        prompts = [self.b.contrast(unknown, known, att, order) for order in (0, 1)]
        with ThreadPoolExecutor(2) as pool:
            (v0, c0), (v1, c1) = pool.map(self._verdict, prompts)
        a = combine(v0, v1)
        self.log.append({"kind": "contrast", "h": h, "r": r, "y_r": y_r, "v0": v0, "v1": v1, "a": a, "calls": [c0, c1]})
        return a
