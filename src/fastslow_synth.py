"""
Bilingual (Chinese + English) controllable Fast/Slow reasoning text generator.

Design purpose:
- Fast examples (System 1 / atomic lookup): single-step arithmetic, direct key-value lookup,
  simple factual/copy templates. Require 0-1 step of FFN computation.
- Slow examples (System 2 / multi-step latent reasoning): 3-4 step variable state tracking,
  3-hop pointer/alias chasing, nested boolean logic, parenthesized multi-op arithmetic.
  No CoT scratchpad is written out, forcing multi-step implicit computation right before the answer token.

Each generated item can be rendered as natural text for pretraining mixtures OR exported
with (prompt, answer, category, difficulty) metadata for exact fast-vs-slow evaluation
and token-level depth heatmap inspection.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Iterator, List

ZH_VARS = ["甲", "乙", "丙", "丁", "戊", "己", "庚", "辛"]
EN_VARS = ["A", "B", "C", "D", "E", "F", "G", "H"]
ZH_WORDS = ["苹果", "山脉", "海洋", "星辰", "微风", "算法", "桥梁", "森林", "矩阵", "灯塔", "火箭", "书本"]
EN_WORDS = ["apple", "river", "cloud", "stone", "spark", "graph", "bridge", "forest", "matrix", "beacon", "rocket", "mirror"]


@dataclass
class FastSlowItem:
    prompt: str
    answer: str
    lang: str          # "zh" or "en"
    difficulty: str    # "fast" or "slow"
    task_type: str     # e.g. "arith_1", "lookup_1", "state_trace", "chain_3hop", "bool_nested", "arith_multi"

    @property
    def full_text(self) -> str:
        suffix = "。" if self.lang == "zh" else "."
        return f"{self.prompt}{self.answer}{suffix}"


def _gen_fast_arith(rng: random.Random, lang: str) -> FastSlowItem:
    a = rng.randint(0, 9)
    b = rng.randint(0, 9)
    if rng.random() < 0.6:
        ans = a + b
        op = "+"
    else:
        if a < b:
            a, b = b, a
        ans = a - b
        op = "-"
    if lang == "zh":
        prefix = rng.choice(["心算：", "简单计算：", "算术："])
        return FastSlowItem(f"{prefix}{a}{op}{b}=", str(ans), "zh", "fast", "arith_1")
    prefix = rng.choice(["Quick math: ", "Simple calc: ", "Math: "])
    return FastSlowItem(f"{prefix}{a}{op}{b}=", str(ans), "en", "fast", "arith_1")


def _gen_fast_lookup(rng: random.Random, lang: str) -> FastSlowItem:
    if lang == "zh":
        keys = rng.sample(ZH_VARS, 3)
        vals = [rng.randint(1, 20) for _ in range(3)]
        q_idx = rng.randrange(3)
        pairs = "，".join(f"{k}={v}" for k, v in zip(keys, vals))
        prompt = f"已知{pairs}。问{keys[q_idx]}是多少？答："
        return FastSlowItem(prompt, str(vals[q_idx]), "zh", "fast", "lookup_1")
    keys = rng.sample(EN_VARS, 3)
    vals = [rng.randint(1, 20) for _ in range(3)]
    q_idx = rng.randrange(3)
    pairs = ", ".join(f"{k}={v}" for k, v in zip(keys, vals))
    prompt = f"Given {pairs}. What is {keys[q_idx]}? Answer: "
    return FastSlowItem(prompt, str(vals[q_idx]), "en", "fast", "lookup_1")


def _gen_fast_copy(rng: random.Random, lang: str) -> FastSlowItem:
    if lang == "zh":
        w = rng.choice(ZH_WORDS)
        return FastSlowItem(f"原样复述：{w}。结果：", w, "zh", "fast", "copy_1")
    w = rng.choice(EN_WORDS)
    return FastSlowItem(f"Repeat word: {w}. Output: ", w, "en", "fast", "copy_1")


def _gen_slow_state_trace(rng: random.Random, lang: str, n_steps: int | None = None) -> FastSlowItem:
    """3-4 step sequential state updates on a single variable (kept in small integer range)."""
    steps = n_steps if n_steps is not None else rng.choice([3, 4])
    x = rng.randint(1, 8)
    ops_desc_zh = []
    ops_desc_en = []
    init_x = x
    for _ in range(steps):
        # Choose an operation keeping x bounded roughly in [0, 30]
        choices = ["add", "sub"]
        if 1 <= x <= 10:
            choices.append("mul2")
        op = rng.choice(choices)
        if op == "add":
            k = rng.randint(1, 6)
            x = x + k
            ops_desc_zh.append(f"x加{k}")
            ops_desc_en.append(f"x+{k}")
        elif op == "sub":
            k = rng.randint(1, min(6, max(1, x)))
            x = x - k
            ops_desc_zh.append(f"x减{k}")
            ops_desc_en.append(f"x-{k}")
        else:
            x = x * 2
            ops_desc_zh.append("x乘2")
            ops_desc_en.append("x*2")
    if lang == "zh":
        body = "；".join([f"x={init_x}"] + ops_desc_zh)
        return FastSlowItem(f"状态追踪：{body}。最终x=", str(x), "zh", "slow", "state_trace")
    body = "; ".join([f"x={init_x}"] + ops_desc_en)
    return FastSlowItem(f"State trace: {body}. Final x=", str(x), "en", "slow", "state_trace")


def _gen_slow_chain_hop(rng: random.Random, lang: str, hops: int | None = None) -> FastSlowItem:
    """3-hop or 4-hop alias/pointer chain with shuffled edge order to prevent trivial positional shortcut."""
    n_hops = hops if hops is not None else rng.choice([3, 4])
    pool = ZH_VARS if lang == "zh" else EN_VARS
    nodes = rng.sample(pool, n_hops + 1)
    # Add 1-2 distractor values/edges
    final_val = rng.randint(1, 25)
    edges = [(nodes[i], nodes[i + 1]) for i in range(n_hops)]
    # Shuffle edges so the model must actually resolve the chain across hops
    rng.shuffle(edges)
    if lang == "zh":
        edge_str = "，".join(f"{u}指向{v}" for u, v in edges)
        prompt = f"映射链：{edge_str}，{nodes[-1]}={final_val}。问{nodes[0]}最终等于？答："
        return FastSlowItem(prompt, str(final_val), "zh", "slow", "chain_hop")
    edge_str = ", ".join(f"{u}->{v}" for u, v in edges)
    prompt = f"Pointer chain: {edge_str}, {nodes[-1]}={final_val}. Final value of {nodes[0]} is "
    return FastSlowItem(prompt, str(final_val), "en", "slow", "chain_hop")


def _gen_slow_arith_multi(rng: random.Random, lang: str) -> FastSlowItem:
    """Parenthesized 3-op arithmetic requiring operator precedence + multi-step carry."""
    a = rng.randint(1, 9)
    b = rng.randint(1, 9)
    c = rng.randint(2, 4)
    d = rng.randint(1, 9)
    pattern = rng.randrange(3)
    if pattern == 0:
        # (a + b) * c - d
        ans = (a + b) * c - d
        expr_zh = f"({a}+{b})×{c}-{d}"
        expr_en = f"({a}+{b})*{c}-{d}"
    elif pattern == 1:
        # a * c + b * d_small
        ds = rng.randint(2, 4)
        ans = a * c + b * ds
        expr_zh = f"{a}×{c}+{b}×{ds}"
        expr_en = f"{a}*{c}+{b}*{ds}"
    else:
        # (a + b) * 2 + (c + d)
        ans = (a + b) * 2 + (c + d)
        expr_zh = f"({a}+{b})×2+({c}+{d})"
        expr_en = f"({a}+{b})*2+({c}+{d})"
    if lang == "zh":
        return FastSlowItem(f"复合计算：{expr_zh}=", str(ans), "zh", "slow", "arith_multi")
    return FastSlowItem(f"Multi-step calc: {expr_en}=", str(ans), "en", "slow", "arith_multi")


def _gen_slow_bool_logic(rng: random.Random, lang: str) -> FastSlowItem:
    """Nested 3-variable boolean evaluation."""
    a = rng.randint(0, 1)
    b = rng.randint(0, 1)
    c = rng.randint(0, 1)
    mode = rng.randrange(3)
    if mode == 0:
        res = int(((a and (not b)) or (b and c)) ^ c)
        expr_zh = "((甲且非乙)或(乙且丙))异或丙"
        expr_en = "((A AND NOT B) OR (B AND C)) XOR C"
    elif mode == 1:
        res = int(((a ^ b) and (not c)) or (a and c))
        expr_zh = "((甲异或乙)且非丙)或(甲且丙)"
        expr_en = "((A XOR B) AND NOT C) OR (A AND C)"
    else:
        res = int((not (a or b)) ^ (b ^ c))
        expr_zh = "(非(甲或乙))异或(乙异或丙)"
        expr_en = "(NOT (A OR B)) XOR (B XOR C)"
    if lang == "zh":
        t = lambda v: "真" if v else "假"
        prompt = f"逻辑推理：甲={t(a)}，乙={t(b)}，丙={t(c)}。求{expr_zh}？答："
        return FastSlowItem(prompt, t(res), "zh", "slow", "bool_logic")
    prompt = f"Logic eval: A={a}, B={b}, C={c}. Value of {expr_en} is "
    return FastSlowItem(prompt, str(res), "en", "slow", "bool_logic")


def sample_item(rng: random.Random, difficulty: str | None = None, lang: str | None = None) -> FastSlowItem:
    lang = lang or ("zh" if rng.random() < 0.6 else "en")
    difficulty = difficulty or ("fast" if rng.random() < 0.5 else "slow")
    if difficulty == "fast":
        fn = rng.choice([_gen_fast_arith, _gen_fast_lookup, _gen_fast_copy])
        return fn(rng, lang)
    fn = rng.choice([_gen_slow_state_trace, _gen_slow_chain_hop, _gen_slow_arith_multi, _gen_slow_bool_logic])
    return fn(rng, lang)


def generate_mixed_documents(
    n_docs: int,
    seed: int = 42,
    items_per_doc: int = 6,
    zh_ratio: float = 0.6,
    slow_ratio: float = 0.5,
) -> Iterator[str]:
    """Yield mixed-difficulty bilingual documents containing both fast and slow items in the same context."""
    rng = random.Random(seed)
    for _ in range(n_docs):
        parts: List[str] = []
        for _ in range(items_per_doc):
            lang = "zh" if rng.random() < zh_ratio else "en"
            diff = "slow" if rng.random() < slow_ratio else "fast"
            parts.append(sample_item(rng, difficulty=diff, lang=lang).full_text)
        yield "\n".join(parts)


def generate_eval_suite(n_fast: int = 400, n_slow: int = 400, seed: int = 20261201) -> List[FastSlowItem]:
    """Generate a deterministic balanced bilingual eval exam with separate fast & slow items."""
    rng = random.Random(seed)
    items: List[FastSlowItem] = []
    for i in range(n_fast):
        lang = "zh" if (i % 2 == 0) else "en"
        items.append(sample_item(rng, difficulty="fast", lang=lang))
    for i in range(n_slow):
        lang = "zh" if (i % 2 == 0) else "en"
        items.append(sample_item(rng, difficulty="slow", lang=lang))
    return items


if __name__ == "__main__":
    suite = generate_eval_suite(n_fast=4, n_slow=6, seed=7)
    for it in suite:
        print(f"[{it.lang}/{it.difficulty}/{it.task_type}] {it.full_text}")
