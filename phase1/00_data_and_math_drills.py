"""Step 3 配套动手练习：1:1 对应 `00_data_and_math_demo.py` 的 4 个小节（学 1 节 → 练 1 节）。

为什么看完 `00_data_and_math_demo.py` 不能直接跳过？
演示脚本只是让你“亲眼看到”，不亲手写一遍 `axis=0/1`、JSONL 去重、链式法则梯度与温度系数，
过两天就会忘！每跑完演示的 1 个 `--section`，立刻回来完成对应 1 题并校验：

    uv run python phase1/00_data_and_math_drills.py --section 1   # NumPy 轴操作 + keepdims 广播
    uv run python phase1/00_data_and_math_drills.py --section 2   # JSONL 读取 + 清洗 + 去重
    uv run python phase1/00_data_and_math_drills.py --section 3   # 点积找最相近词 + 2 旋钮链式法则手算
    uv run python phase1/00_data_and_math_drills.py --section 4   # Softmax 温度系数 + KL 散度
    uv run python phase1/00_data_and_math_drills.py               # 一次性校验全部 4 节
"""

from __future__ import annotations

import argparse
import json
import math
import re
from typing import Any

import numpy as np
import torch


# ---------------------------------------------------------------------------
# Section 1 练习：NumPy 轴操作 (axis=0/1) + keepdims=True 广播求行占比
# ---------------------------------------------------------------------------
def drill_1_axis_and_row_ratio(scores: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """给定 2D 成绩矩阵 scores，形状为 (num_students, num_subjects)（例如 2 个学生 × 3 门课）：
    请返回三元组 `(subject_totals, student_totals, row_ratios)`：
      1. `subject_totals`：沿第 0 轴（学生）压扁求和，得到每门课总分，shape `(num_subjects,)`；
      2. `student_totals`：沿第 1 轴（科目）压扁求和，得到每个学生总分，shape `(num_students,)`；
      3. `row_ratios`    ：每个学生各科占自己总分的比例，shape 与 `scores` 相同。
         - 必须使用 `keepdims=True` 得到 `(num_students, 1)` 后再通过广播相除；
         - 用 `np.maximum(row_sum, 1e-8)` 防止全 0 行除以 0 出现 NaN！

    提示（对照 00_data_and_math_demo.py --section 1）：
      - 压扁谁，谁消失：`axis=0` 消掉第 0 维，`axis=1` 消掉第 1 维。
    """
    raise NotImplementedError("请完成 Section 1 练习: drill_1_axis_and_row_ratio")


# ---------------------------------------------------------------------------
# Section 2 练习：JSONL 文本清洗、过滤与去重
# ---------------------------------------------------------------------------
def drill_2_clean_jsonl_lines(jsonl_lines: list[str], min_words: int = 3) -> list[dict[str, Any]]:
    """【痛点】直接把脏 JSONL 喂给模型，链接噪音和重复样本会导致过拟合、浪费算力。

    给定若干条 JSONL 字符串（每行包含 `{"text": "...", "label": 0 或 1}`）：
    请完成清洗流水线并返回清洗后的字典列表（每项为 `{"text": 清洗后文本, "label": int(label)}`）：
      1. 用 `json.loads(line)` 解析每行；
      2. 文本规范化：去掉 `http://` 或 `https://` 开头的链接（`re.sub(r"https?://\\S+", "", s)`），
         将连续空白折叠成单个空格（`re.sub(r"\\s+", " ", s).strip()`）；
      3. 过滤掉词数（`len(clean_text.split())`）严格小于 `min_words` 的样本；
      4. 按清洗后的 `text` 精确去重（保留第一次出现的记录，保持原始顺序）。
    """
    raise NotImplementedError("请完成 Section 2 练习: drill_2_clean_jsonl_lines")


# ---------------------------------------------------------------------------
# Section 3 练习：点积测最相近词 + 2 旋钮链式法则手算更新
# ---------------------------------------------------------------------------
def drill_3_most_similar_word(
    query_vec: torch.Tensor,
    candidates: dict[str, torch.Tensor],
) -> str:
    """【痛点】词变成多维小数向量后，肉眼看不出谁和谁最像，必须用点积量化相似度。

    给定查询向量 `query_vec`（1D Tensor）与候选词字典 `candidates`（词名 -> 同维度 1D Tensor），
    计算 `query_vec` 与每个候选向量的点积（`torch.dot(query_vec, vec).item()`），
    返回点积最大的那个词名。
    """
    raise NotImplementedError("请完成 Section 3a 练习: drill_3_most_similar_word")


def drill_3_manual_two_knob_step(
    x: float,
    w1: float,
    w2: float,
    target: float,
    lr: float = 0.01,
) -> tuple[float, float, float, float]:
    """【痛点】如果不亲手算一遍链式法则，总觉得 `loss.backward()` 是黑盒魔法。

    给定极简 2 旋钮模型：
        a = x * w1
        y = a * w2
        loss = 0.5 * (y - target) ** 2
    请**不调用 PyTorch 自动求导**，纯用小学算术 + 链式法则返回四元组
    `(grad_w1, grad_w2, new_w1, new_w2)`：
      1. `err = y - target`（算大了为正，算小了为负）
      2. `grad_w2 = err * a`（误差 × w2 的局部传动比）
      3. `grad_w1 = err * w2 * x`（误差 × 两级齿轮传动比相乘）
      4. `new_w1 = w1 - lr * grad_w1`，`new_w2 = w2 - lr * grad_w2`
    """
    raise NotImplementedError("请完成 Section 3b 练习: drill_3_manual_two_knob_step")


# ---------------------------------------------------------------------------
# Section 4 练习：Softmax 温度系数与 KL 散度跑偏报警
# ---------------------------------------------------------------------------
def drill_4_temperature_softmax(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """【痛点】同一套模型想在写代码时更保守、写故事时更有创意，需要通过温度系数 T 调节概率分布。

    要求：
      1. 若 `temperature <= 0`，抛出 `ValueError`；
      2. 返回 `torch.softmax(logits / temperature, dim=-1)`。
    """
    raise NotImplementedError("请完成 Section 4a 练习: drill_4_temperature_softmax")


def drill_4_kl_divergence(p: torch.Tensor, q: torch.Tensor) -> float:
    """【痛点】后续做模型对齐（DPO/GRPO）时，需要量化新分布 P 偏离参考分布 Q 有多远。

    给定两个 1D 合法概率分布张量 `p` 和 `q`（各元素 > 0，和为 1），
    按公式 `KL(P || Q) = sum(p * log(p / q))` 计算并返回纯 Python `float`（记得 `.item()`）。
    """
    raise NotImplementedError("请完成 Section 4b 练习: drill_4_kl_divergence")


# ---------------------------------------------------------------------------
# 自动判题区（无需修改）
# ---------------------------------------------------------------------------
def _check_sec1() -> None:
    scores = np.array([[80.0, 90.0, 100.0], [70.0, 80.0, 90.0], [0.0, 0.0, 0.0]], dtype=np.float32)
    subj, stud, ratio = drill_1_axis_and_row_ratio(scores)
    assert subj.shape == (3,) and np.allclose(subj, [150.0, 170.0, 190.0]), f"subject_totals 错误: {subj}"
    assert stud.shape == (3,) and np.allclose(stud, [270.0, 240.0, 0.0]), f"student_totals 错误: {stud}"
    assert ratio.shape == (3, 3), f"row_ratios 形状应为 (3, 3)，实际 {ratio.shape}"
    assert np.isfinite(ratio).all(), "全 0 行出现 NaN/Inf，请用 np.maximum(row_sum, 1e-8) 防除零！"
    assert np.allclose(ratio[0], [80 / 270, 90 / 270, 100 / 270], atol=1e-5), f"第 0 行占比错误: {ratio[0]}"
    assert np.allclose(ratio[2], [0.0, 0.0, 0.0], atol=1e-6), f"全 0 行占比应为全 0，实际 {ratio[2]}"


def _check_sec2() -> None:
    raw = [
        json.dumps({"text": "  Super   fast app!  ", "label": 1}),
        json.dumps({"text": "Super fast app!", "label": 1}),  # 重复
        json.dumps({"text": "Visit https://ads.example.com very laggy app", "label": 0}),
        json.dumps({"text": "ok", "label": 1}),  # 过短
        json.dumps({"text": "   ", "label": 0}),  # 空白
    ]
    cleaned = drill_2_clean_jsonl_lines(raw, min_words=3)
    expected = [
        {"text": "Super fast app!", "label": 1},
        {"text": "Visit very laggy app", "label": 0},
    ]
    assert cleaned == expected, f"期望 {expected}，实际得到 {cleaned}"


def _check_sec3a() -> None:
    q = torch.tensor([0.9, 0.8, 0.0])
    cands = {
        "香蕉": torch.tensor([0.1, 0.0, 0.95]),
        "丝滑": torch.tensor([0.85, 0.75, 0.0]),
        "卡顿": torch.tensor([-0.9, 0.8, 0.0]),
    }
    best = drill_3_most_similar_word(q, cands)
    assert best == "丝滑", f"期望返回点积最大的 '丝滑'，实际返回 {best!r}"


def _check_sec3b() -> None:
    # 场景 A：算大了 (y=12 > 10) -> 梯度全正、参数自动调小
    gw1, gw2, nw1, nw2 = drill_3_manual_two_knob_step(x=2.0, w1=3.0, w2=2.0, target=10.0, lr=0.01)
    assert math.isclose(gw1, 8.0, abs_tol=1e-6) and math.isclose(gw2, 12.0, abs_tol=1e-6), (
        f"算大了场景梯度错误：期望 (8.0, 12.0)，实际 ({gw1}, {gw2})"
    )
    assert math.isclose(nw1, 2.92, abs_tol=1e-6) and math.isclose(nw2, 1.88, abs_tol=1e-6)

    # 场景 B：算小了 (y=9 < 10) -> 梯度全负、参数负负得正自动调大（与 PyTorch Autograd 对照！）
    tw1 = torch.tensor(3.0, requires_grad=True)
    tw2 = torch.tensor(1.5, requires_grad=True)
    (0.5 * (2.0 * tw1 * tw2 - 10.0) ** 2).backward()
    gw1_b, gw2_b, nw1_b, nw2_b = drill_3_manual_two_knob_step(x=2.0, w1=3.0, w2=1.5, target=10.0, lr=0.01)
    assert math.isclose(gw1_b, tw1.grad.item(), abs_tol=1e-6) and math.isclose(gw2_b, tw2.grad.item(), abs_tol=1e-6)
    assert nw1_b > 3.0 and nw2_b > 1.5, "算小了时参数应自动变大！"


def _check_sec4a() -> None:
    logits = torch.tensor([3.0, 2.0, 0.5])
    p_cold = drill_4_temperature_softmax(logits, temperature=0.3)
    p_hot = drill_4_temperature_softmax(logits, temperature=2.5)
    assert torch.allclose(p_cold, torch.softmax(logits / 0.3, dim=-1), atol=1e-6)
    assert p_cold[0].item() > p_hot[0].item(), "低温应更保守（最高分概率更大）"
    try:
        drill_4_temperature_softmax(logits, temperature=0.0)
    except ValueError:
        return
    raise AssertionError("temperature <= 0 时应抛出 ValueError")


def _check_sec4b() -> None:
    q = torch.tensor([0.70, 0.25, 0.05])
    kl_same = drill_4_kl_divergence(q, q)
    kl_drift = drill_4_kl_divergence(torch.tensor([0.05, 0.15, 0.80]), q)
    assert isinstance(kl_same, float), "请返回纯 Python float（用 .item()）"
    assert abs(kl_same) < 1e-6, f"相同分布的 KL 散度应为 0，实际 {kl_same}"
    assert kl_drift > 1.0, f"严重跑偏时 KL 散度应显著大于 1，实际 {kl_drift}"


SECTION_CHECKS: dict[str, list[tuple[str, Any]]] = {
    "1": [("Section 1: drill_1_axis_and_row_ratio (NumPy 轴操作+广播)", _check_sec1)],
    "2": [("Section 2: drill_2_clean_jsonl_lines (JSONL 清洗+去重)", _check_sec2)],
    "3": [
        ("Section 3a: drill_3_most_similar_word (点积相似度)", _check_sec3a),
        ("Section 3b: drill_3_manual_two_knob_step (2 旋钮链式法则手算)", _check_sec3b),
    ],
    "4": [
        ("Section 4a: drill_4_temperature_softmax (温度缩放 Softmax)", _check_sec4a),
        ("Section 4b: drill_4_kl_divergence (KL 散度跑偏报警)", _check_sec4b),
    ],
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1 Step 3：数据与数学直觉逐节练习校验器")
    parser.add_argument(
        "--section",
        choices=["1", "2", "3", "4", "all"],
        default="all",
        help="只校验指定小节（1~4）或全部（all）",
    )
    args = parser.parse_args()

    keys = ("1", "2", "3", "4") if args.section == "all" else (args.section,)
    checks = [item for k in keys for item in SECTION_CHECKS[k]]

    print(f"Running Phase 1 Data & Math drills (--section {args.section})...\n")
    passed = 0
    for name, fn in checks:
        try:
            fn()
            print(f"[PASS] {name}")
            passed += 1
        except NotImplementedError as exc:
            print(f"[TODO] {name} -> {exc}")
        except Exception as exc:
            print(f"[FAIL] {name} -> {type(exc).__name__}: {exc}")

    print(f"\n进度：{passed}/{len(checks)} 已通过")
    if passed == len(checks) and args.section == "all":
        print("恭喜通关 Step 3 全部数据与数学练习！下一步请进入 Step 4：`phase1/00_pytorch_basics.md`。")


if __name__ == "__main__":
    main()
