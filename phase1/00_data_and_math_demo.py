"""Step 2：第 1～2 周实操演示 —— NumPy 内存原理、Pandas/JSONL 数据清洗与核心数学直觉。

零外部下载，直接在 Codespaces (CPU) 或家里 WSL2 (GPU) 分段运行：
    uv run python phase1/00_data_and_math_demo.py --section 1   # NumPy shape/stride/广播 & 与 PyTorch 互转
    uv run python phase1/00_data_and_math_demo.py --section 2   # Pandas & JSONL 文本清洗与长度统计
    uv run python phase1/00_data_and_math_demo.py --section 3   # 点积相似度 & 链式法则手算 vs 自动求导
    uv run python phase1/00_data_and_math_demo.py --section 4   # Softmax 温度系数 & 交叉熵 / KL 散度
"""

from __future__ import annotations

import argparse
import json
import math
import re
from typing import Callable

import numpy as np
import pandas as pd
import torch


def print_banner(title: str) -> None:
    line = "=" * 72
    print(f"\n{line}\n{title}\n{line}")


# ---------------------------------------------------------------------------
# 模块 1：NumPy 核心（shape / dtype / stride 内存步长 / 广播 / 轴操作 & 与 PyTorch 互转）
# ---------------------------------------------------------------------------
def demo_section_1() -> None:
    print_banner("模块 1：NumPy 内存步长 (stride)、轴操作、广播与 PyTorch 零拷贝互转")

    # 1) 什么是 stride（内存步长）？为什么转置几乎零开销？
    arr = np.arange(6, dtype=np.float32).reshape(2, 3)
    # 内存中它其实是一维连续排列的 6 个 float32（每个占 4 字节）：[0, 1, 2, 3, 4, 5]
    # arr.strides = (12, 4)：向下挪 1 行跳过 3*4=12 字节，向右挪 1 列跳过 1*4=4 字节
    print("原始 2x3 数组:\n", arr)
    print(f"shape={arr.shape}, dtype={arr.dtype}, strides(字节)={arr.strides}")

    arr_t = arr.T  # 转置成 3x2：底层 6 个数字完全没搬家，只是把 strides 对调成 (4, 12)！
    print("\n转置 3x2 数组 (底层零拷贝，只改了读取步长):\n", arr_t)
    print(
        f"shape={arr_t.shape}, strides(字节)={arr_t.strides}, "
        f"是否内存连续(C_CONTIGUOUS)={arr_t.flags['C_CONTIGUOUS']}"
    )
    print("→ 这就是后面 PyTorch 里 transpose 后直接 .view() 会报错、要改用 .reshape() 的底层原因！\n")

    # 2) 轴操作（axis=0 沿行纵向压缩，axis=1 沿列横向压缩）
    print(f"沿 axis=0 求和（每列相加，消掉第 0 维）: {arr.sum(axis=0)}  shape={arr.sum(axis=0).shape}")
    print(f"沿 axis=1 求和（每行相加，消掉第 1 维）: {arr.sum(axis=1)}  shape={arr.sum(axis=1).shape}")
    row_sum_keep = arr.sum(axis=1, keepdims=True)
    print(f"沿 axis=1 求和且 keepdims=True        :\n{row_sum_keep}  shape={row_sum_keep.shape}")

    # 3) 广播机制：每行除以“本行之和”变成比例
    row_ratio = arr / np.maximum(row_sum_keep, 1e-8)
    print("\n利用广播 (2, 3) / (2, 1) 计算每行占比:\n", np.round(row_ratio, 3))

    # 4) NumPy 与 PyTorch Tensor 零拷贝互转（共享同一块 CPU 内存！）
    t = torch.from_numpy(arr)
    arr[0, 0] = 99.0
    print(f"\n修改 NumPy arr[0, 0] = 99 后，torch.from_numpy(arr)[0, 0] 自动变成: {t[0, 0].item()}")
    print("（说明：CPU 上两者共享同一块连续内存，学懂 NumPy 等于掌握了一半 PyTorch！）")


# ---------------------------------------------------------------------------
# 模块 2：Pandas & JSONL 数据工程（大模型真实数据清洗基本功）
# ---------------------------------------------------------------------------
def demo_section_2() -> None:
    print_banner("模块 2：JSONL 文本读取、去重、正则清洗与长度分布统计")

    # 模拟真实业务里常见的“脏 JSONL 数据”（每行是一个独立 JSON 对象）
    raw_jsonl_lines = [
        json.dumps({"id": 1, "text": "  This app is super   fast!!  ", "label": 1}),
        json.dumps({"id": 2, "text": "This app is super fast!!", "label": 1}),  # 清洗后与第 1 条重复
        json.dumps({"id": 3, "text": "   ", "label": 0}),  # 空白垃圾样本
        json.dumps({"id": 4, "text": "Check http://spam.example.com terrible laggy app", "label": 0}),
        json.dumps({"id": 5, "text": "ok", "label": 1}),  # 过短无信息样本
        json.dumps({"id": 6, "text": "Smooth UI and clean workflow on Android", "label": 1}),
        json.dumps({"id": 7, "text": "App crashes after update, very frustrating", "label": 0}),
    ]

    records = [json.loads(line) for line in raw_jsonl_lines]
    df = pd.DataFrame(records)
    print(f"原始读取条数: {len(df)}")
    print(df[["id", "text", "label"]], "\n")

    # 1) 文本规范化：去 URL、合并多余空格、去首尾空白
    def clean_text(s: str) -> str:
        s = re.sub(r"https?://\S+", "", s)
        s = re.sub(r"\s+", " ", s).strip()
        return s

    df["clean_text"] = df["text"].astype(str).map(clean_text)
    df["word_count"] = df["clean_text"].map(lambda s: len(s.split()) if s else 0)

    # 2) 过滤过短/空样本 + 按清洗后文本去重（防止重复样本让模型死记硬背）
    cleaned = (
        df[df["word_count"] >= 3]
        .drop_duplicates(subset=["clean_text"])
        .reset_index(drop=True)
    )

    print(f"清洗+过滤(<3词)+去重后剩余条数: {len(cleaned)}")
    print(cleaned[["id", "clean_text", "word_count", "label"]], "\n")

    # 3) 统计长度分布（真实微调大模型前，用来决定截断长度 max_seq_len 的核心依据）
    print("词数分布统计 (count / mean / min / 50% / max):")
    print(cleaned["word_count"].describe()[["count", "mean", "min", "50%", "max"]].to_string())
    print("\n标签类别分布（检查是否类别严重不平衡）:")
    print(cleaned["label"].value_counts().to_string())


# ---------------------------------------------------------------------------
# 模块 3：线性代数（点积相似度）与微积分（链式法则手算 vs 自动求导）
# ---------------------------------------------------------------------------
def demo_section_3() -> None:
    print_banner("模块 3：点积测词向量相似度 & 2 旋钮链式法则正负反馈实测")

    # 1) 点积（Dot Product）= 衡量两个向量有多相似
    # 假设 3 个维度分别近似代表：[褒义度, 性能相关度, 水果相关度]
    v_fast = torch.tensor([0.9, 0.8, 0.0])      # "流畅"
    v_smooth = torch.tensor([0.85, 0.75, 0.0])  # "丝滑"
    v_laggy = torch.tensor([-0.9, 0.8, 0.0])    # "卡顿"
    v_banana = torch.tensor([0.1, 0.0, 0.95])   # "香蕉"

    print("词向量点积（数值越大代表语义越接近）:")
    print(f"  流畅 · 丝滑 = {torch.dot(v_fast, v_smooth).item():+.3f}  (同向高正分)")
    print(f"  流畅 · 香蕉 = {torch.dot(v_fast, v_banana).item():+.3f}  (几乎无关，接近 0)")
    print(f"  流畅 · 卡顿 = {torch.dot(v_fast, v_laggy).item():+.3f}  (褒贬相反，分数显著降低)")

    # 2) 用小学算术例子实测链式法则（a = x * w1, y = a * w2, Loss = 0.5 * (y - target)^2）
    # 说明：乘以 0.5 只是为了让导数系数恰好为 1，直接等于 (y - target)，方便肉眼心算！
    print("\n--- 链式法则实测 A：算大了 (y=12 > 目标 10)，梯度为正，自动调小 ---")
    _run_two_knob_step(x_val=2.0, w1_val=3.0, w2_val=2.0, target=10.0, lr=0.01)

    print("\n--- 链式法则实测 B：算小了 (y=9 < 目标 10)，梯度为负，负负得正自动调大 ---")
    _run_two_knob_step(x_val=2.0, w1_val=3.0, w2_val=1.5, target=10.0, lr=0.01)


def _run_two_knob_step(x_val: float, w1_val: float, w2_val: float, target: float, lr: float) -> None:
    x = torch.tensor(x_val)
    w1 = torch.tensor(w1_val, requires_grad=True)
    w2 = torch.tensor(w2_val, requires_grad=True)

    a = x * w1
    y = a * w2
    loss = 0.5 * (y - target) ** 2
    loss.backward()

    err = y.item() - target
    manual_grad_w2 = err * a.item()
    manual_grad_w1 = err * w2.item() * x.item()
    print(f"前向输出 y={y.item():.2f}, 目标={target:.2f}, 误差(y-target)={err:+.2f}")
    print(f"手算梯度(链式法则): w1={manual_grad_w1:+.2f}, w2={manual_grad_w2:+.2f}")
    print(f"PyTorch 自动求导 : w1={w1.grad.item():+.2f}, w2={w2.grad.item():+.2f} (一丝不差!)")

    with torch.no_grad():
        w1 -= lr * w1.grad
        w2 -= lr * w2.grad
        new_y = (x * w1) * w2
    print(f"迈一小步(lr={lr})后: w1={w1.item():.3f}, w2={w2.item():.3f} -> 新输出 y={new_y.item():.3f}")


# ---------------------------------------------------------------------------
# 模块 4：概率与信息论（Softmax 温度系数、交叉熵惩罚、KL 散度防跑偏）
# ---------------------------------------------------------------------------
def demo_section_4() -> None:
    print_banner("模块 4：Softmax 温度系数 (Temperature)、交叉熵与 KL 散度")

    # 1) Softmax 温度系数 T：控制大模型输出的“保守 vs 创意”
    logits = torch.tensor([3.0, 2.0, 0.5])  # 假设对应 3 个候选词：["流畅", "稳定", "香蕉"]
    words = ["流畅", "稳定", "香蕉"]
    print(f"原始得分 Logits ({words}): {logits.tolist()}\n")
    for temp in (0.3, 1.0, 2.5):
        probs = torch.softmax(logits / temp, dim=-1)
        formatted = ", ".join(f"{w}:{p:.1%}" for w, p in zip(words, probs.tolist()))
        tag = "冷静保守(适合写代码)" if temp < 1 else ("标准分布" if temp == 1 else "发散创意(高风险)")
        print(f"  Temperature = {temp:<3} [{tag}] -> {formatted}")

    # 2) 交叉熵损失直觉：-ln(给正确答案分配的概率 p)
    print("\n交叉熵损失 = -ln(给正确答案的概率 p)：越自信猜错，扣分越狠！")
    for p in (0.99, 0.80, 0.50, 0.10, 0.01):
        print(f"  p = {p:<4.2f} -> Cross-Entropy Loss = {-math.log(p):.4f}")

    # 3) KL 散度：衡量新分布 P 偏离参考分布 Q 有多远（永远 >= 0，完全一致时为 0）
    q_ref = torch.tensor([0.70, 0.25, 0.05])       # 旧参考模型（Reference）的正常输出分布
    p_same = torch.tensor([0.70, 0.25, 0.05])      # 没变
    p_mild = torch.tensor([0.80, 0.17, 0.03])      # 温和微调
    p_drift = torch.tensor([0.05, 0.15, 0.80])     # 严重跑偏！

    def kl_divergence(p: torch.Tensor, q: torch.Tensor) -> float:
        # KL(P || Q) = sum( P * log(P / Q) )
        return float((p * torch.log(p / q)).sum().item())

    print(f"\nKL 散度测试（参考模型分布 Q = {q_ref.tolist()}）：")
    print(f"  完全一致 P={p_same.tolist()} -> KL = {kl_divergence(p_same, q_ref):.4f} (无偏离)")
    print(f"  温和微调 P={p_mild.tolist()} -> KL = {kl_divergence(p_mild, q_ref):.4f} (轻微惩罚)")
    print(f"  严重跑偏 P={p_drift.tolist()} -> KL = {kl_divergence(p_drift, q_ref):.4f} (重罚拉回！)")


SECTIONS: dict[str, Callable[[], None]] = {
    "1": demo_section_1,
    "2": demo_section_2,
    "3": demo_section_3,
    "4": demo_section_4,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1 第 1～2 周：NumPy / JSONL 清洗与核心数学直觉演示")
    parser.add_argument(
        "--section",
        choices=["1", "2", "3", "4", "all"],
        default="all",
        help="选择运行的模块编号（1~4）或 all",
    )
    args = parser.parse_args()
    if args.section == "all":
        for sec_id in ("1", "2", "3", "4"):
            SECTIONS[sec_id]()
    else:
        SECTIONS[args.section]()


if __name__ == "__main__":
    main()
