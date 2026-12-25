"""Step 3：第 1～2 周实操演示 —— NumPy 内存原理、Pandas/JSONL 数据清洗与核心数学直觉。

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
    print_banner("模块 1：NumPy 内存步长 (stride)、轴操作 (axis)、广播与 PyTorch 零拷贝互转")

    # 1) 什么是 stride（内存步长）？
    # 【痛点】如果把一个大矩阵转置（行变列、列变行），难道要把几百 MB 数据在内存里重新搬家拷贝一遍？
    # 【解法】底层内存其实始终是一维连续排列的：[0, 1, 2, 3, 4, 5]（每个 float32 占 4 字节）。
    #         NumPy 只记录“每沿一维走 1 格要跳过几字节”（即 stride 步长），转置时只需对调步长，零拷贝！
    arr = np.arange(6, dtype=np.float32).reshape(2, 3)
    print("原始 2x3 数组:\n", arr)
    print(f"shape={arr.shape}, dtype={arr.dtype}, strides(字节)={arr.strides}  (换行跳3*4=12字节，换列跳4字节)")

    arr_t = arr.T
    print("\n转置 3x2 数组 (底层 6 个数字完全没搬家，只对调了读取步长):\n", arr_t)
    print(
        f"shape={arr_t.shape}, strides(字节)={arr_t.strides}, "
        f"是否按行紧密连续排列(C_CONTIGUOUS)={arr_t.flags['C_CONTIGUOUS']}"
    )
    print("→ 这就是后面 PyTorch 里 transpose 后直接 .view() 会报错、要改用 .reshape() 的底层原因！\n")

    # 2) 什么是轴操作（axis / dim）？
    # 【痛点】把 arr 想象成“2 个学生 × 3 门课”的成绩表。
    #         直接调用 arr.sum() 只会把全表加成一个没用的总数；如果写双层 for 循环逐行/逐列加，数据一大就卡死。
    # 【解法】axis（在 PyTorch 里叫 dim）就是给 shape 的每一维编的号：第 0 轴长度 2，第 1 轴长度 3。
    #         口诀：“指定哪一轴，就把哪一轴压扁合并掉！”
    print("把下面运算当成“2 个学生 × 3 门课”的表格汇总:")
    print(f"axis=0（把第 0 轴/学生压扁，得到每门课总分）: {arr.sum(axis=0)}  shape={arr.sum(axis=0).shape}")
    print(f"axis=1（把第 1 轴/科目压扁，得到每个学生总分）: {arr.sum(axis=1)}  shape={arr.sum(axis=1).shape}")

    # 【新痛点】如果接下来想用“原表格 ÷ 每行总分”算占比，(2, 3) / (2,) 会对不齐！
    # 【解法】加 keepdims=True（保留被压扁那一维为长度 1），变成 (2, 1)，正好配合下面的广播。
    row_sum_keep = arr.sum(axis=1, keepdims=True)
    print(f"axis=1 且 keepdims=True（保留长度 1 以便回算）:\n{row_sum_keep}  shape={row_sum_keep.shape}")

    # 3) 广播机制 + 防除零
    # 【痛点】直接除 row_sum_keep，如果某一行全是 0，除以 0 会炸出 NaN！
    # 【解法】np.maximum(..., 1e-8) 给分母托一个极小底线，绝不改变正常行的结果，同时彻底消灭除零崩溃。
    row_ratio = arr / np.maximum(row_sum_keep, 1e-8)
    print("\n利用广播 (2, 3) / (2, 1) 计算每行占比（不复制内存自动按行对齐）:\n", np.round(row_ratio, 3))

    # 4) 为什么 NumPy 和 PyTorch 要支持“零拷贝互转”？
    # 【痛点】工程里常用 NumPy/Pandas 做数据清洗，再交给 PyTorch 训练；如果每次都深拷贝一份几 GB 数据，内存直接翻倍。
    # 【解法】torch.from_numpy 在 CPU 上直接共享同一块底层内存，修改一边另一边立刻同步看到。
    t = torch.from_numpy(arr)
    arr[0, 0] = 99.0
    print(f"\n修改 NumPy arr[0, 0] = 99 后，torch.from_numpy(arr)[0, 0] 自动变成: {t[0, 0].item()}")
    print("（说明：CPU 上两者共享同一块连续内存，零拷贝衔接！）")


# ---------------------------------------------------------------------------
# 模块 2：Pandas & JSONL 数据工程（大模型真实数据清洗基本功）
# ---------------------------------------------------------------------------
def demo_section_2() -> None:
    print_banner("模块 2：JSONL 文本读取、去重、正则清洗与长度分布统计")

    # 【为什么大模型数据集几乎全用 .jsonl（JSON Lines），而不用一个大 .json 数组？】
    # 【痛点】一个普通大 .json 数组必须一次性把整份 100GB 文件读进内存解析，普通电脑直接 OOM 崩溃。
    # 【解法】.jsonl 规定“每一行就是一个独立的完整 JSON 对象”，可以一行一行流式读取、追加写入、随时断点续传。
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
    # DataFrame 就是“带列名的内存电子表格”（类似 SQL 表），方便整列批量清洗、过滤和统计。
    df = pd.DataFrame(records)
    print(f"原始读取条数: {len(df)}")
    print(df[["id", "text", "label"]], "\n")

    # 1) 文本规范化：去垃圾链接、合并多余空格、去首尾空白
    # 【痛点】同一句评价因为多了几个空格或广告链接，字符串不相等，既去不掉重，还会浪费词表和算力。
    def clean_text(s: str) -> str:
        s = re.sub(r"https?://\S+", "", s)
        s = re.sub(r"\s+", " ", s).strip()
        return s

    df["clean_text"] = df["text"].astype(str).map(clean_text)
    df["word_count"] = df["clean_text"].map(lambda s: len(s.split()) if s else 0)

    # 2) 过滤过短/空样本 + 去重
    # 【痛点】重复样本会让模型在训练时变相“多背好几遍”，更容易死记硬背（过拟合）；空/极短样本提供不了规律。
    # reset_index(drop=True) 则是把删除行后断开的行号（0, 3, 5...）重新排成连续的 0, 1, 2...，方便后续按索引取值。
    cleaned = (
        df[df["word_count"] >= 3]
        .drop_duplicates(subset=["clean_text"])
        .reset_index(drop=True)
    )

    print(f"清洗+过滤(<3词)+去重后剩余条数: {len(cleaned)}")
    print(cleaned[["id", "clean_text", "word_count", "label"]], "\n")

    # 3) 统计长度分布与类别分布
    # 【痛点】训练前不知道句子普遍多长，盲目设大 max_seq_len 会浪费显存、设小会腰斩句子；类别失衡会让模型无脑全猜占比多的那一类。
    print("词数分布统计 (count / mean / min / 50% / max):")
    print(cleaned["word_count"].describe()[["count", "mean", "min", "50%", "max"]].to_string())
    print("\n标签类别分布（检查是否某类样本严重偏少）:")
    print(cleaned["label"].value_counts().to_string())


# ---------------------------------------------------------------------------
# 模块 3：线性代数（点积相似度）与微积分（链式法则手算 vs 自动求导）
# ---------------------------------------------------------------------------
def demo_section_3() -> None:
    print_banner("模块 3：点积测词向量相似度 & 2 旋钮链式法则正负反馈实测")

    # 1) 点积（Dot Product）
    # 【痛点】词变成了 64 维或 4096 维小数向量后，肉眼根本看不出哪两个词意思相近，怎么用 1 个数字量化相似度？
    # 【解法】对应位置相乘再相加（torch.dot）：方向越一致得越大的正数，越无关越接近 0，方向相反得负数。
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
    # 【为什么要乘 0.5？】因为 (u^2) 求导会掉下来一个系数 2，提前乘 0.5 恰好把 2 约掉，让误差倍率直接等于 (y - target)，方便肉眼心算！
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

    # 1) Softmax 温度系数 T：
    # 【痛点】同样一个训练好的模型，写代码希望它死板准确、写故事希望它发散有创意，难道要训练两套模型？
    # 【解法】在 Softmax 前先把所有原始分数除以正数 T（温度）：
    #         T < 1 会把分数差距拉大（强者恒强、更保守）；T > 1 会把分数差距压平（弱者也有机会被抽中、更有创意）。
    logits = torch.tensor([3.0, 2.0, 0.5])  # 假设对应 3 个候选词：["流畅", "稳定", "香蕉"]
    words = ["流畅", "稳定", "香蕉"]
    print(f"原始得分 Logits ({words}): {logits.tolist()}\n")
    for temp in (0.3, 1.0, 2.5):
        probs = torch.softmax(logits / temp, dim=-1)
        formatted = ", ".join(f"{w}:{p:.1%}" for w, p in zip(words, probs.tolist()))
        tag = "冷静保守(适合写代码)" if temp < 1 else ("标准分布" if temp == 1 else "发散创意(高风险)")
        print(f"  Temperature = {temp:<3} [{tag}] -> {formatted}")

    # 2) 交叉熵损失直觉：-ln(给正确答案分配的概率 p)
    # 【痛点】只判“对/错”看不出旋钮有没有拧对方向；需要一把“越自信猜错、扣分越狠”的平滑尺子。
    print("\n交叉熵损失 = -ln(给正确答案的概率 p)：越自信猜错，扣分越狠！")
    for p in (0.99, 0.80, 0.50, 0.10, 0.01):
        print(f"  p = {p:<4.2f} -> Cross-Entropy Loss = {-math.log(p):.4f}")

    # 3) KL 散度：
    # 【痛点】后续做模型对齐（如 DPO/GRPO）时，既要让模型学新本领，又怕它为了刷分彻底忘掉正常说话能力（跑偏）。
    # 【解法】用 KL 散度衡量新分布 P 偏离参考分布 Q 有多远：
    #         log(P/Q) 在 P==Q 时等于 log(1)=0；当 P 跑去给 Q 原本不看好的词猛加概率时，会算出大正数发出报警！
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
    keys = ("1", "2", "3", "4") if args.section == "all" else (args.section,)
    for sec_id in keys:
        SECTIONS[sec_id]()
        print(
            f"\n👉 [模块 {sec_id} 看完啦！立刻动手校验] 完成 phase1/00_data_and_math_drills.py 的 Section {sec_id} 练习并运行：\n"
            f"   uv run python phase1/00_data_and_math_drills.py --section {sec_id}"
        )


if __name__ == "__main__":
    main()
