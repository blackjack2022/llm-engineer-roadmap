"""Phase 5 核心原理可运行演示：量化、离群值灾难、端侧资源估算与知识蒸馏。

特点：
    - 零外部大模型下载，仅依赖 PyTorch / NumPy / Python 标准库；
    - 在公司 Codespaces CPU 上几秒即可跑通全部 4 个模块；
    - 配合 `phase5/00_mental_model.md` 与 `phase5/01_quantization_exercises.py`，
      严格按“学完 1 小节 → 立刻练 1 小节（1:1 闭环）”推进。

用法示例（每跑完 1 节，立刻去写对应 --section 练习校验）：
    uv run python phase5/00_quantization_and_perf_demo.py --section 1 --cpu
    uv run python phase5/00_quantization_and_perf_demo.py --section 2 --cpu
    uv run python phase5/00_quantization_and_perf_demo.py --section 3 --cpu
    uv run python phase5/00_quantization_and_perf_demo.py --section 4 --cpu
    uv run python phase5/00_quantization_and_perf_demo.py --section all
"""

from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def get_device(force_cpu: bool = False) -> torch.device:
    if not force_cpu and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def symmetric_quantize_per_row(
    w: torch.Tensor, bits: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """按行对称量化到 [-(2^(bits-1)-1), 2^(bits-1)-1]。"""
    # 痛点：8-bit 补码范围是 [-128, 127]，直接用 -128 会导致正负不对称、0 点歪斜。
    # 本质：舍弃最左端 1 个负数格，取对称上限 qmax（INT8->127, INT4->7），让 0 精确对应 0.0。
    qmax = (1 << (bits - 1)) - 1
    # 痛点：整张矩阵共用一把尺子，大数值行会压扁小数值行；若丢掉维度则无法按行相除。
    # 本质：abs() 只看最大幅值，amax(dim=-1) 按每行各自量出尺子跨度，keepdim=True 保留 (rows, 1) 形状以便广播除法。
    max_abs = w.abs().amax(dim=-1, keepdim=True)
    # 痛点：若某一行全为 0，max_abs=0 会导致后续 w / scale 除零变 NaN 污染全网。
    # 本质：用 clamp(min=1e-8) 给尺子刻度托个极小正数底，宁可输出全 0 也绝不炸出 NaN。
    scale = torch.clamp(max_abs / qmax, min=1e-8)
    # 痛点：w/scale 是小数，整数格存不下；且浮点误差可能算出 127.00001 导致转 int8 溢出回绕。
    # 本质：round() 就近吸附到整数刻度（误差 ≤ 0.5*scale），再 clamp(-qmax, qmax) 死守不越界。
    q = torch.round(w / scale).clamp(-qmax, qmax).to(torch.int8)
    return q, scale


def symmetric_dequantize(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    # 痛点：q 是 int8 整数，不能直接参与浮点矩阵乘或精度对比。
    # 本质：先转回浮点再乘回“尺子刻度”scale，还原到近似原始权重区间。
    return q.to(scale.dtype) * scale


def groupwise_quantize_dequantize_int4(
    w: torch.Tensor, group_size: int = 32
) -> tuple[torch.Tensor, int]:
    """Group-wise 分组对称 INT4 模拟量化，返回 (反量化张量, 组数)。"""
    rows, cols = w.shape
    if cols % group_size != 0:
        raise ValueError(f"列数 {cols} 必须能被 group_size={group_size} 整除")
    # 痛点：整行共用 1 把尺子时，1 个离群值（如 50.0）会把整行几百个正常权重全碾成 0。
    # 本质：通过 view 把每行切成多个长度为 group_size 的小隔间，每个小组各自配一把独立 scale，把离群值关在笼子里。
    num_groups = cols // group_size
    w_grouped = w.view(rows, num_groups, group_size)
    qmax = 7  # 对称 INT4 范围 [-7, 7]
    scale = torch.clamp(w_grouped.abs().amax(dim=-1, keepdim=True) / qmax, min=1e-8)
    q = torch.round(w_grouped / scale).clamp(-qmax, qmax)
    w_hat = (q * scale).view(rows, cols)
    return w_hat, rows * num_groups


# ============================================================================
# Section 1: 对称 INT8 / INT4 量化手算演示 + 单离群值毁灭实验
# ============================================================================
def run_section_1(device: torch.device) -> None:
    print("=" * 78)
    print("Section 1：对称 INT8 / INT4 量化手算演示 & 单离群值（Outlier）灾难复现")
    print("=" * 78)

    normal_row = torch.tensor(
        [[-0.45, -0.32, -0.18, -0.09, 0.11, 0.24, 0.37, 0.48]],
        dtype=torch.float32,
        device=device,
    )

    print("\n[实验 1A] 正常权重行（数值都在 [-0.5, 0.5] 之间）：")
    print("原始 FP32 权重 :", np.round(normal_row[0].cpu().numpy(), 4).tolist())

    for bits in (8, 4):
        q, scale = symmetric_quantize_per_row(normal_row, bits=bits)
        w_hat = symmetric_dequantize(q, scale)
        err = (normal_row - w_hat).abs()
        print(f"\n  -> 对称 INT{bits} (scale={scale.item():.5f}):")
        print(f"     量化整数 q    : {q[0].cpu().tolist()}")
        print(f"     反量化 w_hat  : {np.round(w_hat[0].cpu().numpy(), 4).tolist()}")
        # 为什么用 MSE（均方误差）而不只看平均绝对误差？
        # 痛点：普通平均会把少量“离谱大错”稀释掉；本质：先平方再平均，专门放大重罚大偏差（0=无损）。
        print(
            f"     最大绝对误差  : {err.max().item():.5f} | 均方误差 MSE: {(err ** 2).mean().item():.6f}"
        )

    print("\n" + "-" * 78)
    print("[实验 1B] 破坏性实验：把最后一个权重从 0.48 改成离群值 50.0！")
    outlier_row = normal_row.clone()
    outlier_row[0, -1] = 50.0
    print("含离群值 FP32  :", np.round(outlier_row[0].cpu().numpy(), 4).tolist())

    for bits in (8, 4):
        q, scale = symmetric_quantize_per_row(outlier_row, bits=bits)
        w_hat = symmetric_dequantize(q, scale)
        normal_part_err = (outlier_row[0, :-1] - w_hat[0, :-1]).abs()
        print(f"\n  -> 整行对称 INT{bits} (scale 被强行拉大到 {scale.item():.5f}):")
        print(f"     量化整数 q    : {q[0].cpu().tolist()}")
        print(f"     反量化 w_hat  : {np.round(w_hat[0].cpu().numpy(), 4).tolist()}")
        print(
            f"     前 7 个正常权重最大误差: {normal_part_err.max().item():.5f} "
            f"| 变 0 的正常权重个数: {(q[0, :-1] == 0).sum().item()}/7"
        )

    print(
        "\n结论：在整行 INT4 下，仅仅 1 个 50.0 就把尺子拉大到 7.14，导致前面 7 个正常小权重"
        "全部被四舍五入碾成 0！"
    )
    print(
        "👉 [本节完！立刻动手校验] 完成 phase5/01_quantization_exercises.py 中的 Section 1 练习并运行："
        "uv run python phase5/01_quantization_exercises.py --section 1\n"
    )


# ============================================================================
# Section 2: Group-wise 分组 INT4 量化拯救离群值 + 真实压缩比核算
# ============================================================================
def run_section_2(device: torch.device) -> None:
    print("=" * 78)
    print("Section 2：Group-wise 分组 INT4（group_size=32）拯救离群值 & 真实字节压缩比")
    print("=" * 78)

    torch.manual_seed(42)
    rows, cols = 64, 256
    group_size = 32
    w = torch.randn(rows, cols, device=device) * 0.25

    # 每行随机注入 1 个离群值（幅度 35 ~ 55），模拟真实 Transformer 权重/激活的离群通道
    outlier_cols = torch.randint(0, cols, (rows,), device=device)
    outlier_vals = (torch.randint(0, 2, (rows,), device=device) * 2 - 1).float() * (
        35.0 + 20.0 * torch.rand(rows, device=device)
    )
    w[torch.arange(rows, device=device), outlier_cols] = outlier_vals

    num_params = rows * cols
    fp32_bytes = num_params * 4  # FP32 = 4 字节/参数

    # 为什么下面 3 种量化除了权重本身，还要额外算 "+ xxx * 2" 的 FP16 元数据开销？
    # 痛点：只存压缩后的整数，反量化时根本不知道“每格代表多少”；
    # 本质：每把尺子 scale 本身也必须用 FP16（2 字节）落盘保存，组切得越细，尺子占的“元数据税”越高。
    # 1. 整行 INT8：每参数 1 字节 + 每行 1 个 FP16 scale (2 字节)
    q8, s8 = symmetric_quantize_per_row(w, bits=8)
    w_int8 = symmetric_dequantize(q8, s8)
    int8_bytes = num_params * 1 + rows * 2

    # 2. 整行 INT4：每参数 0.5 字节 + 每行 1 个 FP16 scale (2 字节)
    q4, s4 = symmetric_quantize_per_row(w, bits=4)
    w_int4_row = symmetric_dequantize(q4, s4)
    int4_row_bytes = num_params // 2 + rows * 2

    # 3. 分组 INT4 (group_size=32)：每参数 0.5 字节 + 每组 1 个 FP16 scale (2 字节)
    w_int4_grp, total_groups = groupwise_quantize_dequantize_int4(
        w, group_size=group_size
    )
    int4_grp_bytes = num_params // 2 + total_groups * 2

    # 为什么要额外构造 normal_mask 单独算“正常区 MSE”？
    # 痛点：全局 MSE 会被那 1 个离群值自身的误差主导，掩盖“另外 255 个正常权重是不是已经全军覆没”；
    # 本质：挖掉离群值本身后再算误差，才能看清“城门失火有没有殃及池鱼”。
    normal_mask = torch.ones_like(w, dtype=torch.bool)
    normal_mask[torch.arange(rows, device=device), outlier_cols] = False

    results = [
        ("FP32 基准", w, fp32_bytes),
        ("整行 INT8 (Per-Row)", w_int8, int8_bytes),
        ("整行 INT4 (Per-Row)", w_int4_row, int4_row_bytes),
        (f"分组 INT4 (g={group_size})", w_int4_grp, int4_grp_bytes),
    ]

    header = (
        f"{'方案':<22} | {'全局 MSE':>10} | {'正常区 MSE':>10} | "
        f"{'最大误差':>8} | {'存储(KB)':>8} | {'有效bit/w':>9} | {'压缩比':>6}"
    )
    print(f"\n模拟权重矩阵 shape={tuple(w.shape)}（共 {num_params:,} 参数，每行含 1 个离群值）：\n")
    print(header)
    print("-" * len(header))

    for name, w_hat, n_bytes in results:
        diff = w - w_hat
        mse_all = (diff ** 2).mean().item()
        mse_norm = (diff[normal_mask] ** 2).mean().item()
        max_err = diff.abs().max().item()
        eff_bits = (n_bytes * 8.0) / num_params
        ratio = fp32_bytes / n_bytes
        print(
            f"{name:<22} | {mse_all:>10.6f} | {mse_norm:>10.6f} | "
            f"{max_err:>8.4f} | {n_bytes / 1024:>8.2f} | {eff_bits:>9.2f} | {ratio:>5.2f}x"
        )

    print(
        "\n结论：分组 INT4（group_size=32）仅增加了 0.5 bit/w 的 scale 开销（有效 4.50 bit/w，"
        "相对 FP32 压缩 7.11x），就把离群值隔离在单个小组内，正常区 MSE 暴降一个数量级以上！"
    )
    print(
        "👉 [本节完！立刻动手校验] 完成 phase5/01_quantization_exercises.py 中的 Section 2 练习并运行："
        "uv run python phase5/01_quantization_exercises.py --section 2\n"
    )


# ============================================================================
# Section 3: Android 手机端侧资源、KV Cache 与 Decode 速度估算器
# ============================================================================
@dataclass(frozen=True)
class ModelArchSpec:
    name: str
    params_b: float
    n_layers: int
    n_kv_heads: int
    head_dim: int


def estimate_kv_cache_gb(spec: ModelArchSpec, n_ctx: int, kv_bytes: int = 2) -> float:
    """估算 KV Cache 占用的内存（GB，按十进制 1e9 字节与带宽 GB/s 保持一致）。

    痛点：Decode 每生成 1 个新字，注意力都要回头看前面所有历史字；不缓存就得每步重算全句，越往后越慢。
    本质：把历史每个 Token 在每一层的 Key 和 Value 向量存下来，内存开销随上下文长度 n_ctx 严格线性暴涨。
    公式：2 (K 和 V 两份) * n_layers (层数) * n_kv_heads (共享的 KV 头数) * head_dim (单头维度) * n_ctx * kv_bytes (FP16=2字节)
    """
    total_bytes = 2 * spec.n_layers * spec.n_kv_heads * spec.head_dim * n_ctx * kv_bytes
    return total_bytes / 1e9


def fit_label(total_gb: float, limit_gb: float) -> str:
    if total_gb <= limit_gb * 0.85:
        return "安全"
    if total_gb <= limit_gb:
        return "吃紧"
    return "高危/LMK"


def run_section_3() -> None:
    print("=" * 78)
    print("Section 3：Android 手机端侧内存、KV Cache 与 Decode 理论速度估算器")
    print("=" * 78)

    mem_bw_gb_s = 50.0  # 典型旗舰手机 LPDDR5X 有效内存带宽（GB/s）
    runtime_overhead_gb = 0.35  # 推理引擎缓冲区、词表、图计算临时内存估算
    ram_8gb_budget = 3.5  # 8GB 手机留给单个前台 App 的安全物理内存上限
    ram_12gb_budget = 6.0  # 12GB 手机留给单个前台 App 的安全物理内存上限

    # 参考主流端侧 GQA 模型（如 Qwen2.5 / Llama-3 系列）的典型层数与 KV 头数
    models = [
        ModelArchSpec("0.5B", 0.5, n_layers=24, n_kv_heads=2, head_dim=64),
        ModelArchSpec("1.5B", 1.5, n_layers=28, n_kv_heads=2, head_dim=128),
        ModelArchSpec("3B", 3.0, n_layers=36, n_kv_heads=2, head_dim=128),
        ModelArchSpec("7B", 7.0, n_layers=28, n_kv_heads=4, head_dim=128),
    ]
    quants = [
        ("FP16", 16.0),
        ("Q8_0", 8.5),
        ("Q4_K_M", 4.8),
    ]
    contexts = [2048, 4096, 8192]

    print(
        f"\n假设条件：有效内存带宽 = {mem_bw_gb_s:.0f} GB/s | "
        f"运行时额外开销 ≈ {runtime_overhead_gb:.2f} GB | "
        f"8GB 手机安全预算 ≤ {ram_8gb_budget:.1f} GB | 12GB 手机 ≤ {ram_12gb_budget:.1f} GB"
    )
    print("核心公式：Decode 理论上限 (Tokens/s) ≈ 内存带宽 (GB/s) / 模型权重体积 (GB)\n")

    print("[表 3A] 固定上下文 n_ctx = 4096 时，不同参数量与量化位宽对比：")
    header_a = (
        f"{'模型':<5} | {'量化':<6} | {'权重(GB)':>8} | {'KV4K(GB)':>8} | "
        f"{'总占用(GB)':>10} | {'理论Tok/s':>9} | {'8GB机':<8} | {'12GB机':<8}"
    )
    print(header_a)
    print("-" * len(header_a))

    for spec in models:
        kv_4k = estimate_kv_cache_gb(spec, n_ctx=4096)
        for q_name, bpw in quants:
            weight_gb = spec.params_b * (bpw / 8.0)
            total_gb = weight_gb + kv_4k + runtime_overhead_gb
            max_tps = mem_bw_gb_s / weight_gb
            print(
                f"{spec.name:<5} | {q_name:<6} | {weight_gb:>8.2f} | {kv_4k:>8.3f} | "
                f"{total_gb:>10.2f} | {max_tps:>9.1f} | "
                f"{fit_label(total_gb, ram_8gb_budget):<8} | "
                f"{fit_label(total_gb, ram_12gb_budget):<8}"
            )

    print("\n[表 3B] 固定 Q4_K_M 量化时，不同上下文长度（2K / 4K / 8K）对 KV Cache 与内存的影响：")
    header_b = (
        f"{'模型':<5} | {'权重(GB)':>8} | {'KV@2K':>8} | {'KV@4K':>8} | "
        f"{'KV@8K':>8} | {'总内存@8K':>10} | {'8GB机@8K':<8}"
    )
    print(header_b)
    print("-" * len(header_b))
    for spec in models:
        weight_gb = spec.params_b * (4.8 / 8.0)
        kvs = [estimate_kv_cache_gb(spec, n_ctx=c) for c in contexts]
        total_8k = weight_gb + kvs[-1] + runtime_overhead_gb
        print(
            f"{spec.name:<5} | {weight_gb:>8.2f} | {kvs[0]:>7.3f}G | {kvs[1]:>7.3f}G | "
            f"{kvs[2]:>7.3f}G | {total_8k:>9.2f}G | {fit_label(total_8k, ram_8gb_budget):<8}"
        )

    print(
        "\n结论：对于主流 8GB～12GB Android 手机，1.5B～3B + Q4_K_M + n_ctx=2048~4096 "
        "是兼顾内存安全（防 LMK）与流畅解码（25～55 Tokens/s 理论上限）的黄金甜点区间。"
    )
    print(
        "👉 [本节完！立刻动手校验] 完成 phase5/01_quantization_exercises.py 中的 Section 3 练习并运行："
        "uv run python phase5/01_quantization_exercises.py --section 3\n"
    )


# ============================================================================
# Section 4: 知识蒸馏极简可运行演示（纯硬标签 vs 软标签 KL 蒸馏）
# ============================================================================
def make_structured_dataset(
    n_samples: int, seed: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """构造 4 分类结构化合成数据：
    - 类 0 与 类 1 特征分布较近（同属“大类 A”）
    - 类 2 与 类 3 特征分布较近（同属“大类 B”）
    因此 Teacher 的软标签里包含丰富的类间相似“暗知识”。
    """
    gen = torch.Generator().manual_seed(seed)
    in_dim = 16
    # 4 个类中心（类 0/1 共享前 8 维方向，类 2/3 共享前 8 维相反方向）
    base_a = torch.tensor([1.0, -0.8, 0.9, -0.7, 0.6, -0.5, 0.8, -0.9])
    sub_diff = torch.tensor([0.7, 0.6, -0.7, 0.5, -0.6, 0.7, -0.5, 0.6])
    centers = torch.stack(
        [
            torch.cat([base_a, sub_diff]),
            torch.cat([base_a, -sub_diff]),
            torch.cat([-base_a, sub_diff]),
            torch.cat([-base_a, -sub_diff]),
        ]
    )

    y = torch.randint(0, 4, (n_samples,), generator=gen)
    noise = torch.randn((n_samples, in_dim), generator=gen) * 1.45
    x = centers[y] + noise
    return x, y


class SimpleMLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, num_classes: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@torch.no_grad()
def evaluate_model(
    model: nn.Module, x: torch.Tensor, y: torch.Tensor
) -> tuple[float, float]:
    model.eval()
    logits = model(x)
    loss = F.cross_entropy(logits, y).item()
    acc = (logits.argmax(dim=-1) == y).float().mean().item()
    return loss, acc


def run_section_4(device: torch.device) -> None:
    print("=" * 78)
    print("Section 4：知识蒸馏极简演示（纯硬标签训练 vs 硬标签 + 教师软标签 KL 蒸馏）")
    print("=" * 78)

    torch.manual_seed(42)

    # Teacher 拥有较充足的训练数据；Student 只能在稀缺小数据集上学习
    x_teacher, y_teacher = make_structured_dataset(n_samples=1600, seed=100)
    x_student, y_student = make_structured_dataset(n_samples=120, seed=200)
    x_val, y_val = make_structured_dataset(n_samples=1000, seed=300)

    x_teacher, y_teacher = x_teacher.to(device), y_teacher.to(device)
    x_student, y_student = x_student.to(device), y_student.to(device)
    x_val, y_val = x_val.to(device), y_val.to(device)

    # 1. 训练较大的教师模型（hidden=128）
    teacher = SimpleMLP(in_dim=16, hidden_dim=128, num_classes=4).to(device)
    opt_t = torch.optim.Adam(teacher.parameters(), lr=5e-3, weight_decay=1e-4)
    for _ in range(120):
        teacher.train()
        opt_t.zero_grad()
        loss = F.cross_entropy(teacher(x_teacher), y_teacher)
        loss.backward()
        opt_t.step()
    teacher.eval()
    t_val_loss, t_val_acc = evaluate_model(teacher, x_val, y_val)

    # 2. 构造两个完全相同初始化的极小学生模型（hidden=12）
    # 为什么用 deepcopy 而不是再 new 一个？
    # 保证两个学生从一模一样的随机起跑线出发，控制变量，才能公平证明收益来自蒸馏而不是运气。
    student_hard = SimpleMLP(in_dim=16, hidden_dim=12, num_classes=4).to(device)
    student_kd = copy.deepcopy(student_hard)

    # 2A. 纯硬标签训练
    opt_hard = torch.optim.Adam(student_hard.parameters(), lr=8e-3)
    for _ in range(180):
        student_hard.train()
        opt_hard.zero_grad()
        loss = F.cross_entropy(student_hard(x_student), y_student)
        loss.backward()
        opt_hard.step()

    # 2B. 知识蒸馏训练：软标签 KL (带 T^2 缩放) + 硬标签 CE
    temperature = 3.0
    alpha = 0.7
    # 为什么包在 torch.no_grad() 里？Teacher 是已经考完试的“监考老师”，不需要也不应该建计算图或被更新。
    with torch.no_grad():
        teacher_logits_on_student = teacher(x_student)

    opt_kd = torch.optim.Adam(student_kd.parameters(), lr=8e-3)
    for _ in range(180):
        student_kd.train()
        opt_kd.zero_grad()
        s_logits = student_kd(x_student)
        # 痛点 1：直接 softmax 再取 log 极易因概率趋近 0 而下溢变 -inf / NaN；
        # 本质：F.kl_div(input, target) 约定第 1 参数（学生）传 log_softmax（数值更稳），第 2 参数（教师）传 softmax。
        log_p_s = F.log_softmax(s_logits / temperature, dim=-1)
        p_t = F.softmax(teacher_logits_on_student / temperature, dim=-1)
        # 痛点 2：KL 默认 reduction="mean" 会把类别数也平均掉导致梯度缩水；
        # 痛点 3：logits 除以 T 会让软标签分支梯度缩小为原来的 1/T^2，压过不了硬标签；
        # 本质：用 reduction="batchmean" 只按 batch 平均，再乘回 (T ** 2) 还原梯度量级。
        kd_loss = F.kl_div(log_p_s, p_t, reduction="batchmean") * (temperature ** 2)
        ce_loss = F.cross_entropy(s_logits, y_student)
        loss = alpha * kd_loss + (1.0 - alpha) * ce_loss
        loss.backward()
        opt_kd.step()

    hard_loss, hard_acc = evaluate_model(student_hard, x_val, y_val)
    kd_loss_val, kd_acc = evaluate_model(student_kd, x_val, y_val)

    t_params = sum(p.numel() for p in teacher.parameters())
    s_params = sum(p.numel() for p in student_hard.parameters())

    print(f"\n模型参数量对比：Teacher = {t_params:,} | Student = {s_params:,}（压缩 {t_params / s_params:.1f}x）")
    print(f"蒸馏超参：Temperature T = {temperature} | alpha = {alpha} | Student 仅用 {len(x_student)} 条样本\n")
    print(f"{'模型':<32} | {'验证集 Loss':>11} | {'验证集 Acc':>10}")
    print("-" * 60)
    print(f"{'Teacher (大教师模型)':<32} | {t_val_loss:>11.4f} | {t_val_acc * 100:>9.2f}%")
    print(f"{'Student (纯硬标签训练)':<32} | {hard_loss:>11.4f} | {hard_acc * 100:>9.2f}%")
    print(f"{'Student (硬标签 + 软标签 KL 蒸馏)':<32} | {kd_loss_val:>11.4f} | {kd_acc * 100:>9.2f}%")

    print(
        "\n结论：在同样稀缺的 120 条样本和完全相同的极小网络容量下，借助 Teacher 软标签里的"
        "类间相似“暗知识”，蒸馏后的 Student 泛化更稳、验证集 Loss 更低且准确率更接近 Teacher！"
    )
    print(
        "👉 [本节完！立刻动手校验] 完成 phase5/01_quantization_exercises.py 中的 Section 4 练习并运行："
        "uv run python phase5/01_quantization_exercises.py --section 4\n"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 5 端侧大模型量化、资源估算与知识蒸馏演示"
    )
    parser.add_argument(
        "--section",
        type=str,
        default="all",
        choices=["1", "2", "3", "4", "all"],
        help="选择要运行的演示模块（1..4 或 all）",
    )
    parser.add_argument(
        "--cpu",
        action="store_true",
        help="强制使用 CPU 运行（方便在公司 Codespaces 或对比设备时使用）",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = get_device(force_cpu=args.cpu)
    print(f"Phase 5 Demo running on device={device} (section={args.section})\n")

    if args.section in ("1", "all"):
        run_section_1(device)
    if args.section in ("2", "all"):
        run_section_2(device)
    if args.section in ("3", "all"):
        run_section_3()
    if args.section in ("4", "all"):
        run_section_4(device)


if __name__ == "__main__":
    main()
