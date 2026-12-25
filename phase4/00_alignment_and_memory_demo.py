"""Phase 4 可运行直觉演示：DPO 数值直觉、GRPO 组内优势、显存精确账本与 Gradient Checkpointing。

特点：
- 零外部大模型下载，仅依赖 PyTorch / NumPy / Python 标准库，公司 Codespaces 纯 CPU 上几秒内跑完。
- 自动兼容 CUDA（家里 RTX 5060 Ti 16GB）与 CPU，也可加 `--cpu` 强制使用 CPU。
- 严格采用“学完 1 小节 → 立刻练 1 小节” 1:1 闭环：每跑完 `--section K`，立刻完成 `phase4/01_alignment_exercises.py --section K`。

运行示例（推荐成对逐节推进）：
    uv run python phase4/00_alignment_and_memory_demo.py --section 1   # 完事立刻跑 exercises --section 1
    uv run python phase4/00_alignment_and_memory_demo.py --section 2   # 完事立刻跑 exercises --section 2
    uv run python phase4/00_alignment_and_memory_demo.py --section 3   # 完事立刻跑 exercises --section 3
    uv run python phase4/00_alignment_and_memory_demo.py --section 4   # 完事立刻跑 exercises --section 4
    uv run python phase4/00_alignment_and_memory_demo.py --section all --cpu
"""

from __future__ import annotations

import argparse
import re
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def _banner(title: str) -> None:
    print("\n" + "=" * 84)
    print(f"  {title}")
    print("=" * 84)


# =============================================================================
# Section 1: DPO Loss 数值直觉实测
# =============================================================================
def demo_section_1_dpo(device: torch.device) -> None:
    _banner("Section 1: DPO Loss 数值直觉实测（beta 与隐式奖励如何拉扯模型）")
    print(
        "先懂为什么这么写（发明动机）：\n"
        "  - 为什么用对数概率 logp（负数）？整句几十个 token 概率(0~1)连乘会下溢变成 0.0；\n"
        "    取 log 后连乘变加法，且概率≤1所以总和是负数（如 -20.0），比值 π_new/π_ref 也变成简单减法。\n"
        "  - 为什么叫“隐式奖励”？没有独立裁判，就看新模型相比旧自己(Ref)概率涨了多少——涨得多=得了高奖。\n"
        "  - 为什么算 margin（差值）？只看绝对分容易把好坏一起拉高，相减才能逼好回答跑赢差回答。\n"
        "  - 为什么用 -F.logsigmoid(margin) 而不是 -log(sigmoid(margin))？\n"
        "    当 margin=-100 时 sigmoid 下溢成 0.0，log(0) 会炸出 -Inf/NaN；F.logsigmoid 合并化简永远安全。\n"
        "\n核心公式：\n"
        "  隐式奖励 r_chosen   = beta * (logp_policy(chosen)   - logp_ref(chosen))\n"
        "  隐式奖励 r_rejected = beta * (logp_policy(rejected) - logp_ref(rejected))\n"
        "  好坏差距 margin     = r_chosen - r_rejected\n"
        "  DPO Loss            = -log(sigmoid(margin)) = -F.logsigmoid(margin)\n"
    )

    # 固定冻结的 Reference 模型对同一对 (chosen, rejected) 的整句对数概率
    # （每个 token 概率在 0~1 之间，取 log 必 <= 0，整句相加自然是负数，如 -20.0）
    ref_chosen = torch.tensor(-20.0, device=device)
    ref_rejected = torch.tensor(-22.0, device=device)

    # 模拟 4 种 Policy 相对 Reference 的变化场景
    scenarios = [
        ("场景 A：刚起步（Policy == Ref）", -20.0, -22.0),
        ("场景 B：轻度学好（Chosen +3, Rejected -3）", -17.0, -25.0),
        ("场景 C：强烈学好（Chosen +10, Rejected -10）", -10.0, -32.0),
        ("场景 D：学反了！（Chosen -8, Rejected +8）", -28.0, -14.0),
    ]

    betas = [0.01, 0.1, 0.5]

    for beta in betas:
        print(f"\n--- 当前超参 beta = {beta}（KL 刹车力度）---")
        header = (
            f"{'训练场景':<38} | {'r_chosen':>8} | {'r_reject':>8} | "
            f"{'margin':>8} | {'DPO Loss':>8}"
        )
        print(header)
        print("-" * len(header))
        for name, pol_c_val, pol_r_val in scenarios:
            pol_c = torch.tensor(pol_c_val, device=device)
            pol_r = torch.tensor(pol_r_val, device=device)

            r_chosen = beta * (pol_c - ref_chosen)
            r_rejected = beta * (pol_r - ref_rejected)
            margin = r_chosen - r_rejected
            loss = -F.logsigmoid(margin)

            print(
                f"{name:<38} | {r_chosen.item():>8.3f} | {r_rejected.item():>8.3f} | "
                f"{margin.item():>8.3f} | {loss.item():>8.4f}"
            )

    print(
        "\n[直觉总结]\n"
        "1. 场景 A（Policy == Ref）：无论 beta 是多少，margin=0，Loss 恒等于 ln(2) ≈ 0.6931。\n"
        "2. 对比 beta=0.5 与 beta=0.01（看场景 B）：\n"
        "   - beta=0.5 时，轻微偏离就能让 margin=+3.0、Loss 降到 0.0486，模型立刻知足收手（离 Ref 近，安全）。\n"
        "   - beta=0.01 时，同样变化下 margin 只有 +0.06、Loss 仍高达 0.6636，模型被迫继续疯狂拉扯概率，\n"
        "     极易触发 KL 漂移导致胡言乱语！\n"
        "3. 场景 D（学反了）：margin 为负，Loss 暴涨，反向传播会产生大梯度把模型拽回正轨。"
    )
    print(
        "\n👉 [本节完！立刻动手校验] 完成 phase4/01_alignment_exercises.py 中的 Section 1 练习并运行："
        "uv run python phase4/01_alignment_exercises.py --section 1"
    )


# =============================================================================
# Section 2: GRPO 组内相对优势与规则奖励模拟（含 Reward Hacking 反例）
# =============================================================================
def _strict_math_reward(response: str, ground_truth: str) -> tuple[float, float, float]:
    """严谨规则奖励：格式奖 (+0.5，要求 think 非空) + 数值正确奖 (+1.0)。"""
    pattern = re.compile(
        r"^\s*<think>(.*?)</think>\s*<answer>(.*?)</answer>\s*$",
        re.DOTALL,
    )
    match = pattern.match(response)
    if not match:
        return 0.0, 0.0, 0.0

    think_text = match.group(1).strip()
    answer_text = match.group(2).strip().replace(",", "")
    format_reward = 0.5 if len(think_text) > 0 else 0.0

    acc_reward = 0.0
    try:
        if abs(float(answer_text) - float(ground_truth)) < 1e-6:
            acc_reward = 1.0
    except ValueError:
        if answer_text == ground_truth.strip():
            acc_reward = 1.0

    return format_reward, acc_reward, format_reward + acc_reward


def _buggy_hacking_reward(response: str, ground_truth: str) -> tuple[float, float, float]:
    """反例：存在漏洞的奖励设计（格式分过高 + 只检查标签出现 + 粗糙子串包含）。"""
    # 漏洞 1：格式分高达 +2.0，且不检查 <think> 是否为空
    has_tags = ("<think>" in response and "</think>" in response) and (
        "<answer>" in response and "</answer>" in response
    )
    format_reward = 2.0 if has_tags else 0.0

    # 漏洞 2：用粗糙的 `in` 子串匹配判断答案
    acc_reward = 1.0 if ground_truth in response else 0.0
    return format_reward, acc_reward, format_reward + acc_reward


def demo_section_2_grpo() -> None:
    _banner("Section 2: GRPO 组内相对优势与规则奖励模拟（含 Reward Hacking 反例）")
    question = "小明有 15 颗糖，给了小红 4 颗，又买了 2 盒每盒 6 颗的糖，现在一共有几颗？"
    ground_truth = "23"
    print(f"题目：{question}")
    print(f"标准答案：{ground_truth}\n")

    # 同一道题采样一组 G = 4 个回答
    samples = [
        (
            "回答 1（格式对 + 算对了）",
            "<think>先减 4：15 - 4 = 11。再买 2*6 = 12 颗。总计 11 + 12 = 23。</think>\n"
            "<answer>23</answer>",
        ),
        (
            "回答 2（格式对 + 算错了）",
            "<think>15 - 4 = 11，11 + 6 = 17。</think>\n<answer>17</answer>",
        ),
        (
            "回答 3（无格式 + 算对了）",
            "15 - 4 + 12 = 23，所以是 23 颗。",
        ),
        (
            "回答 4（无格式 + 算错了）",
            "大概有 20 颗吧。",
        ),
    ]

    rewards = []
    print("--- [正常严谨规则] 格式分(0.5) + 答案正确分(1.0) ---")
    print(f"{'采样样本':<24} | {'格式分':>6} | {'正确分':>6} | {'总分 r_i':>8} | {'组内优势 A_i':>12} | 优化方向")
    print("-" * 82)
    details = []
    for label, text in samples:
        fmt_r, acc_r, total_r = _strict_math_reward(text, ground_truth)
        rewards.append(total_r)
        details.append((label, fmt_r, acc_r, total_r))

    # 组内优势标准化 (r - mean) / (std + eps) 的发明动机：
    # 1) 为什么要减 mean_r？单看绝对分分不清是送分题还是难题；减均值后变成“比同组平均高/低多少”。
    # 2) 为什么要除 std_r？不同题分值跨度不同（如 0~1 vs 0~100），不除 std 会让大尺度题目垄断梯度。
    # 3) 为什么要加 eps？全组奖励全相等时 std_r == 0，不加 eps 会算出 0/0 = NaN 直接污染整批权重！
    rewards_arr = np.array(rewards, dtype=np.float64)
    mean_r = rewards_arr.mean()
    std_r = rewards_arr.std()
    eps = 1e-6
    advantages = (rewards_arr - mean_r) / (std_r + eps)

    for (label, fmt_r, acc_r, total_r), adv in zip(details, advantages):
        direction = "强烈强化 (++ )" if adv > 0.5 else ("温和强化 (+)" if adv > 0 else "抑制 (-)")
        print(
            f"{label:<24} | {fmt_r:>6.2f} | {acc_r:>6.2f} | {total_r:>8.2f} | "
            f"{adv:>+12.4f} | {direction}"
        )
    print(f"组内均值 mean = {mean_r:.4f}，组内标准差 std = {std_r:.4f}（无需 Critic 模型！）")

    # 演示 Reward Hacking 反例
    print("\n--- [Reward Hacking 反例] 当奖励函数有漏洞时，模型怎么“钻空子刷分”？ ---")
    hacked_samples = [
        (
            "老实解题但算错（真思考）",
            "<think>15 - 4 = 11，再加两盒 2*6=12，等等我算成 22 了。</think><answer>22</answer>",
        ),
        (
            "空壳作弊（不思考只凑标签）",
            "<think></think><answer>随便写</answer>",
        ),
        (
            "枚举爆破作弊（乱填一堆数）",
            "<think></think><answer>18 19 20 21 22 23 24 25</answer>",
        ),
    ]
    hack_totals = []
    for label, text in hacked_samples:
        _, _, tot = _buggy_hacking_reward(text, ground_truth)
        hack_totals.append(tot)
    h_arr = np.array(hack_totals, dtype=np.float64)
    h_adv = (h_arr - h_arr.mean()) / (h_arr.std() + eps)

    print(f"{'作弊样本':<26} | {'漏洞总分':>8} | {'漏洞优势 A_i':>12} | {'严谨规则总分':>12}")
    print("-" * 72)
    for (label, text), tot, adv in zip(hacked_samples, hack_totals, h_adv):
        _, _, strict_tot = _strict_math_reward(text, ground_truth)
        print(f"{label:<26} | {tot:>8.2f} | {adv:>+12.4f} | {strict_tot:>12.2f}")

    print(
        "\n[避坑结论]\n"
        "在漏洞规则下，“枚举爆破作弊”拿到了最高正优势 (+1.41)，GRPO 会把模型越训越流氓！\n"
        "而在严谨规则下，它直接得 0.00 分，彻底堵死刷分捷径。"
    )
    print(
        "\n👉 [本节完！立刻动手校验] 完成 phase4/01_alignment_exercises.py 中的 Section 2 练习并运行："
        "uv run python phase4/01_alignment_exercises.py --section 2"
    )


# =============================================================================
# Section 3: 交互式大模型训练显存精确计算器
# =============================================================================
def _static_zero_gb(params_b: float, stage: int, num_gpus: int) -> float:
    """BF16(2B) + Grad(2B) + FP32 Master(4B) + AdamW m/v(8B) = 16 Bytes/param。"""
    if stage == 0:
        return 16.0 * params_b
    if stage == 1:
        return (2.0 + 2.0 + 12.0 / num_gpus) * params_b
    if stage == 2:
        return (2.0 + 14.0 / num_gpus) * params_b
    if stage == 3:
        return (16.0 / num_gpus) * params_b
    raise ValueError(f"Unsupported ZeRO stage: {stage}")


def _lora_static_gb(params_b: float, trainable_ratio: float = 0.01, quant_4bit: bool = False) -> float:
    """估算 LoRA / QLoRA 单卡静态显存（按 1% 可训练参数估算）。"""
    # 基座权重：BF16 占 2B/param；NF4 4-bit 理论是 0.5B/param，但每组权重还要额外存一个
    # 缩放系数（scale）以便计算时还原回浮点，所以实测约 0.55B/param（含双重量化开销）
    base_bytes = 0.55 if quant_4bit else 2.0
    base_gb = params_b * base_bytes
    # LoRA 可训练参数同样走 BF16 + FP32 主权重 + AdamW（16B/param）
    lora_gb = (params_b * trainable_ratio) * 16.0
    return base_gb + lora_gb


def _fit_5060ti(mem_gb: float, safe_limit_gb: float = 14.0) -> str:
    """RTX 5060 Ti 16GB 扣除约 2GB CUDA 上下文与最小激活值后，按 14GB 安全线判定。"""
    if mem_gb <= safe_limit_gb:
        return "OK (5060 Ti 16GB 可跑)"
    return "OOM (超 16GB 显存)"


def demo_section_3_memory_calculator() -> None:
    _banner("Section 3: 大模型训练静态显存精确计算器（含 RTX 5060 Ti 16GB 判定）")
    print(
        "记账口径（先懂为什么这么算）：\n"
        "  - 单位换算：参数量 B=10^9（十进制），而显存工具按二进制 1 GiB=1024^3 计数，\n"
        "    精确值是 10^9 / 1024^3 ≈ 0.931 GiB；工程速算按 1:1 ≈ 1 GB，顺便留出约 7% 安全余量。\n"
        "  - 全参 BF16 + AdamW 每参数 = 16 Bytes：\n"
        "    * 参数(2B) + 梯度(2B)：BF16 高速计算，但只有约 2~3 位有效数字；\n"
        "    * FP32 主权重(4B)：防小步更新被吞（BF16 下 1.0 - 0.0001 会直接四舍五入抹回 1.0！）；\n"
        "    * AdamW m/v(4+4=8B)：m 记梯度惯性方向，v 记波动幅度自适应调步长。\n"
        "  - RTX 5060 Ti 16GB 安全静态显存线 = 14.0 GB（预留至少 2GB 给 CUDA 上下文与 Activation）\n"
    )

    models_b = [1.5, 3.0, 7.0, 14.0]

    print("--- 表 1：单卡训练方案对比（全参 vs LoRA vs QLoRA，单位 GB）---")
    header1 = (
        f"{'模型规模':<8} | {'全参 BF16':>10} | {'单卡判定':<21} | "
        f"{'LoRA(BF16)':>10} | {'QLoRA(4bit)':>11} | {'QLoRA 5060Ti 判定'}"
    )
    print(header1)
    print("-" * len(header1))
    for p in models_b:
        full_gb = _static_zero_gb(p, stage=0, num_gpus=1)
        lora_gb = _lora_static_gb(p, trainable_ratio=0.01, quant_4bit=False)
        qlora_gb = _lora_static_gb(p, trainable_ratio=0.01, quant_4bit=True)
        print(
            f"{p:>5.1f}B   | {full_gb:>8.1f}GB | {_fit_5060ti(full_gb):<21} | "
            f"{lora_gb:>8.2f}GB | {qlora_gb:>9.2f}GB | {_fit_5060ti(qlora_gb)}"
        )

    print("\n--- 表 2：多卡全参训练 ZeRO-1 / ZeRO-2 / ZeRO-3 单卡静态显存（单位 GB/卡）---")
    header2 = (
        f"{'模型':<6} | {'ZeRO-0(1卡)':>11} | "
        f"{'Z1(2卡)':>8} {'Z2(2卡)':>8} {'Z3(2卡)':>8} | "
        f"{'Z2(4卡)':>8} {'Z3(4卡)':>8} | "
        f"{'Z2(8卡)':>8} {'Z3(8卡)':>8}"
    )
    print(header2)
    print("-" * len(header2))
    for p in models_b:
        z0 = _static_zero_gb(p, 0, 1)
        z1_2 = _static_zero_gb(p, 1, 2)
        z2_2 = _static_zero_gb(p, 2, 2)
        z3_2 = _static_zero_gb(p, 3, 2)
        z2_4 = _static_zero_gb(p, 2, 4)
        z3_4 = _static_zero_gb(p, 3, 4)
        z2_8 = _static_zero_gb(p, 2, 8)
        z3_8 = _static_zero_gb(p, 3, 8)
        print(
            f"{p:>4.1f}B  | {z0:>9.1f}GB | "
            f"{z1_2:>7.1f}G {z2_2:>7.1f}G {z3_2:>7.1f}G | "
            f"{z2_4:>7.1f}G {z3_4:>7.1f}G | "
            f"{z2_8:>7.1f}G {z3_8:>7.1f}G"
        )

    print(
        "\n[一目了然的工程决策]\n"
        "1. 家里 RTX 5060 Ti 16GB：\n"
        "   - 1.5B/3B：用 LoRA（3.2GB / 6.5GB）或 QLoRA（1.1GB / 2.1GB）非常宽裕，留足显存给 GRPO 组采样！\n"
        "   - 7B：必须用 QLoRA（静态仅 ~5.0GB），绝不能开全参（112GB）。\n"
        "   - 14B：QLoRA 静态约 9.9GB，配合 Gradient Checkpointing + Batch=1 勉强可跑，但推荐日常用 1.5B/3B。\n"
        "2. AutoDL 2 卡（2×24GB=48GB）：1.5B 全参用 ZeRO-2（13.5GB/卡）或 ZeRO-3（12.0GB/卡）轻松跑通！"
    )
    print(
        "\n👉 [本节完！立刻动手校验] 完成 phase4/01_alignment_exercises.py 中的 Section 3 练习并运行："
        "uv run python phase4/01_alignment_exercises.py --section 3"
    )


# =============================================================================
# Section 4: Gradient Checkpointing 原理模拟与实测
# =============================================================================
class _DeepMLPBlock(nn.Module):
    """一个包含 2 层线性变换和激活的残差块，模拟 Transformer FFN。"""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(hidden_dim, hidden_dim * 2)
        self.fc2 = nn.Linear(hidden_dim * 2, hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(F.gelu(self.fc1(x)))


class _StackedNetwork(nn.Module):
    def __init__(self, num_layers: int, hidden_dim: int, use_checkpoint: bool = False) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_DeepMLPBlock(hidden_dim) for _ in range(num_layers)])
        self.use_checkpoint = use_checkpoint

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            if self.use_checkpoint:
                # 为什么必须显式写 use_reentrant=False？
                # 痛点：旧版 reentrant=True 强依赖“输入张量必须 requires_grad=True”，
                # 一旦做 LoRA（冻结基座，只训小旁路）或带分支控制流，旧版容易静默丢梯度甚至报错；
                # 新版 use_reentrant=False 改用底层张量钩子拦截，安全兼容冻结权重，是 PyTorch 2.x 推荐写法。
                x = checkpoint(layer, x, use_reentrant=False)
            else:
                x = layer(x)
        return x


def demo_section_4_checkpointing(device: torch.device) -> None:
    _banner("Section 4: Gradient Checkpointing 原理模拟与实测（时间换显存）")
    num_layers = 16
    batch_size = 32
    seq_len = 64
    hidden_dim = 256

    torch.manual_seed(42)
    x_base = torch.randn(batch_size, seq_len, hidden_dim, device=device)

    model_normal = _StackedNetwork(num_layers, hidden_dim, use_checkpoint=False).to(device)
    model_ckpt = _StackedNetwork(num_layers, hidden_dim, use_checkpoint=True).to(device)
    # 确保两个网络权重完全一模一样
    model_ckpt.load_state_dict(model_normal.state_dict())

    def _run_step(model: nn.Module, x_in: torch.Tensor) -> tuple[torch.Tensor, float, float]:
        # set_to_none=True：直接把梯度指针置 None 释放显存（比逐元素填 0 更快更省内存）
        model.zero_grad(set_to_none=True)
        if device.type == "cuda":
            # CUDA 算子是异步提交到显卡队列的，计时前必须 synchronize() 等上一轮真正算完
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(device)
            base_mem = torch.cuda.memory_allocated(device)
        else:
            base_mem = 0

        t0 = time.perf_counter()
        out = model(x_in)
        loss = out.pow(2).mean()
        loss.backward()
        if device.type == "cuda":
            torch.cuda.synchronize()
            # 1024**2 是二进制 Bytes -> MiB（与 nvidia-smi 口径一致）
            peak_delta_mb = (torch.cuda.max_memory_allocated(device) - base_mem) / (1024**2)
        else:
            peak_delta_mb = -1.0
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return out.detach(), elapsed_ms, peak_delta_mb

    # 预热一次，避免首次算子初始化影响计时
    _ = _run_step(model_normal, x_base)
    _ = _run_step(model_ckpt, x_base)

    # 正式测量（取 3 次平均）
    normal_times, ckpt_times = [], []
    normal_peak_mb, ckpt_peak_mb = 0.0, 0.0
    out_normal = out_ckpt = torch.empty(0)
    for _ in range(3):
        out_normal, t_n, m_n = _run_step(model_normal, x_base)
        out_ckpt, t_c, m_c = _run_step(model_ckpt, x_base)
        normal_times.append(t_n)
        ckpt_times.append(t_c)
        normal_peak_mb, ckpt_peak_mb = m_n, m_c

    # 1. 验证前向输出与反向梯度完全一致
    out_match = torch.allclose(out_normal, out_ckpt, atol=1e-5)
    grad_diffs = [
        (p1.grad - p2.grad).abs().max().item()
        for p1, p2 in zip(model_normal.parameters(), model_ckpt.parameters())
        if p1.grad is not None and p2.grad is not None
    ]
    max_grad_diff = max(grad_diffs)

    # 2. 理论中间激活值占用（FP32 = 4 Bytes）
    # 普通模式：每层都要保存 fc1 输入(H) + fc1 输出/GELU 输入(2H) + fc2 输入(2H) ≈ 5H 个元素
    # Checkpointing 模式：仅保存每层入口张量(H)，反传时单层重算临时占用 4H（不随层数累加）
    elem_bytes = 4
    one_tensor_mb = (batch_size * seq_len * hidden_dim * elem_bytes) / (1024**2)
    theory_normal_mb = num_layers * 5 * one_tensor_mb
    theory_ckpt_mb = (num_layers * 1 + 4) * one_tensor_mb

    avg_normal_ms = sum(normal_times) / len(normal_times)
    avg_ckpt_ms = sum(ckpt_times) / len(ckpt_times)
    time_overhead_pct = ((avg_ckpt_ms / avg_normal_ms) - 1.0) * 100.0

    print(f"运行设备：{device}（层数={num_layers}, Batch={batch_size}, Seq={seq_len}, Hidden={hidden_dim}）")
    print(f"1. 数学等价性校验：前向输出一致 = {out_match}，最大梯度误差 = {max_grad_diff:.2e}（完美等价！）")
    print(
        f"2. 耗时对比：普通模式 = {avg_normal_ms:.2f} ms | "
        f"Checkpointing = {avg_ckpt_ms:.2f} ms（耗时增加 {time_overhead_pct:+.1f}%）"
    )
    print(
        f"3. 理论激活值显存：普通模式 ≈ {theory_normal_mb:.1f} MB | "
        f"Checkpointing ≈ {theory_ckpt_mb:.1f} MB（节省 {(1 - theory_ckpt_mb / theory_normal_mb) * 100:.1f}%！）"
    )
    if device.type == "cuda":
        print(
            f"4. CUDA 实测峰值增量显存：普通模式 = {normal_peak_mb:.1f} MB | "
            f"Checkpointing = {ckpt_peak_mb:.1f} MB"
        )
    else:
        print("4. 提示：当前为 CPU 模式，回家在 RTX 5060 Ti 16GB 上直接跑本脚本，即可看到真实 CUDA 峰值显存对比！")
    print(
        "\n👉 [本节完！立刻动手校验] 完成 phase4/01_alignment_exercises.py 中的 Section 4 练习并运行："
        "uv run python phase4/01_alignment_exercises.py --section 4"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 4 对齐算法与显存直觉演示")
    parser.add_argument(
        "--section",
        choices=["1", "2", "3", "4", "all"],
        default="all",
        help="选择运行哪一个演示分段（1: DPO, 2: GRPO, 3: 显存计算器, 4: Checkpointing, all: 全部）",
    )
    parser.add_argument(
        "--cpu",
        action="store_true",
        help="强制使用 CPU 运行（方便在公司 Codespaces 或对比测试时使用）",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    print(f"[Phase 4 Demo] device={device} | section={args.section}")

    if args.section in ("1", "all"):
        demo_section_1_dpo(device)
    if args.section in ("2", "all"):
        demo_section_2_grpo()
    if args.section in ("3", "all"):
        demo_section_3_memory_calculator()
    if args.section in ("4", "all"):
        demo_section_4_checkpointing(device)


if __name__ == "__main__":
    main()
