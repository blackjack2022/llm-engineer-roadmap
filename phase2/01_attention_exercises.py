"""Phase 2 任务 1：现代 LLM 核心算子手写练习（4 道渐进题）。

前置建议：
    如果你对 Scaled Dot-Product Attention、Causal Mask、RMSNorm、RoPE 或 GQA + KV Cache
    的动机和张量 Shape 还不够熟悉，请先阅读 `phase2/00_mental_model.md`，并运行配套演示：
        uv run python phase2/00_components_demo.py --section all

直接运行本文件即可自动校验你的实现（目标：4/4 已通过）：
    uv run python phase2/01_attention_exercises.py
    uv run python phase2/01_attention_exercises.py --cpu
"""

from __future__ import annotations

import argparse
import math

import torch
import torch.nn.functional as F


# =============================================================================
# 练习 1：手写带因果掩码的 Scaled Dot-Product Attention
# =============================================================================


def scaled_dot_product_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    causal: bool = True,
) -> torch.Tensor:
    """练习 1：不使用 F.scaled_dot_product_attention / nn.MultiheadAttention，
    纯用矩阵乘法实现缩放点积注意力。

    输入 Shape：
        q: (B, H, T_q, D)  -- 查询张量
        k: (B, H, T_k, D)  -- 键张量
        v: (B, H, T_k, D)  -- 值张量
        causal: 是否启用因果掩码（True 时禁止位置 i 看到未来的位置）

    输出 Shape：
        out: (B, H, T_q, D)

    实现提示（先想清“为什么要这么写，不写会怎样”）：
        1. 计算缩放点积分数：scores = (q @ k.transpose(-2, -1)) / math.sqrt(D)
           - 为什么要 transpose(-2, -1)？q/k 最后两维都是 (T, D)，不把 k 转置成 (D, T) 就无法相乘得到 (T_q, T_k) 打分表。
           - 为什么要除以 math.sqrt(D)？维度 D 越大点积方差越大，不缩放会让 Softmax 坍缩成极端 0/1 尖峰导致梯度消失。
           此时 scores 的形状为 (B, H, T_q, T_k)。
        2. 当 causal=True 且 T_q > 1 时，构造布尔上三角掩码屏蔽未来位置：
           mask = torch.triu(
               torch.ones(T_q, T_k, dtype=torch.bool, device=q.device),
               diagonal=T_k - T_q + 1,
           )
           （小数字例：为什么用 diagonal=T_k - T_q + 1？
            假设已有 3 个历史 + 新来 2 个词（T_q=2, T_k=5），则 diagonal=4：第 0 行新词只屏蔽列 4，第 1 行新词可看全 0..4；
            当 T_q == T_k 时它自动退化为 diagonal=1；
            当 T_q == 1 处于 Decode 阶段时，唯一的新 token 位于末尾，可以看全部 T_k 个历史，无需掩码。）
           用 scores = scores.masked_fill(mask, float("-inf")) 填入负无穷。
           （为什么不能填 0？因为 e^0 = 1 仍会分走注意力权重；只有 e^(-inf) = 0 才能彻底屏蔽未来。）
        3. 沿最后一维做 Softmax：weights = F.softmax(scores, dim=-1)。
           （为什么是 dim=-1？因为最后一维是“当前词看向的所有历史键”，必须按行归一化让行和为 1；用错维度会破坏概率分布。）
        4. 返回 weights @ v。
    """
    # TODO: 删除下方 NotImplementedError 并完成你的实现
    raise NotImplementedError("请完成练习 1: scaled_dot_product_attention")


# =============================================================================
# 练习 2：手写 RMSNorm
# =============================================================================


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """练习 2：不调用 nn.RMSNorm / F.rms_norm，手写 RMSNorm。

    公式：
        RMS(x) = sqrt(mean(x^2, dim=-1, keepdim=True) + eps)
        RMSNorm(x) = (x / RMS(x)) * weight

    输入 Shape：
        x:      (..., D)  -- 任意前导维度的输入张量，例如 (B, T, D) 或 (B, D)
        weight: (D,)      -- 可学习的逐通道缩放参数 gamma
        eps:    防止除以 0 的极小常数

    输出 Shape：
        与 x 形状完全相同 (..., D)

    实现提示（先想清“为什么要这么写，不写会怎样”）：
        1. 计算均方值：mean_sq = x.pow(2).mean(dim=-1, keepdim=True)
           - 为什么 dim=-1？只在单个词自己的特征维 D 内求均方，避免跨 token 平均导致信息泄漏。
           - 为什么 keepdim=True？如果不保留长度为 1 的尾维，结果从 (..., D) 坍缩成 (...)，后续 x * inv_rms 会因形状对不上报错。
        2. 用 torch.rsqrt(mean_sq + eps) 一步求 1 / sqrt(...)，比 1 / torch.sqrt 更快更稳。
           - 为什么 eps 必须加在根号内？防止全零向量导致 1 / sqrt(0) = Inf / NaN。
        3. 返回 x * inv_rms * weight（利用广播机制自动对齐 weight；weight 允许网络把幅度拉回 1 后再按通道微调大小）。
    """
    # TODO: 删除下方 NotImplementedError 并完成你的实现
    raise NotImplementedError("请完成练习 2: rms_norm")


# =============================================================================
# 练习 3：手写 RoPE（旋转位置编码两两配对旋转）
# =============================================================================


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """练习 3：实现 RoPE（Rotary Position Embedding）相邻两两配对旋转。

    规则（相邻偶/奇维度配对，对应复数平面旋转）：
        对向量中每一对 (x_even, x_odd) = (x[..., 0::2], x[..., 1::2])：
            out_even = x_even * cos - x_odd * sin
            out_odd  = x_even * sin + x_odd * cos
        再把 (out_even, out_odd) 交错还原回原维度顺序。
        （为什么是 cos/sin？这是二维平面保持长度不变的旋转公式，旋转后 Q·K 内积只取决于相对位置差 m - n。）

    输入 Shape：
        x:   (B, H, T, D)   -- 注意力里的 Q 或 K 张量，保证 D 为偶数
        cos: (T, D // 2)    -- 对应这 T 个位置的余弦值
        sin: (T, D // 2)    -- 对应这 T 个位置的正弦值

    输出 Shape：
        与 x 形状完全相同 (B, H, T, D)

    实现提示（先想清“为什么要这么写，不写会怎样”）：
        1. 切片拆出偶数位和奇数位：x_even = x[..., 0::2]，x_odd = x[..., 1::2]，形状均为 (B, H, T, D // 2)。
           （为什么用步长 2 切片？把相邻两维配成二维坐标 (x, y) 才能做平面旋转。）
        2. 将 cos 和 sin 升维到 (1, 1, T, D // 2) 以广播到所有 batch 和 head：
           cos_b = cos.unsqueeze(0).unsqueeze(0)
           sin_b = sin.unsqueeze(0).unsqueeze(0)
           （如果不补这两个长度 1 的维度，PyTorch 广播只对齐最右边，虽然部分情况碰巧能算，显式对齐 B/H 更清晰防错。）
        3. 按上方公式计算 out_even 和 out_odd。
        4. 用 torch.stack([out_even, out_odd], dim=-1).flatten(-2) 交错拼回 (B, H, T, D)。
           （为什么不能用 torch.cat？cat 会把所有偶维放前半、奇维放后半，彻底打乱配对顺序！）
    """
    # TODO: 删除下方 NotImplementedError 并完成你的实现
    raise NotImplementedError("请完成练习 3: apply_rope")


# =============================================================================
# 练习 4：手写支持 KV Cache 的 GQA（分组查询注意力）
# =============================================================================


def gqa_attention_with_kv_cache(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    causal: bool = True,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """练习 4：实现支持 KV Cache 增量推理的 Grouped-Query Attention (GQA)。

    输入 Shape：
        q:       (B, H_q,  T_q, D) -- 查询张量（H_q 个查询头）
        k:       (B, H_kv, T_q, D) -- 当前步新算出的键张量（H_kv 个键值头，H_q 能被 H_kv 整除）
        v:       (B, H_kv, T_q, D) -- 当前步新算出的值张量
        past_kv: 可选元组 (past_k, past_v)，各自形状为 (B, H_kv, T_past, D)
        causal:  是否启用因果掩码

    输出：
        (out, present_kv)
        - out:        (B, H_q, T_q, D)
        - present_kv: (k_cache, v_cache)，形状必须为 (B, H_kv, T_past + T_q, D)
                      【关键要求】必须缓存扩展前的 H_kv 维，否则就浪费了 GQA 省下的显存！

    实现提示（先想清“为什么要这么写，不写会怎样”）：
        1. 如果 past_kv 不为 None，解包 past_k, past_v，沿时间维 dim=2 拼接：
           k = torch.cat([past_k, k], dim=2)
           v = torch.cat([past_v, v], dim=2)
           （为什么是 dim=2？形状是 (B, H_kv, T, D)，下标 2 才是时间/序列维 T；拼错维度会把 batch 或头数搅乱。）
        2. 立刻保存 present_kv = (k, v)（此时头数仍是 H_kv，如果等扩展后再存，显存开销会直接退回 MHA！）。
        3. 计算每组共享倍数 n_rep = H_q // H_kv；如果 n_rep > 1，用
           k_exp = k.repeat_interleave(n_rep, dim=1)
           v_exp = v.repeat_interleave(n_rep, dim=1)
           沿头维 dim=1 逐头复制对齐到 H_q（否则 Q 和 K/V 头数不相等，点积矩阵乘法会直接报错）。
        4. 直接复用你写好的 scaled_dot_product_attention(q, k_exp, v_exp, causal=causal) 得到 out。
        5. 返回 (out, present_kv)。
    """
    # TODO: 删除下方 NotImplementedError 并完成你的实现
    raise NotImplementedError("请完成练习 4: gqa_attention_with_kv_cache")


# =============================================================================
# 自动单元测试（请勿修改下方校验代码）
# =============================================================================


def _ref_sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool) -> torch.Tensor:
    t_q, t_k, d = q.shape[2], k.shape[2], q.shape[3]
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(d)
    if causal and t_q > 1:
        mask = torch.triu(torch.ones(t_q, t_k, dtype=torch.bool, device=q.device), diagonal=t_k - t_q + 1)
        scores = scores.masked_fill(mask, float("-inf"))
    return F.softmax(scores, dim=-1) @ v


def _ref_rope_cache(seq_len: int, head_dim: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    angles = torch.outer(pos, inv_freq)
    return torch.cos(angles), torch.sin(angles)


def _check_sdpa(device: torch.device) -> None:
    q = torch.randn(2, 4, 6, 16, device=device)
    k = torch.randn(2, 4, 6, 16, device=device)
    v = torch.randn(2, 4, 6, 16, device=device)

    # 1. Causal = True
    out_causal = scaled_dot_product_attention(q, k, v, causal=True)
    ref_causal = _ref_sdpa(q, k, v, causal=True)
    assert out_causal.shape == q.shape, f"期望 shape {tuple(q.shape)}，实际 {tuple(out_causal.shape)}"
    assert torch.allclose(out_causal, ref_causal, atol=1e-5), "causal=True 结果与参考实现不一致"

    # 2. 防止信息泄漏检查：篡改最后一个 token 的 k/v，第 0 个位置的输出必须纹丝不动
    k_mod = k.clone()
    v_mod = v.clone()
    k_mod[:, :, -1, :] += 100.0
    v_mod[:, :, -1, :] -= 100.0
    out_mod = scaled_dot_product_attention(q, k_mod, v_mod, causal=True)
    assert torch.allclose(out_causal[:, :, 0, :], out_mod[:, :, 0, :], atol=1e-5), (
        "检测到未来信息泄漏！修改末尾 token 影响了位置 0 的输出，请检查 Causal Mask"
    )

    # 3. Causal = False 且 T_q != T_k
    q2 = torch.randn(2, 4, 3, 16, device=device)
    out_bidir = scaled_dot_product_attention(q2, k, v, causal=False)
    ref_bidir = _ref_sdpa(q2, k, v, causal=False)
    assert torch.allclose(out_bidir, ref_bidir, atol=1e-5), "causal=False 结果与参考实现不一致"

    # 4. Decode 场景：T_q == 1, T_k == 6, causal=True
    q_dec = torch.randn(2, 4, 1, 16, device=device)
    out_dec = scaled_dot_product_attention(q_dec, k, v, causal=True)
    ref_dec = _ref_sdpa(q_dec, k, v, causal=True)
    assert torch.allclose(out_dec, ref_dec, atol=1e-5), "Decode (T_q=1, T_k=6) 场景结果不一致"


def _check_rms_norm(device: torch.device) -> None:
    x = torch.randn(2, 5, 16, device=device) + 3.0
    w = torch.randn(16, device=device)
    out = rms_norm(x, w, eps=1e-6)
    expected = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * w
    assert out.shape == x.shape, f"期望 shape {tuple(x.shape)}，实际 {tuple(out.shape)}"
    assert torch.allclose(out, expected, atol=1e-5), "RMSNorm 输出与参考实现不一致"

    # 全零输入数值稳定性检查（不应出现 NaN）
    zeros = torch.zeros(2, 16, device=device)
    out_zero = rms_norm(zeros, w, eps=1e-6)
    assert torch.isfinite(out_zero).all(), "全零输入产生了 NaN/Inf，请检查 eps 是否加在根号内"


def _check_apply_rope(device: torch.device) -> None:
    bsz, n_heads, seq_len, head_dim = 2, 4, 10, 16
    x = torch.randn(bsz, n_heads, seq_len, head_dim, device=device)
    cos, sin = _ref_rope_cache(seq_len, head_dim, device=device)

    out = apply_rope(x, cos, sin)
    assert out.shape == x.shape, f"期望 shape {tuple(x.shape)}，实际 {tuple(out.shape)}"

    # 1. 模长守恒检查
    assert torch.allclose(x.norm(dim=-1), out.norm(dim=-1), atol=1e-5), "RoPE 旋转应保持向量模长不变"

    # 2. 相对位置内积不变性检查
    cos_long, sin_long = _ref_rope_cache(24, head_dim, device=device)
    q_single = torch.randn(1, 1, 1, head_dim, device=device)
    k_single = torch.randn(1, 1, 1, head_dim, device=device)
    dot1 = (apply_rope(q_single, cos_long[3:4], sin_long[3:4]) * apply_rope(k_single, cos_long[7:8], sin_long[7:8])).sum()
    dot2 = (
        apply_rope(q_single, cos_long[12:13], sin_long[12:13]) * apply_rope(k_single, cos_long[16:17], sin_long[16:17])
    ).sum()
    assert torch.allclose(dot1, dot2, atol=1e-5), "RoPE 未满足相对位置内积不变性，请检查旋转符号 (-sin / +sin)"

    # 3. 数值精确对齐检查
    x_even, x_odd = x[..., 0::2], x[..., 1::2]
    c_b, s_b = cos[None, None, :, :], sin[None, None, :, :]
    expected = torch.stack([x_even * c_b - x_odd * s_b, x_even * s_b + x_odd * c_b], dim=-1).flatten(-2)
    assert torch.allclose(out, expected, atol=1e-5), "RoPE 数值与标准两两配对旋转不一致"


def _check_gqa_kv_cache(device: torch.device) -> None:
    bsz, h_q, h_kv, t_total, head_dim = 2, 8, 2, 9, 16
    q = torch.randn(bsz, h_q, t_total, head_dim, device=device)
    k = torch.randn(bsz, h_kv, t_total, head_dim, device=device)
    v = torch.randn(bsz, h_kv, t_total, head_dim, device=device)

    # 方式 A：一次性全量前向（无缓存）
    out_full, full_kv = gqa_attention_with_kv_cache(q, k, v, past_kv=None, causal=True)
    assert out_full.shape == (bsz, h_q, t_total, head_dim)
    assert full_kv[0].shape == (bsz, h_kv, t_total, head_dim), (
        f"KV Cache 必须保留压缩后的 H_kv={h_kv}，实际得到 {tuple(full_kv[0].shape)}"
    )

    # 方式 B：Prefill 前 5 个 token + 逐个 Decode 后 4 个 token
    prefill_len = 5
    out_pre, cache = gqa_attention_with_kv_cache(
        q[:, :, :prefill_len], k[:, :, :prefill_len], v[:, :, :prefill_len], past_kv=None, causal=True
    )
    inc_outputs = [out_pre]
    for step in range(prefill_len, t_total):
        out_step, cache = gqa_attention_with_kv_cache(
            q[:, :, step : step + 1],
            k[:, :, step : step + 1],
            v[:, :, step : step + 1],
            past_kv=cache,
            causal=True,
        )
        inc_outputs.append(out_step)

    out_incremental = torch.cat(inc_outputs, dim=2)
    assert cache[0].shape == (bsz, h_kv, t_total, head_dim), f"增量缓存形状错误: {tuple(cache[0].shape)}"
    assert torch.allclose(out_full, out_incremental, atol=1e-5), (
        f"KV Cache 增量推理输出与全量前向不一致！最大误差={(out_full - out_incremental).abs().max().item():.2e}"
    )


def run_checks(force_cpu: bool = False) -> None:
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() and not force_cpu else "cpu")
    print(f"Running Phase 2 attention & operator checks on {device}...\n")

    checks = [
        ("1. scaled_dot_product_attention", _check_sdpa),
        ("2. rms_norm", _check_rms_norm),
        ("3. apply_rope", _check_apply_rope),
        ("4. gqa_attention_with_kv_cache", _check_gqa_kv_cache),
    ]

    passed = 0
    for name, fn in checks:
        try:
            fn(device)
            print(f"[PASS] {name}")
            passed += 1
        except NotImplementedError as exc:
            print(f"[TODO] {name} -> {exc}")
        except Exception as exc:
            print(f"[FAIL] {name} -> {type(exc).__name__}: {exc}")

    print(f"\n进度：{passed}/{len(checks)} 已通过")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase 2 核心算子手写练习校验器")
    parser.add_argument("--cpu", action="store_true", help="强制在 CPU 上运行校验")
    args = parser.parse_args()
    run_checks(force_cpu=args.cpu)
