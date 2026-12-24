"""Phase 2 配套可运行演示：5 大核心组件第一性原理拆解。

无需任何外部网络下载（仅依赖 Python 标准库 + PyTorch + NumPy），自动适配 CPU 与 CUDA GPU。
建议先阅读 `phase2/00_mental_model.md`，再按模块分段运行本脚本观察真实数值与 Shape：

    uv run python phase2/00_components_demo.py --section 1   # 极简 BPE 分词器 + 中英文 Token 消耗对比
    uv run python phase2/00_components_demo.py --section 2   # Scaled Dot-Product Attention + 缩放方差 + Causal Mask
    uv run python phase2/00_components_demo.py --section 3   # RoPE 相对位置不变性 + RMSNorm + SwiGLU
    uv run python phase2/00_components_demo.py --section 4   # GQA vs MHA 显存对比 + KV Cache 增量推理一致性与耗时
    uv run python phase2/00_components_demo.py --section 5   # 1 层迷你 GPT 的 Next-Token Prediction 错位对齐与 Loss
    uv run python phase2/00_components_demo.py --section all # 一次性运行全部 5 个模块
"""

from __future__ import annotations

import argparse
import math
import time
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def get_device(force_cpu: bool = False) -> torch.device:
    if not force_cpu and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def print_header(title: str) -> None:
    print("\n" + "=" * 78)
    print(f"  {title}")
    print("=" * 78)


# =============================================================================
# Section 1: 手写极简字节级 BPE 分词器
# =============================================================================


class MiniByteBPE:
    """极简字节级 BPE（Byte-Pair Encoding）分词器（纯 Python 实现）。

    基础词表固定为 0..255（UTF-8 单字节，永远不会出现未知词 OOV），
    训练时不断统计相邻 token 对的出现频次，将最高频的一对合并为新 token ID（从 256 开始递增）。
    """

    def __init__(self) -> None:
        self.merges: dict[tuple[int, int], int] = {}
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}

    @staticmethod
    def _get_pair_stats(ids: list[int]) -> Counter[tuple[int, int]]:
        counts: Counter[tuple[int, int]] = Counter()
        for a, b in zip(ids, ids[1:]):
            counts[(a, b)] += 1
        return counts

    @staticmethod
    def _merge_pair(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
        merged: list[int] = []
        i = 0
        n = len(ids)
        while i < n:
            if i < n - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
                merged.append(new_id)
                i += 2
            else:
                merged.append(ids[i])
                i += 1
        return merged

    def train(self, text: str, num_merges: int = 35, log_top: int = 10) -> None:
        ids = list(text.encode("utf-8"))
        print(f"训练语料 UTF-8 原始字节长度: {len(ids)}")
        for step in range(num_merges):
            stats = self._get_pair_stats(ids)
            if not stats:
                break
            best_pair, freq = stats.most_common(1)[0]
            if freq < 2:
                break
            new_id = 256 + step
            ids = self._merge_pair(ids, best_pair, new_id)
            self.merges[best_pair] = new_id
            self.vocab[new_id] = self.vocab[best_pair[0]] + self.vocab[best_pair[1]]
            if step < log_top:
                piece = self.vocab[new_id].decode("utf-8", errors="replace")
                print(
                    f"  Merge #{step + 1:02d}: pair={best_pair} -> new_id={new_id} "
                    f"(freq={freq:2d}) | token={piece!r}"
                )
        print(f"合并完成！训练语料序列长度从 {len(text.encode('utf-8'))} 压缩到 {len(ids)} tokens。\n")

    def encode(self, text: str) -> list[int]:
        ids = list(text.encode("utf-8"))
        while len(ids) >= 2:
            stats = self._get_pair_stats(ids)
            # 按训练时的合并先后顺序（new_id 越小优先级越高）选择可合并的对
            pair = min(stats.keys(), key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            ids = self._merge_pair(ids, pair, self.merges[pair])
        return ids

    def decode(self, ids: list[int]) -> str:
        raw_bytes = b"".join(self.vocab[idx] for idx in ids)
        return raw_bytes.decode("utf-8", errors="replace")


def demo_section_1_bpe() -> None:
    print_header("Section 1: 极简 BPE 分词器 —— 合并过程、无损编解码与中英文 Token 消耗对比")

    # 故意构造一段以英文为主的训练语料（模拟早期英文主导的大模型词表）
    english_corpus = (
        "attention is all you need. transformer models use self attention and feed forward layers. "
        "transformer attention predicts the next token with causal mask and rotary embedding. "
        "modern language models use grouped query attention and kv cache for fast generation. "
        "android engineers learning transformer attention and language models step by step. "
    ) * 4

    bpe = MiniByteBPE()
    bpe.train(english_corpus, num_merges=40, log_top=10)

    # 1. 验证编解码往返无损
    sample_en = "transformer attention predicts the next token."
    encoded_en = bpe.encode(sample_en)
    decoded_en = bpe.decode(encoded_en)
    assert decoded_en == sample_en, "英文 BPE 编解码往返不一致！"

    sample_zh = "变换器注意力预测下一个词元。"
    encoded_zh = bpe.encode(sample_zh)
    decoded_zh = bpe.decode(encoded_zh)
    assert decoded_zh == sample_zh, "中文 BPE 编解码往返不一致！"

    print("【编解码往返验证】")
    print(f"  英文原文: {sample_en!r}")
    print(f"  Token IDs ({len(encoded_en)} 个): {encoded_en}")
    print(f"  解码还原: {decoded_en!r} (完全一致)\n")

    print("【同一含义：英文 vs 中文在英文主导词表下的 Token 消耗对比】")
    en_bytes = len(sample_en.encode("utf-8"))
    zh_bytes = len(sample_zh.encode("utf-8"))
    print(
        f"  英文: 字符数={len(sample_en):2d} | UTF-8字节数={en_bytes:2d} | "
        f"BPE Token数={len(encoded_en):2d} | 压缩率={en_bytes / len(encoded_en):.2f} bytes/token"
    )
    print(
        f"  中文: 字符数={len(sample_zh):2d} | UTF-8字节数={zh_bytes:2d} | "
        f"BPE Token数={len(encoded_zh):2d} | 压缩率={zh_bytes / len(encoded_zh):.2f} bytes/token"
    )
    print(
        "  -> 观察结论：中文单字占 3 个 UTF-8 字节，在缺少中文语料合并的词表中几乎退化为单字节，"
        "14 个汉字竟消耗了 42 个 token！"
    )


# =============================================================================
# Section 2: Scaled Dot-Product Attention + 缩放方差对比 + Causal Mask
# =============================================================================


def demo_section_2_attention(device: torch.device) -> None:
    print_header("Section 2: Scaled Dot-Product Attention + 缩放方差对比 + Causal Mask")
    torch.manual_seed(42)

    tokens = ["我", "爱", "写", "代码"]
    T, d_k = len(tokens), 4
    q = torch.randn(1, T, d_k, device=device)
    k = torch.randn(1, T, d_k, device=device)
    v = torch.randn(1, T, d_k, device=device)

    raw_scores = q @ k.transpose(-2, -1)  # (1, T, T)
    scaled_scores = raw_scores / math.sqrt(d_k)

    # 构造上三角因果掩码：j > i 为 True（未来位置）
    causal_mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=device), diagonal=1)
    masked_scores = scaled_scores.masked_fill(causal_mask, float("-inf"))
    attn_weights = F.softmax(masked_scores, dim=-1)
    out = attn_weights @ v

    np.set_printoptions(precision=3, suppress=True)
    print(f"设备: {device} | 序列: {tokens} | q/k/v shape = {tuple(q.shape)}\n")
    print("1) 原始点积分数 Q @ K^T:")
    print(raw_scores[0].cpu().numpy())
    print(f"\n2) 除以 sqrt(d_k={d_k}) = {math.sqrt(d_k):.1f} 后的缩放分数:")
    print(scaled_scores[0].cpu().numpy())
    print("\n3) 加上 Causal Mask（上三角 j > i 填 -inf，禁止偷看未来）:")
    print(masked_scores[0].cpu().numpy())
    print("\n4) Softmax 后的注意力权重（上三角严格为 0，每行之和为 1）:")
    print(attn_weights[0].cpu().numpy())
    print(f"   每行权重和: {attn_weights[0].sum(dim=-1).cpu().numpy()}")
    print(f"   最终输出 out.shape = {tuple(out.shape)}\n")

    # 缩放前后的方差与 Softmax 尖峰对比（大维度 d_k=512）
    print("【破坏性对比：当 d_k = 512 时，不除以 sqrt(d_k) 会发生什么？】")
    big_dk = 512
    q_big = torch.randn(1, 8, big_dk, device=device)
    k_big = torch.randn(1, 8, big_dk, device=device)
    scores_unscaled = q_big @ k_big.transpose(-2, -1)
    scores_scaled = scores_unscaled / math.sqrt(big_dk)

    p_unscaled = F.softmax(scores_unscaled[0, 0], dim=-1)
    p_scaled = F.softmax(scores_scaled[0, 0], dim=-1)

    print(
        f"  未缩放 scores 方差: {scores_unscaled.var().item():7.2f} (理论 ≈ {big_dk}) | "
        f"Softmax 分布: {p_unscaled.cpu().numpy()}"
    )
    print(
        f"  缩放后 scores 方差: {scores_scaled.var().item():7.2f} (理论 ≈ 1.0)  | "
        f"Softmax 分布: {p_scaled.cpu().numpy()}"
    )
    print("  -> 结论：不缩放时最大权重直接坍缩成 ~1.000（其余全 0），Softmax 饱和导致梯度消失！")


# =============================================================================
# Section 3: RoPE 旋转位置编码 + RMSNorm + SwiGLU
# =============================================================================


def precompute_rope_cache(
    seq_len: int, head_dim: int, base: float = 10000.0, device: torch.device | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """预计算 RoPE 的 cos / sin 查找表，输出形状均为 (seq_len, head_dim // 2)。"""
    assert head_dim % 2 == 0, "head_dim 必须为偶数才能两两配对旋转"
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    positions = torch.arange(seq_len, device=device, dtype=torch.float32)
    angles = torch.outer(positions, inv_freq)  # (seq_len, head_dim // 2)
    return torch.cos(angles), torch.sin(angles)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """对形状为 (B, H, T, D) 的 Q/K 张量按相邻两两配对做二维旋转。"""
    x_even = x[..., 0::2]  # (B, H, T, D/2)
    x_odd = x[..., 1::2]   # (B, H, T, D/2)
    cos_b = cos.unsqueeze(0).unsqueeze(0)  # (1, 1, T, D/2)
    sin_b = sin.unsqueeze(0).unsqueeze(0)  # (1, 1, T, D/2)
    out_even = x_even * cos_b - x_odd * sin_b
    out_odd = x_even * sin_b + x_odd * cos_b
    return torch.stack([out_even, out_odd], dim=-1).flatten(-2)


def manual_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """手写 RMSNorm：不减均值，直接除以均方根 RMS 再乘可学习缩放 weight。"""
    rms_inv = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    return x * rms_inv * weight


def demo_section_3_modern_blocks(device: torch.device) -> None:
    print_header("Section 3: RoPE 旋转位置编码 + RMSNorm + SwiGLU 门控演示")
    torch.manual_seed(42)

    # --- 1) RoPE 相对位置内积不变性验证 ---
    print("1) 【RoPE 相对位置内积不变性验证】")
    head_dim = 16
    cos, sin = precompute_rope_cache(seq_len=32, head_dim=head_dim, device=device)
    q_vec = torch.randn(1, 1, 1, head_dim, device=device)
    k_vec = torch.randn(1, 1, 1, head_dim, device=device)

    # 场景 A：q 在位置 2，k 在位置 5（相对距离 = -3）
    q_m2 = apply_rope(q_vec, cos[2:3], sin[2:3])
    k_n5 = apply_rope(k_vec, cos[5:6], sin[5:6])
    dot_a = (q_m2 * k_n5).sum().item()

    # 场景 B：q 在位置 17，k 在位置 20（相对距离同样 = -3）
    q_m17 = apply_rope(q_vec, cos[17:18], sin[17:18])
    k_n20 = apply_rope(k_vec, cos[20:21], sin[20:21])
    dot_b = (q_m17 * k_n20).sum().item()

    # 验证旋转不改变向量长度（模长守恒）
    norm_before = q_vec.norm().item()
    norm_after = q_m2.norm().item()
    assert abs(dot_a - dot_b) < 1e-5, "RoPE 相对位置内积不变性校验失败！"
    assert abs(norm_before - norm_after) < 1e-5, "RoPE 模长守恒校验失败！"

    print(f"  向量模长: 旋转前={norm_before:.5f}, 旋转后={norm_after:.5f} (严格守恒)")
    print(f"  <RoPE(q, pos=2),  RoPE(k, pos=5)>  = {dot_a:.6f}")
    print(f"  <RoPE(q, pos=17), RoPE(k, pos=20)> = {dot_b:.6f}")
    print(f"  绝对误差 = {abs(dot_a - dot_b):.2e} -> 只要相对距离 (m - n) 相同，内积完全一致！\n")

    # --- 2) RMSNorm vs LayerNorm ---
    print("2) 【RMSNorm vs LayerNorm 对比】")
    d_model = 8
    x = torch.randn(2, 3, d_model, device=device) + 5.0  # 故意加 5.0 偏移，让均值非零
    ln = nn.LayerNorm(d_model, device=device)
    rms_weight = torch.ones(d_model, device=device)

    y_ln = ln(x)
    y_rms = manual_rms_norm(x, rms_weight)
    print(f"  原始输入 x    -> mean={x.mean().item():.3f}, RMS={x.pow(2).mean(dim=-1).sqrt().mean().item():.3f}")
    print(f"  LayerNorm(x)  -> mean={y_ln.mean().item():.3f}, RMS={y_ln.pow(2).mean(dim=-1).sqrt().mean().item():.3f}")
    print(f"  RMSNorm(x)    -> mean={y_rms.mean().item():.3f}, RMS={y_rms.pow(2).mean(dim=-1).sqrt().mean().item():.3f}")
    print("  -> 结论：RMSNorm 省去了减均值步骤，直接把每个 token 向量的均方根拉回 1.0，算子更轻更快。\n")

    # --- 3) SwiGLU 门控演示 ---
    print("3) 【SwiGLU 门控前馈网络演示】")
    hidden_dim = 16
    w_gate = nn.Linear(d_model, hidden_dim, bias=False, device=device)
    w_up = nn.Linear(d_model, hidden_dim, bias=False, device=device)
    w_down = nn.Linear(hidden_dim, d_model, bias=False, device=device)

    gate_signal = F.silu(w_gate(x))  # 阀门支路：SiLU(W_gate @ x)
    up_signal = w_up(x)              # 特征支路：W_up @ x
    gated_hidden = gate_signal * up_signal
    y_swiglu = w_down(gated_hidden)

    print(f"  输入 shape: {tuple(x.shape)} -> 门控隐藏层 shape: {tuple(gated_hidden.shape)} -> 输出 shape: {tuple(y_swiglu.shape)}")
    print(
        f"  阀门 gate_signal 统计: min={gate_signal.min().item():.3f}, "
        f"max={gate_signal.max().item():.3f}, mean={gate_signal.mean().item():.3f}"
    )
    print("  -> 结论：阀门支路动态决定每个隐藏通道的开合程度，比普通单路 ReLU/GELU 更细腻。")


# =============================================================================
# Section 4: GQA vs MHA 显存对比 + KV Cache 增量推理一致性与耗时对比
# =============================================================================


class DemoGQAAttention(nn.Module):
    """支持 GQA + RoPE + KV Cache 的单层注意力模块（仅用纯张量运算）。"""

    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int, max_seq_len: int = 256) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        assert n_heads % n_kv_heads == 0
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.n_rep = n_heads // n_kv_heads
        self.head_dim = d_model // n_heads

        self.wq = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)

        cos, sin = precompute_rope_cache(max_seq_len, self.head_dim)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(
        self,
        x: torch.Tensor,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        start_pos: int = 0,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        bsz, t_q, _ = x.shape
        q = self.wq(x).view(bsz, t_q, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(bsz, t_q, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(bsz, t_q, self.n_kv_heads, self.head_dim).transpose(1, 2)

        # 按当前 token 的真实位置切片 RoPE 表并旋转 Q 和 K
        cos = self.rope_cos[start_pos : start_pos + t_q]
        sin = self.rope_sin[start_pos : start_pos + t_q]
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        # 追加到历史 KV Cache（注意：缓存的是压缩后的 n_kv_heads，不是扩展后的 n_heads）
        if past_kv is not None:
            past_k, past_v = past_kv
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)
        present_kv = (k, v)

        # GQA 扩展：把 n_kv_heads 复制对齐到 n_heads 参与点积
        k_exp = k.repeat_interleave(self.n_rep, dim=1)
        v_exp = v.repeat_interleave(self.n_rep, dim=1)

        t_k = k_exp.shape[2]
        scores = (q @ k_exp.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if t_q > 1:
            # diagonal = t_k - t_q + 1 同时兼容普通全量前向 (t_q==t_k) 和 chunked prefill
            mask = torch.triu(torch.ones(t_q, t_k, dtype=torch.bool, device=x.device), diagonal=t_k - t_q + 1)
            scores = scores.masked_fill(mask, float("-inf"))

        weights = F.softmax(scores, dim=-1)
        out = (weights @ v_exp).transpose(1, 2).contiguous().view(bsz, t_q, -1)
        return self.wo(out), present_kv


def demo_section_4_gqa_kv_cache(device: torch.device) -> None:
    print_header("Section 4: GQA vs MHA 显存对比 + 带/不带 KV Cache 自回归对比")
    torch.manual_seed(42)

    # --- 1) 8B 级别大模型 KV Cache 显存账本 ---
    n_layers, n_heads, head_dim, seq_len, bytes_fp16 = 32, 32, 128, 4096, 2
    print(f"1) 【KV Cache 显存估算】(配置: {n_layers}层, {n_heads} Q头, head_dim={head_dim}, seq_len={seq_len}, fp16)")
    for label, n_kv_heads in [("MHA (经典)", 32), ("GQA (Llama3/Qwen)", 8), ("MQA (极端共享)", 1)]:
        kv_bytes = 2 * n_layers * n_kv_heads * head_dim * seq_len * bytes_fp16
        kv_mb = kv_bytes / (1024**2)
        ratio = n_heads / n_kv_heads
        print(f"  {label:<18s} | n_kv_heads={n_kv_heads:2d} | 单条请求 KV Cache = {kv_mb:7.1f} MB (省 {ratio:4.1f}x 显存)")

    # --- 2) 带 vs 不带 KV Cache 逐 token 生成一致性与耗时对比 ---
    print("\n2) 【带/不带 KV Cache 自回归生成等价性 & 耗时对比】")
    d_model, h_q, h_kv = 128, 8, 2
    prompt_len, gen_steps = 16, 48
    total_len = prompt_len + gen_steps

    attn = DemoGQAAttention(d_model=d_model, n_heads=h_q, n_kv_heads=h_kv, max_seq_len=total_len).to(device)
    attn.eval()

    # 模拟整条序列的输入隐藏表示 (B=1, total_len, d_model)
    seq_x = torch.randn(1, total_len, d_model, device=device)

    with torch.no_grad():
        # 方式 A：无 KV Cache（每生成 1 步，把历史所有 token 重新算一遍）
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        outputs_no_cache = []
        for step in range(gen_steps):
            cur_len = prompt_len + step + 1
            out_full, _ = attn(seq_x[:, :cur_len], past_kv=None, start_pos=0)
            outputs_no_cache.append(out_full[:, -1:, :])
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed_no_cache_ms = (time.perf_counter() - t0) * 1000.0
        stacked_no_cache = torch.cat(outputs_no_cache, dim=1)  # (1, gen_steps, d_model)

        # 方式 B：有 KV Cache（先 Prefill 一次，之后每步只送 1 个新 token）
        if device.type == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        _, cache = attn(seq_x[:, :prompt_len], past_kv=None, start_pos=0)
        outputs_with_cache = []
        for step in range(gen_steps):
            pos = prompt_len + step
            out_step, cache = attn(seq_x[:, pos : pos + 1], past_kv=cache, start_pos=pos)
            outputs_with_cache.append(out_step)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed_with_cache_ms = (time.perf_counter() - t1) * 1000.0
        stacked_with_cache = torch.cat(outputs_with_cache, dim=1)

    max_diff = (stacked_no_cache - stacked_with_cache).abs().max().item()
    assert torch.allclose(stacked_no_cache, stacked_with_cache, atol=1e-5), f"KV Cache 结果不一致！max_diff={max_diff}"

    print(f"  Prompt长度={prompt_len}, 新生成步数={gen_steps}, 最终 Cache shape={tuple(cache[0].shape)} (保留 n_kv_heads={h_kv})")
    print(f"  无 KV Cache 耗时: {elapsed_no_cache_ms:7.2f} ms")
    print(f"  有 KV Cache 耗时: {elapsed_with_cache_ms:7.2f} ms (加速 {elapsed_no_cache_ms / max(elapsed_with_cache_ms, 1e-6):.2f}x)")
    print(f"  两者最大绝对误差: {max_diff:.2e} -> [断言通过] 数学输出 100% 一致！")


# =============================================================================
# Section 5: 1 层迷你 GPT 的 Next-Token Prediction 前向与交叉熵 Loss
# =============================================================================


class OneLayerMiniGPT(nn.Module):
    """极简 1 层 Modern GPT：Embedding -> RMSNorm + GQA + SwiGLU -> LM Head。"""

    def __init__(self, vocab_size: int, d_model: int = 32, n_heads: int = 4, n_kv_heads: int = 2) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.norm1_w = nn.Parameter(torch.ones(d_model))
        self.attn = DemoGQAAttention(d_model=d_model, n_heads=n_heads, n_kv_heads=n_kv_heads, max_seq_len=64)
        self.norm2_w = nn.Parameter(torch.ones(d_model))
        self.w_gate = nn.Linear(d_model, d_model * 2, bias=False)
        self.w_up = nn.Linear(d_model, d_model * 2, bias=False)
        self.w_down = nn.Linear(d_model * 2, d_model, bias=False)
        self.final_norm_w = nn.Parameter(torch.ones(d_model))
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.tok_emb(input_ids)
        attn_out, _ = self.attn(manual_rms_norm(x, self.norm1_w))
        x = x + attn_out
        h = manual_rms_norm(x, self.norm2_w)
        x = x + self.w_down(F.silu(self.w_gate(h)) * self.w_up(h))
        return self.lm_head(manual_rms_norm(x, self.final_norm_w))


def demo_section_5_next_token_loss(device: torch.device) -> None:
    print_header("Section 5: 1 层迷你 GPT —— Next-Token Prediction 错位对齐与交叉熵 Loss")
    torch.manual_seed(42)

    vocab = ["<bos>", "我", "爱", "写", "代码", "学", "大模型", "真", "有趣", "。"]
    stoi = {tok: idx for idx, tok in enumerate(vocab)}
    vocab_size = len(vocab)

    sentence = ["<bos>", "我", "爱", "写", "代码", "学", "大模型", "。"]
    seq = torch.tensor([[stoi[tok] for tok in sentence]], dtype=torch.long, device=device)  # (1, 8)

    # 核心错位切片：输入去掉最后一个 token，目标去掉第一个 token
    input_ids = seq[:, :-1]  # (1, 7)
    targets = seq[:, 1:]     # (1, 7)

    print("【输入与标签的 Shift-by-1 错位对齐关系】")
    print(f"  完整序列 seq (长度 {seq.shape[1]}): {sentence}")
    print(f"  input_ids = seq[:, :-1] -> shape={tuple(input_ids.shape)}")
    print(f"  targets   = seq[:, 1:]  -> shape={tuple(targets.shape)}\n")
    print("  位置 | 当前看到的上下文                         | 预测目标 target")
    print("  -----+------------------------------------------+----------------")
    for pos in range(input_ids.shape[1]):
        ctx = " ".join(vocab[i] for i in input_ids[0, : pos + 1].tolist())
        tgt = vocab[targets[0, pos].item()]
        print(f"   {pos:2d}  | {ctx:<40s} | -> {tgt} (id={targets[0, pos].item()})")

    model = OneLayerMiniGPT(vocab_size=vocab_size).to(device)
    logits = model(input_ids)  # (B=1, T=7, V=10)
    loss = F.cross_entropy(logits.reshape(-1, vocab_size), targets.reshape(-1))
    ppl = math.exp(loss.item())
    random_baseline_loss = math.log(vocab_size)

    print("\n【前向传播与随机初始化基线检验】")
    print(f"  logits.shape = {tuple(logits.shape)}  (B=1, T=7, V={vocab_size})")
    print(f"  实测初始 Cross-Entropy Loss = {loss.item():.4f} | 困惑度 Perplexity = {ppl:.2f}")
    print(
        f"  理论盲猜基线 ln(V={vocab_size})    = {random_baseline_loss:.4f} | 理论盲猜 Perplexity = {vocab_size:.2f}"
    )
    print("  -> 工程自检秘诀：新写好 GPT 后第一件事就是看第 0 步 Loss 是否接近 ln(vocab_size)！")


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2 核心组件分段演示脚本")
    parser.add_argument(
        "--section",
        choices=["1", "2", "3", "4", "5", "all"],
        default="all",
        help="选择运行的演示模块（1~5 或 all）",
    )
    parser.add_argument("--cpu", action="store_true", help="强制在 CPU 上运行")
    args = parser.parse_args()

    device = get_device(force_cpu=args.cpu)
    print(f"Phase 2 Components Demo | 运行设备: {device} | PyTorch {torch.__version__}")

    sections = ["1", "2", "3", "4", "5"] if args.section == "all" else [args.section]
    if "1" in sections:
        demo_section_1_bpe()
    if "2" in sections:
        demo_section_2_attention(device)
    if "3" in sections:
        demo_section_3_modern_blocks(device)
    if "4" in sections:
        demo_section_4_gqa_kv_cache(device)
    if "5" in sections:
        demo_section_5_next_token_loss(device)


if __name__ == "__main__":
    main()
