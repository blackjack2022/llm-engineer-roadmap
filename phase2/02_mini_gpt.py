"""Phase 2 任务 2：从零预训练微型 GPT 与 Classic vs Modern 架构消融对比。

特点：
1. 零外部下载：内置轻量级训练语料，同时支持 `--text-file` 加载你自己的外部文本文件。
2. 双架构一键对比：
   - `--arch classic`：2017 经典风格（绝对位置编码 + LayerNorm + GELU + MHA）
   - `--arch modern` ：现代 LLM 风格（RoPE + RMSNorm + SwiGLU + GQA + KV Cache）
3. 双端硬件兼容：
   - 公司 Codespaces CPU：`uv run python phase2/02_mini_gpt.py --arch modern --fast-dev-run`
   - 家里 RTX 5060 Ti GPU：`uv run python phase2/02_mini_gpt.py --arch modern --max-steps 600`
4. 破坏性实验开关：
   - `--no-causal-mask`：故意关闭因果掩码，观察训练 Loss 虚低但生成完全失控的信息泄漏现象。
"""

from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# 内置轻量级语料（零下载即可直接训练，观察 Loss 收敛与采样生成）
# =============================================================================

BUILTIN_PARAGRAPHS = [
    "第一性原理要求我们回到问题的起点：为什么需要自注意力机制？因为循环神经网络只能逐字串行计算，长距离信息容易遗忘。",
    "在自注意力机制中，每个词都会生成查询向量Q、键向量K和值向量V。用Q去和所有K做点积打分，再对V加权求和。",
    "点积分数必须除以维度平方根，否则高维向量的方差会急剧放大，导致Softmax进入饱和区，反向传播梯度消失。",
    "因果掩码把分数矩阵的上三角填入负无穷，确保每个位置只能看见历史词元，绝对不能偷看未来的答案。",
    "多头注意力把隐藏维度拆分成多个独立子空间，让模型同时关注语法结构、代词指代和长距离语义关联。",
    "推理生成阶段每吐出一个新词都要复用历史键值，这就是KV缓存。缓存省去了重复计算，却会消耗大量显存。",
    "分组查询注意力让多个查询头共享同一组键值头，既大幅压缩了显存占用和访存带宽，又几乎不损失生成质量。",
    "旋转位置编码通过二维平面旋转给查询和键注入位置角度，两个向量的内积天然只依赖它们的相对距离。",
    "均方根归一化省去了减均值步骤，配合前置归一化和残差连接，让深层大模型训练更加稳定高效。",
    "门控前馈网络引入双支路乘法阀门，根据上下文动态放大关键特征并抑制噪声，同参数量下表达能力更强。",
    "大模型推理分为预填充和解码两个阶段：预填充是计算受限的矩阵乘法，解码是访存受限的逐词生成。",
    "困惑度是交叉熵损失的自然指数，直观表示模型在预测下一个词元时平均在多少个候选词之间犹豫不决。",
    "工程转型需要把数学直觉映射到系统知识：注意力像带权重的模糊哈希查询，KV缓存像内存对象池，残差像增量补丁。",
    "写完模型代码后的第一个健康检查，是观察第零步损失是否接近词表大小的自然对数，确认梯度畅通无阻。",
]

BUILTIN_CORPUS = "\n".join(BUILTIN_PARAGRAPHS * 25) + "\n"


# =============================================================================
# 极简字符级分词器（零外部依赖，支持中英文无缝处理）
# =============================================================================


class CharTokenizer:
    def __init__(self, text: str) -> None:
        chars = sorted(set(text))
        self.stoi: dict[str, int] = {ch: i for i, ch in enumerate(chars)}
        self.itos: dict[int, str] = {i: ch for i, ch in enumerate(chars)}
        self.vocab_size = len(chars)

    def encode(self, text: str) -> list[int]:
        return [self.stoi[ch] for ch in text if ch in self.stoi]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.itos[i] for i in ids if i in self.itos)


# =============================================================================
# 模型配置与核心组件
# =============================================================================


@dataclass
class GPTConfig:
    vocab_size: int
    max_seq_len: int = 128
    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 4
    n_kv_heads: int = 2
    dropout: float = 0.1
    arch: str = "modern"  # "classic" | "modern"
    causal: bool = True


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # dim=-1 只在单个词自己的特征维归一化（避免跨词泄露）；
        # keepdim=True 保持尾维为 1 以便后续广播相乘；+eps 防全零向量除零出 NaN；rsqrt 一步求 1/sqrt 更稳更快
        inv_rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * inv_rms * self.weight


def precompute_rope_cache(seq_len: int, head_dim: int, base: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    # 低维转得快（分辨近距）、高维转得慢（分辨远距），避免所有维度同速撞角度
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    positions = torch.arange(seq_len, dtype=torch.float32)
    # outer 外积生成 (位置, 维度对) 旋转角度表；cos/sin 保证二维旋转不改变向量长度
    angles = torch.outer(positions, inv_freq)
    return torch.cos(angles), torch.sin(angles)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # 0::2 / 1::2 把相邻维配成二维坐标 (x, y) 做旋转；unsqueeze 对齐 (1, 1, T, D/2) 广播到所有 B/H
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    cos_b = cos.unsqueeze(0).unsqueeze(0)
    sin_b = sin.unsqueeze(0).unsqueeze(0)
    out_even = x_even * cos_b - x_odd * sin_b
    out_odd = x_even * sin_b + x_odd * cos_b
    # 用 stack + flatten(-2) 交错还原 [e0, o0, e1, o1, ...]；若错用 cat 会打乱相邻配对
    return torch.stack([out_even, out_odd], dim=-1).flatten(-2)


class CausalSelfAttention(nn.Module):
    """统一支持 Classic MHA 与 Modern (GQA + RoPE + KV Cache) 的注意力层。"""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        assert config.d_model % config.n_heads == 0, "d_model 必须能被 n_heads 整除"
        assert config.n_heads % config.n_kv_heads == 0, "n_heads 必须能被 n_kv_heads 整除"

        self.use_rope = config.arch == "modern"
        self.causal = config.causal
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.n_rep = config.n_heads // config.n_kv_heads
        self.head_dim = config.d_model // config.n_heads

        if self.use_rope:
            assert self.head_dim % 2 == 0, "使用 RoPE 时 head_dim 必须为偶数"

        self.wq = nn.Linear(config.d_model, self.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(config.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(config.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(config.d_model, config.d_model, bias=False)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

    def forward(
        self,
        x: torch.Tensor,
        rope_cos: torch.Tensor | None = None,
        rope_sin: torch.Tensor | None = None,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        bsz, t_q, _ = x.shape

        # transpose(1, 2) 把头数 H 挪到 T 前面：@ 只乘最后两维，这样每个头才能独立并行算 (T_q, D) @ (D, T_k)
        q = self.wq(x).view(bsz, t_q, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(bsz, t_q, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(bsz, t_q, self.n_kv_heads, self.head_dim).transpose(1, 2)

        if self.use_rope:
            assert rope_cos is not None and rope_sin is not None
            q = apply_rope(q, rope_cos, rope_sin)
            k = apply_rope(k, rope_cos, rope_sin)

        if past_kv is not None:
            past_k, past_v = past_kv
            # dim=2 是时间/序列维 T（形状为 B, H_kv, T, D），把新算的 K/V 追加到历史末尾
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)
        # 必须在 repeat_interleave 扩展前存缓存！否则显存开销直接退回 MHA
        present_kv = (k, v)

        if self.n_rep > 1:
            # 沿头维 dim=1 复制对齐到 n_heads，否则 Q 与 K/V 头数不同无法做矩阵乘法
            k_exp = k.repeat_interleave(self.n_rep, dim=1)
            v_exp = v.repeat_interleave(self.n_rep, dim=1)
        else:
            k_exp, v_exp = k, v

        t_k = k_exp.shape[2]
        # 除以 sqrt(head_dim) 把点积方差拉回 ~1，防止高维时 Softmax 饱和导致梯度消失
        scores = (q @ k_exp.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if self.causal and t_q > 1:
            # diagonal = t_k - t_q + 1 同时兼容全量前向 (t_q==t_k -> diagonal=1) 与分块预填充；
            # 填 -inf 而非 0，因为 e^0=1 会漏未来权重，e^(-inf)=0 才会彻底清零
            mask = torch.triu(torch.ones(t_q, t_k, dtype=torch.bool, device=x.device), diagonal=t_k - t_q + 1)
            scores = scores.masked_fill(mask, float("-inf"))

        # dim=-1 按行归一化，使当前词对所有可见历史词的权重之和严格等于 1
        weights = F.softmax(scores, dim=-1)
        weights = self.attn_dropout(weights)
        # transpose 只改索引视图不改内存顺序；不先调 .contiguous() 就调 .view() 会报错
        out = (weights @ v_exp).transpose(1, 2).contiguous().view(bsz, t_q, -1)
        return self.resid_dropout(self.wo(out)), present_kv


class ClassicMLP(nn.Module):
    """经典 2 层 FFN：Linear -> GELU -> Linear。"""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.fc1 = nn.Linear(config.d_model, 4 * config.d_model)
        self.fc2 = nn.Linear(4 * config.d_model, config.d_model)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 没有非线性激活函数 F.gelu，叠多少层 Linear 都会坍缩成 1 个普通矩阵
        return self.dropout(self.fc2(F.gelu(self.fc1(x))))


class SwiGLUMLP(nn.Module):
    """现代 3 层门控 FFN：W_down(SiLU(W_gate(x)) * W_up(x))，隐藏维度按 8/3 倍缩放以对齐参数量。"""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        # 经典 FFN 是 2 个 d x 4d 矩阵 (=8d^2)；SwiGLU 有 3 个矩阵，按 8/3 倍缩宽才能总参数量基本持平
        raw_hidden = int(8 * config.d_model / 3)
        # 向上对齐到 32 的倍数：方便 GPU Tensor Core 按块并行计算，避免尾块浪费
        hidden_dim = max(32, ((raw_hidden + 31) // 32) * 32)
        self.w_gate = nn.Linear(config.d_model, hidden_dim, bias=False)
        self.w_up = nn.Linear(config.d_model, hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, config.d_model, bias=False)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # SiLU(z)=z*sigmoid(z) 作为平滑“阀门”，逐元素控制 w_up 提取出的特征哪些放行、哪些抑制
        return self.dropout(self.w_down(F.silu(self.w_gate(x)) * self.w_up(x)))


class TransformerBlock(nn.Module):
    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        norm_cls = RMSNorm if config.arch == "modern" else nn.LayerNorm
        self.norm1 = norm_cls(config.d_model)
        self.attn = CausalSelfAttention(config)
        self.norm2 = norm_cls(config.d_model)
        self.mlp = SwiGLUMLP(config) if config.arch == "modern" else ClassicMLP(config)

    def forward(
        self,
        x: torch.Tensor,
        rope_cos: torch.Tensor | None = None,
        rope_sin: torch.Tensor | None = None,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        attn_out, present_kv = self.attn(self.norm1(x), rope_cos=rope_cos, rope_sin=rope_sin, past_kv=past_kv)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x, present_kv


class MiniGPT(nn.Module):
    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.config = config
        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.emb_dropout = nn.Dropout(config.dropout)

        if config.arch == "classic":
            self.pos_emb: nn.Embedding | None = nn.Embedding(config.max_seq_len, config.d_model)
            self.register_buffer("rope_cos", None, persistent=False)
            self.register_buffer("rope_sin", None, persistent=False)
        else:
            self.pos_emb = None
            cos, sin = precompute_rope_cache(config.max_seq_len, config.d_model // config.n_heads)
            # register_buffer：跟着模型自动搬到 CPU/GPU 但不参与优化器更新；persistent=False 不写进权重文件
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)

        self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layers)])
        self.final_norm = RMSNorm(config.d_model) if config.arch == "modern" else nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        # 权重共享（Weight Tying）：输入词表嵌入与输出分类头共享矩阵，省参数且收敛更快
        self.lm_head.weight = self.tok_emb.weight
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        # std=0.02 小方差初始化：防止第 0 步 logits 过大导致 Softmax 饱和、梯度断流（让初始 Loss 接近 ln(V)）
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        past_kvs: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        start_pos: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor | None, list[tuple[torch.Tensor, torch.Tensor]]]:
        _, seq_len = input_ids.shape
        if start_pos + seq_len > self.config.max_seq_len:
            raise ValueError(
                f"序列长度超出 max_seq_len={self.config.max_seq_len} (start_pos={start_pos}, seq_len={seq_len})"
            )

        x = self.tok_emb(input_ids)
        if self.pos_emb is not None:
            positions = torch.arange(start_pos, start_pos + seq_len, device=input_ids.device)
            x = x + self.pos_emb(positions)
        x = self.emb_dropout(x)

        rope_cos = self.rope_cos[start_pos : start_pos + seq_len] if self.rope_cos is not None else None
        rope_sin = self.rope_sin[start_pos : start_pos + seq_len] if self.rope_sin is not None else None

        present_kvs: list[tuple[torch.Tensor, torch.Tensor]] = []
        for idx, block in enumerate(self.blocks):
            layer_past = past_kvs[idx] if past_kvs is not None else None
            x, layer_present = block(x, rope_cos=rope_cos, rope_sin=rope_sin, past_kv=layer_past)
            present_kvs.append(layer_present)

        logits = self.lm_head(self.final_norm(x))
        loss = None
        if targets is not None:
            # F.cross_entropy 要求 2D (样本数, 类别数) 与 1D 标签；内部融合 log_softmax 防 log(0) 出 NaN
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss, present_kvs

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 0.8,
        top_k: int = 20,
    ) -> torch.Tensor:
        """带 KV Cache 的自回归文本生成（支持贪心与温度 + Top-K 采样）。"""
        self.eval()
        generated = prompt_ids.clone()
        max_len = self.config.max_seq_len

        # Prefill 阶段：截断到 max_seq_len 之内，一次性算完 Prompt 的 KV Cache
        ctx = generated[:, -max_len:]
        logits, _, past_kvs = self(ctx, past_kvs=None, start_pos=0)
        cur_pos = ctx.shape[1]

        for _ in range(max_new_tokens):
            next_logits = logits[:, -1, :]  # (B, V)
            if temperature <= 0.0:
                # 贪心解码：永远选最高分，确定但容易死循环复读
                next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
            else:
                # 温度缩放：<1 拉大差距（更稳），>1 抹平差距（更随机/发散）
                scaled = next_logits / temperature
                if top_k > 0:
                    # Top-K 截断：把前 K 名以外的冷门垃圾词填成 -inf，防止小概率胡言乱语
                    k = min(top_k, scaled.size(-1))
                    top_vals, _ = torch.topk(scaled, k)
                    scaled = scaled.masked_fill(scaled < top_vals[:, -1:], float("-inf"))
                probs = F.softmax(scaled, dim=-1)
                # 按概率分布加权随机抽签（避免 argmax 的机械复读）
                next_token = torch.multinomial(probs, num_samples=1)

            generated = torch.cat([generated, next_token], dim=1)

            # Decode 阶段：如果超过上下文上限（RoPE/位置表长度有界），滑窗重建 Cache；否则只送 1 个新 token
            if cur_pos >= max_len:
                ctx = generated[:, -(max_len - 1) :]
                logits, _, past_kvs = self(ctx, past_kvs=None, start_pos=0)
                cur_pos = ctx.shape[1]
            else:
                logits, _, past_kvs = self(next_token, past_kvs=past_kvs, start_pos=cur_pos)
                cur_pos += 1

        return generated


# =============================================================================
# 数据采样、评估与学习率调度
# =============================================================================


def get_batch(
    data: torch.Tensor, batch_size: int, seq_len: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    max_start = len(data) - seq_len - 1
    if max_start <= 0:
        raise ValueError(f"语料长度 ({len(data)}) 过短，无法切出 seq_len={seq_len} 的样本")
    idx = torch.randint(0, max_start, (batch_size,))
    x = torch.stack([data[i : i + seq_len] for i in idx]).to(device)
    y = torch.stack([data[i + 1 : i + seq_len + 1] for i in idx]).to(device)
    return x, y


@torch.no_grad()
def estimate_loss(
    model: MiniGPT,
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    batch_size: int,
    seq_len: int,
    eval_iters: int,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    results: dict[str, float] = {}
    for split, split_data in [("train", train_data), ("val", val_data)]:
        losses = []
        for _ in range(eval_iters):
            xb, yb = get_batch(split_data, batch_size, seq_len, device)
            _, loss, _ = model(xb, targets=yb)
            assert loss is not None
            losses.append(loss.item())
        results[split] = sum(losses) / len(losses)
    model.train()
    return results


def get_lr(step: int, max_steps: int, base_lr: float) -> float:
    # 为什么需要 Warmup + 余弦退火？
    # 开头参数随机、梯度噪声极大，步子太大会直接炸飞；后期接近谷底时逐步缩小步子，参数才能稳稳收敛
    warmup_steps = max(5, max_steps // 10)
    min_lr = base_lr * 0.1
    if step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
    return min_lr + cosine * (base_lr - min_lr)


# =============================================================================
# 主入口：训练 + 评估 + 温度采样展示
# =============================================================================


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 2 微型 GPT 训练与架构消融脚本")
    parser.add_argument("--arch", choices=["classic", "modern"], default="modern", help="classic 或 modern 架构")
    parser.add_argument("--fast-dev-run", action="store_true", help="快速冒烟模式（适合公司 CPU 几秒跑通）")
    parser.add_argument("--max-steps", type=int, default=400, help="训练总步数")
    parser.add_argument("--batch-size", type=int, default=32, help="每步批大小")
    parser.add_argument("--seq-len", type=int, default=96, help="上下文窗口长度")
    parser.add_argument("--d-model", type=int, default=128, help="模型隐藏维度")
    parser.add_argument("--n-layers", type=int, default=4, help="Transformer 层数")
    parser.add_argument("--n-heads", type=int, default=4, help="Query 注意力头数")
    parser.add_argument("--n-kv-heads", type=int, default=None, help="Modern 架构的 KV 头数（默认 n_heads // 2）")
    parser.add_argument("--lr", type=float, default=3e-3, help="最大学习率")
    parser.add_argument("--dropout", type=float, default=0.1, help="Dropout 比例")
    parser.add_argument("--text-file", type=str, default=None, help="可选外部 UTF-8 文本语料路径")
    parser.add_argument("--prompt", type=str, default="在自注意力机制中，", help="采样生成起始提示词")
    parser.add_argument("--max-new-tokens", type=int, default=60, help="生成的新字符数量")
    parser.add_argument("--temperature", type=float, default=0.8, help="采样温度（0.0 表示贪心解码）")
    parser.add_argument("--top-k", type=int, default=20, help="Top-K 采样截断大小")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--cpu", action="store_true", help="强制使用 CPU")
    parser.add_argument("--no-causal-mask", action="store_true", help="[破坏性实验] 关闭因果掩码观察信息泄漏")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # 快速冒烟模式：覆盖为小尺寸配置，确保在公司 Codespaces CPU 上几秒内跑通
    if args.fast_dev_run:
        args.max_steps = 20
        args.batch_size = 8
        args.seq_len = 64
        args.d_model = 64
        args.n_layers = 2
        args.n_heads = 4
        args.max_new_tokens = 30

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")

    # 1. 加载语料与分词器
    if args.text_file:
        text = Path(args.text_file).read_text(encoding="utf-8")
        corpus_desc = f"外部文件 ({args.text_file})"
    else:
        text = BUILTIN_CORPUS
        corpus_desc = "内置轻量中文 LLM 语料"

    tokenizer = CharTokenizer(text)
    all_ids = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    split_idx = int(0.9 * len(all_ids))
    # 留出 10% 做 val_data（验证集，绝不参与训练背题）：用于抓“死记硬背（过拟合）”
    train_data = all_ids[:split_idx]
    val_data = all_ids[split_idx:]

    # 2. 组装模型配置
    if args.arch == "classic":
        n_kv_heads = args.n_heads
    else:
        n_kv_heads = args.n_kv_heads if args.n_kv_heads is not None else max(1, args.n_heads // 2)

    config = GPTConfig(
        vocab_size=tokenizer.vocab_size,
        max_seq_len=args.seq_len,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        n_kv_heads=n_kv_heads,
        dropout=args.dropout,
        arch=args.arch,
        causal=not args.no_causal_mask,
    )
    model = MiniGPT(config).to(device)

    print("=" * 78)
    print(f"MiniGPT 训练启动 | 架构: {config.arch.upper()} | 设备: {device}")
    print(f"语料: {corpus_desc} | 总字符: {len(all_ids)} | 词表大小 V={config.vocab_size}")
    print(
        f"模型超参: layers={config.n_layers}, d_model={config.d_model}, "
        f"heads={config.n_heads}, kv_heads={config.n_kv_heads}, seq_len={config.max_seq_len}, "
        f"参数量={model.count_parameters():,}"
    )
    if not config.causal:
        print("[警告] 已启用 --no-causal-mask 破坏性实验：因果掩码已关闭，将发生未来信息泄漏！")
    print(f"理论随机盲猜 Loss = ln({config.vocab_size}) = {math.log(config.vocab_size):.4f}")
    print("=" * 78)

    # 3. 优化器与训练循环
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    eval_interval = max(5, args.max_steps // 8)
    eval_iters = 4 if args.fast_dev_run else 10

    start_time = time.perf_counter()
    step_start = start_time
    tokens_since_log = 0

    print(f"{'step':>6s} | {'train_loss':>10s} | {'val_loss':>10s} | {'val_ppl':>8s} | {'lr':>9s} | {'tok/s':>9s}")
    print("-" * 66)

    for step in range(args.max_steps):
        lr = get_lr(step, args.max_steps, args.lr)
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        if step == 0 or (step + 1) % eval_interval == 0 or step == args.max_steps - 1:
            metrics = estimate_loss(model, train_data, val_data, args.batch_size, args.seq_len, eval_iters, device)
            elapsed_chunk = max(time.perf_counter() - step_start, 1e-6)
            tok_per_sec = tokens_since_log / elapsed_chunk if tokens_since_log > 0 else 0.0
            val_ppl = math.exp(min(metrics["val"], 20.0))
            print(
                f"{step:6d} | {metrics['train']:10.4f} | {metrics['val']:10.4f} | "
                f"{val_ppl:8.2f} | {lr:9.2e} | {tok_per_sec:9.0f}"
            )
            step_start = time.perf_counter()
            tokens_since_log = 0

        xb, yb = get_batch(train_data, args.batch_size, args.seq_len, device)
        # PyTorch 默认会“累加”上一步的梯度；不先清零（set_to_none=True 还更省清零写入），更新方向就会越攒越歪
        optimizer.zero_grad(set_to_none=True)
        _, loss, _ = model(xb, targets=yb)
        assert loss is not None
        loss.backward()
        # 梯度裁剪：防止偶尔撞上极端 batch 出现巨大梯度尖峰，把权重一下踢成 NaN
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        tokens_since_log += args.batch_size * args.seq_len

    total_sec = time.perf_counter() - start_time
    print("-" * 66)
    print(f"训练完成！总耗时: {total_sec:.2f} 秒\n")

    # 4. 采样生成演示（对比贪心与不同 temperature 效果）
    prompt_ids_list = tokenizer.encode(args.prompt)
    if not prompt_ids_list:
        prompt_ids_list = [int(train_data[0].item())]
        used_prompt = tokenizer.decode(prompt_ids_list)
        print(f"[提示] 自定义 prompt 字符不在当前语料词表中，已回退为: {used_prompt!r}")
    else:
        used_prompt = tokenizer.decode(prompt_ids_list)

    prompt_tensor = torch.tensor([prompt_ids_list], dtype=torch.long, device=device)
    print(f"【采样生成对比】(起始提示词: {used_prompt!r}, 新生成 {args.max_new_tokens} 字符)")

    temps_to_show = [0.0, args.temperature, 1.8] if args.temperature not in (0.0, 1.8) else [0.0, 0.8, 1.8]
    for temp in temps_to_show:
        label = "贪心解码 (temp=0.0)" if temp == 0.0 else f"温度采样 (temp={temp})"
        out_ids = model.generate(
            prompt_tensor,
            max_new_tokens=args.max_new_tokens,
            temperature=temp,
            top_k=args.top_k,
        )
        generated_text = tokenizer.decode(out_ids[0].tolist()).replace("\n", " ")
        print(f"\n  [{label}]\n  {generated_text}")


if __name__ == "__main__":
    main()
