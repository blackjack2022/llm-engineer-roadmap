"""Phase 2 任务 1：现代 LLM 核心算子手写练习（5 大模块 1:1 闭环，共 7 道渐进题）。

推荐采用“学完 1 小节 → 立刻练 1 小节（1:1 闭环）”节奏：
先阅读 `phase2/00_mental_model.md` 对应章节并运行 `phase2/00_components_demo.py --section K`，
随后立刻完成本文件对应的 Section K 练习并单节校验：

    uv run python phase2/01_attention_exercises.py --section 1   # Section 1: BPE 单步统计与合并
    uv run python phase2/01_attention_exercises.py --section 2   # Section 2: Scaled Dot-Product Attention
    uv run python phase2/01_attention_exercises.py --section 3   # Section 3: RMSNorm + RoPE + SwiGLU
    uv run python phase2/01_attention_exercises.py --section 4   # Section 4: GQA + KV Cache
    uv run python phase2/01_attention_exercises.py --section 5   # Section 5: Next-Token 错位交叉熵 Loss
    uv run python phase2/01_attention_exercises.py --section all # 全部 7 题总验收（默认）
    uv run python phase2/01_attention_exercises.py --cpu         # 强制在 CPU 上校验
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Callable
import math

import torch
import torch.nn.functional as F


# =============================================================================
# Section 1 练习：手写 BPE（Byte-Pair Encoding）单步统计与合并
# =============================================================================


def bpe_count_and_merge_once(
    ids: list[int],
    new_id: int,
) -> tuple[tuple[int, int], list[int]]:
    """Section 1 练习：实现 BPE（Byte-Pair Encoding，字节对编码）训练期的单步高频对统计与合并。

    原始痛点：
        神经网络不认识汉字或英文字母，只认识整数编号（token ID，其中 token / 词元是文本切分后的最小积木块）。
        如果按单字符切分，一句话会变成几百个 token，导致后续注意力计算量暴涨；
        如果按完整单词切分，词表会膨胀到数百万，遇到新词或拼写错误还会退化成未知词 <UNK>（OOV，词表外未知词）造成信息丢失。

    为什么要写它：
        现代大模型分词器（BPE）从 0..255 单字节出发（覆盖任何 UTF-8 文本、永不 OOV），
        在训练阶段反复做同一件事：找出当前序列中出现最频繁的一对相邻 token `(a, b)`，
        并把序列里所有相邻出现的 `(a, b)` 从左到右合并成一个新的 `new_id`。
        亲手写出这一核心原语，就能彻底看懂 BPE 词表是如何把高频词压缩成 1 个 token 的。

    输入类型与约束：
        ids:    list[int] -- 当前的整数 token ID 序列（长度 >= 2），请勿原地修改它
        new_id: int       -- 分配给最高频相邻对的新 token ID（例如 256）

    输出：
        (best_pair, merged_ids)
        - best_pair:  tuple[int, int] -- 频次最高的相邻 token 对 `(a, b)`；
                                         若多对频次并列第一，取字典序最小（先比第 1 个数、再比第 2 个数，
                                         例如 (1, 2) < (5, 6)）以保证结果确定可复现。
        - merged_ids: list[int]       -- 将 `ids` 中所有相邻出现的 `best_pair` 从左到右合并为 `new_id` 后的新列表。

    实现提示（先想清“为什么要这么写，不写会怎样”）：
        1. 统计相邻对频次：用 `Counter(zip(ids, ids[1:]))`（或手写 `for a, b in zip(ids, ids[1:]):` 累加到 dict）。
           - 为什么用 `zip(ids, ids[1:])`？它会自动把 `[x0, x1, x2]` 配对成 `(x0, x1), (x1, x2)`，既简洁又不会下标越界。
        2. 找出最高频对并按字典序打破平手：
           `best_pair = min(counts, key=lambda p: (-counts[p], p))`
           - 为什么 key 写成 `(-counts[p], p)`？频次取负后数值越小代表原频次越高；
             频次打平时 Python 自动按元组 `p = (a, b)` 字典序取最小，避免依赖插入顺序导致结果漂移。
        3. 从左到右贪心合并（关键边界：必须用 `while i < len(ids):` 手动控制步进）：
           - 若 `i < len(ids) - 1 and ids[i] == best_pair[0] and ids[i + 1] == best_pair[1]`：
             把 `new_id` 追加到结果列表，并执行 `i += 2`（跳过已被合并消耗掉的第 2 个元素！）；
           - 否则：把 `ids[i]` 原样追加到结果列表，并执行 `i += 1`。
           - 小数字边界检查：遇到连续重叠 `[1, 1, 1]` 合并 `(1, 1) -> 99` 时，位置 0 和 1 合并后，
             位置 1 已被用掉，下标跳到位置 2，结果必须是 `[99, 1]`，绝不能重复消耗中间的 `1` 变成 `[99, 99]`！
    """
    # TODO: 删除下方 NotImplementedError 并完成你的实现
    raise NotImplementedError("请完成 Section 1 练习: bpe_count_and_merge_once")


# =============================================================================
# Section 2 练习（原练习 1）：手写带因果掩码的 Scaled Dot-Product Attention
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
# Section 3 练习 A（原练习 2）：手写 RMSNorm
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
# Section 3 练习 B（原练习 3）：手写 RoPE（旋转位置编码两两配对旋转）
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
# Section 3 练习 C：手写 SwiGLU 门控前馈网络（FFN）
# =============================================================================


def swiglu_ffn(
    x: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
) -> torch.Tensor:
    """Section 3 练习 C：手写现代大模型标配的 SwiGLU（门控前馈网络，Feed-Forward Network）。

    原始痛点：
        注意力机制只负责把句子里不同位置的信息“搬运汇总”，但每个 token 自身还需要前馈网络（FFN）
        做深度的非线性特征加工与知识存储。如果没有非线性激活函数，叠 100 层线性矩阵乘法也会在数学上坍缩成
        1 个普通矩阵；而早期的单路 ReLU 会把负数一刀砍成 0 导致神经元永久失活，普通单路 GELU 在同参数量下
        又缺少“按上下文动态开关通道”的细粒度控制。

    为什么要写它：
        Llama 3 / Qwen / DeepSeek 统一改用 SwiGLU 双支路门控结构：
        一条支路 `x @ w_up.T` 负责提取候选特征，另一条支路 `F.silu(x @ w_gate.T)`（其中平滑激活函数
        `SiLU(z) = z * sigmoid(z)` 会把输入调成柔和的开度系数）充当“水龙头阀门 / 混音台推子”，
        两条支路逐元素相乘动态放行关键特征、抑制噪声，最后再用 `w_down` 压回原维度 `D`：
            out = (F.silu(x @ w_gate.T) * (x @ w_up.T)) @ w_down.T

    输入 Shape：
        x:      (..., D) -- 任意前导维度的输入张量，例如 (B, T, D) 或 (B, D)（D = 模型隐藏维度 d_model）
        w_gate: (H, D)   -- 阀门支路权重矩阵（与 nn.Linear(D, H).weight 同形状，H = 门控隐藏层宽度）
        w_up:   (H, D)   -- 特征提取支路权重矩阵，形状 (H, D)
        w_down: (D, H)   -- 输出降维权重矩阵（与 nn.Linear(H, D).weight 同形状）

    输出 Shape：
        与 x 形状完全相同 (..., D)

    实现提示（先想清“为什么要这么写，不写会怎样”）：
        1. 计算阀门支路：`gate = F.silu(x @ w_gate.T)`，形状变为 `(..., H)`。
           - 为什么要写 `.T`（转置）？PyTorch 中 `nn.Linear(in_dim, out_dim)` 把权重存成 `(out_dim, in_dim)`，
             因此 `w_gate` 形状是 `(H, D)`；不转置成 `(D, H)` 的话，`x` 的尾维 `D` 与 `w_gate` 维度对不上会直接报错。
           - 为什么要套 `F.silu(...)`？提供平滑非线性，避免多层矩阵坍缩成线性变换，也避免 ReLU 把小负数一刀砍死。
        2. 计算特征支路：`up = x @ w_up.T`，形状同样为 `(..., H)`。
        3. 双支路逐元素相乘做门控过滤：`gated = gate * up`，形状为 `(..., H)`。
           - 注意是逐元素乘 `*`（不是矩阵乘 `@`），让每个隐藏通道各自接受对应阀门的放大或关闭。
        4. 降维投回原维度：`return gated @ w_down.T`，形状回到 `(..., D)`。
    """
    # TODO: 删除下方 NotImplementedError 并完成你的实现
    raise NotImplementedError("请完成 Section 3 练习 C: swiglu_ffn")


# =============================================================================
# Section 4 练习（原练习 4）：手写支持 KV Cache 的 GQA（分组查询注意力）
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
# Section 5 练习：手写 Next-Token Prediction 错位交叉熵 Loss
# =============================================================================


def compute_next_token_loss(
    logits: torch.Tensor,
    token_ids: torch.Tensor,
) -> torch.Tensor:
    """Section 5 练习：实现自回归语言模型的 Next-Token Prediction（下一个词预测）错位交叉熵 Loss。

    原始痛点：
        GPT 的训练目标非常纯粹：给定前面所有词，预测紧接着的下一个词。
        前向传播一口气对整条序列 `token_ids`（形状 `(B, T)`）的每个位置都给出了原始预测打分 `logits`
        （尚未经过 Softmax 转概率的分数，形状 `(B, T, V)`，`V` = 词表大小）。
        这里有两个最容易踩坑的死穴：
        1. 如果不做“错位对齐（Shift-by-1）”，直接拿位置 `t` 的 `logits` 去预测位置 `t` 自己的 `token_ids`，
           模型只要偷懒“复读当前输入”就能把误差降成 0，根本学不会预测下一个词！
        2. `F.cross_entropy` 要求输入是 2D 矩阵 `(样本总数, 类别数 V)`、标签是 1D 向量 `(样本总数,)`，
           直接塞入 3D 张量 `(B, T, V)` 会形状错位或报错。

    为什么要写它：
        把 `logits` 去掉最后一个位置（最后一个词后面没有已知标准答案），把 `token_ids` 去掉第一个位置
        （第 0 个词前面没有上文），让位置 0 严格猜位置 1、位置 1 猜位置 2……一次前向同时产生 `B * (T - 1)` 份
        有效监督信号；再展平送入 `F.cross_entropy`（内部融合了数值稳定的 `log_softmax`，防止自己先算
        Softmax 再取 `log(0)` 溢出成 `NaN`），返回标量交叉熵 Loss（预测误差扣分，越小越准）。

    输入 Shape：
        logits:    (B, T, V) -- 浮点张量，模型对词表里每个候选词打出的原始得分（T >= 2）
        token_ids: (B, T)    -- 整型张量（torch.long），整条输入序列的真实词元编号

    输出 Shape：
        loss: () -- 0 维标量浮点张量（loss.ndim == 0），所有 B * (T - 1) 个错位预测位置的平均交叉熵 Loss

    实现提示（先想清“为什么要这么写，不写会怎样”）：
        1. 错位切片（Shift-by-1）：
           - `shift_logits = logits[:, :-1, :]`  -> 形状 `(B, T - 1, V)`
           - `shift_targets = token_ids[:, 1:]`  -> 形状 `(B, T - 1)`
           （小数字例：若序列是 `[10, 20, 30, 40]`，则位置 0/1/2 的打分分别去猜 `20 / 30 / 40`；
            不切错位就成了“拿 10 猜 10”的自抄作弊！）
        2. 展平后送入 `F.cross_entropy`：
           - `vocab_size = shift_logits.size(-1)`
           - `return F.cross_entropy(shift_logits.reshape(-1, vocab_size), shift_targets.reshape(-1))`
           - 为什么必须用 `.reshape(...)` 而不是 `.view(...)`？
             切片 `[:, :-1, :]` 和 `[:, 1:]` 会让底层内存变得不连续（non-contiguous），直接 `.view()` 会报 RuntimeError！
           - 切记不要提前自己套 `F.softmax(shift_logits)`，`F.cross_entropy` 接收的是原始 `logits`。
    """
    # TODO: 删除下方 NotImplementedError 并完成你的实现
    raise NotImplementedError("请完成 Section 5 练习: compute_next_token_loss")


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


def _check_bpe_count_and_merge_once(_device: torch.device) -> None:
    # 1. 基础高频对统计与合并
    ids1 = [1, 2, 1, 2, 3]
    pair1, merged1 = bpe_count_and_merge_once(ids1, new_id=256)
    assert pair1 == (1, 2), f"期望最高频 pair 为 (1, 2)，实际 {pair1}"
    assert merged1 == [256, 256, 3], f"期望合并结果为 [256, 256, 3]，实际 {merged1}"
    assert ids1 == [1, 2, 1, 2, 3], "请勿原地修改传入的 ids 列表"

    # 2. 连续重叠边界：[1, 1, 1] 必须从左到右只合并前两个
    pair2, merged2 = bpe_count_and_merge_once([1, 1, 1], new_id=99)
    assert pair2 == (1, 1), f"期望最高频 pair 为 (1, 1)，实际 {pair2}"
    assert merged2 == [99, 1], f"连续重叠 [1, 1, 1] 应只合并前两个得到 [99, 1]，实际 {merged2}"

    # 3. 偶数个连续重叠：[1, 1, 1, 1] 合并为 [100, 100]
    pair3, merged3 = bpe_count_and_merge_once([1, 1, 1, 1], new_id=100)
    assert pair3 == (1, 1), f"期望最高频 pair 为 (1, 1)，实际 {pair3}"
    assert merged3 == [100, 100], f"连续重叠 [1, 1, 1, 1] 应得到 [100, 100]，实际 {merged3}"

    # 4. 平手打破规则：(5, 6) 与 (1, 2) 均为 2 次，应取字典序更小的 (1, 2)
    pair4, merged4 = bpe_count_and_merge_once([5, 6, 1, 2, 5, 6, 1, 2], new_id=257)
    assert pair4 == (1, 2), f"频次并列时应取字典序最小的 (1, 2)，实际 {pair4}"
    assert merged4 == [5, 6, 257, 5, 6, 257], f"平手合并结果不正确，实际 {merged4}"


def _check_swiglu_ffn(device: torch.device) -> None:
    bsz, seq_len, d_model, hidden_dim = 2, 5, 16, 32
    x = torch.randn(bsz, seq_len, d_model, device=device)
    w_gate = torch.randn(hidden_dim, d_model, device=device) * 0.2
    w_up = torch.randn(hidden_dim, d_model, device=device) * 0.2
    w_down = torch.randn(d_model, hidden_dim, device=device) * 0.2

    out = swiglu_ffn(x, w_gate, w_up, w_down)
    expected = (F.silu(x @ w_gate.T) * (x @ w_up.T)) @ w_down.T
    assert out.shape == x.shape, f"期望 shape {tuple(x.shape)}，实际 {tuple(out.shape)}"
    assert torch.allclose(out, expected, atol=1e-5), (
        f"SwiGLU 数值与参考公式不一致，最大误差={(out - expected).abs().max().item():.2e}"
    )

    # 兼容 2D 输入 (B, D)
    x_2d = torch.randn(3, d_model, device=device)
    out_2d = swiglu_ffn(x_2d, w_gate, w_up, w_down)
    expected_2d = (F.silu(x_2d @ w_gate.T) * (x_2d @ w_up.T)) @ w_down.T
    assert out_2d.shape == x_2d.shape, f"2D 输入期望 shape {tuple(x_2d.shape)}，实际 {tuple(out_2d.shape)}"
    assert torch.allclose(out_2d, expected_2d, atol=1e-5), "2D 输入 SwiGLU 数值不一致"

    # 阀门关闭验证：当 w_gate 全 0 时，SiLU(0)=0，输出必须全为 0
    out_closed = swiglu_ffn(x, torch.zeros_like(w_gate), w_up, w_down)
    assert torch.allclose(out_closed, torch.zeros_like(x), atol=1e-6), (
        "阀门权重 w_gate 全为 0 时输出应全为 0，请检查是否对 gate 与 up 做了逐元素相乘"
    )


def _check_next_token_loss(device: torch.device) -> None:
    bsz, seq_len, vocab_size = 2, 6, 11
    token_ids = torch.tensor(
        [[0, 1, 2, 3, 4, 5], [5, 4, 3, 2, 1, 0]],
        dtype=torch.long,
        device=device,
    )
    logits = torch.randn(bsz, seq_len, vocab_size, device=device)
    # 故意在每个位置 t 给 token_ids[b, t]（当前自身）极高打分：
    # 若未做 Shift-by-1 错位对齐（自己抄自己），Loss 会虚低；正确错位后 Loss 会明显更高
    for b in range(bsz):
        for t in range(seq_len):
            logits[b, t, token_ids[b, t]] += 8.0

    loss = compute_next_token_loss(logits, token_ids)
    assert isinstance(loss, torch.Tensor), f"期望返回 torch.Tensor，实际返回 {type(loss).__name__}"
    assert loss.ndim == 0, f"期望返回 0 维标量 Loss（shape=()），实际 shape={tuple(loss.shape)}"

    expected = F.cross_entropy(logits[:, :-1, :].reshape(-1, vocab_size), token_ids[:, 1:].reshape(-1))
    unshifted = F.cross_entropy(logits.reshape(-1, vocab_size), token_ids.reshape(-1))
    assert not torch.allclose(loss, unshifted, atol=1e-2), (
        "检测到结果与不错位自抄 Loss 几乎相同！请检查是否错位切出 logits[:, :-1, :] 和 token_ids[:, 1:]"
    )
    assert torch.allclose(loss, expected, atol=1e-5), (
        f"错位交叉熵 Loss 数值不一致：期望 {expected.item():.6f}，实际 {loss.item():.6f}"
    )

    # 再测一组随机 batch，确认通用 (B, T, V) 形状与精度一致
    logits_rand = torch.randn(3, 5, 13, device=device)
    ids_rand = torch.randint(0, 13, (3, 5), device=device)
    loss_rand = compute_next_token_loss(logits_rand, ids_rand)
    expected_rand = F.cross_entropy(logits_rand[:, :-1, :].reshape(-1, 13), ids_rand[:, 1:].reshape(-1))
    assert loss_rand.ndim == 0, f"随机批次期望标量 Loss，实际 shape={tuple(loss_rand.shape)}"
    assert torch.allclose(loss_rand, expected_rand, atol=1e-5), "随机批次错位交叉熵 Loss 数值不一致"


SECTION_TITLES: dict[str, str] = {
    "1": "Section 1: BPE 分词（单步高频对统计与合并）",
    "2": "Section 2: Scaled Dot-Product Attention（缩放点积与因果掩码）",
    "3": "Section 3: 现代组件（RMSNorm + RoPE + SwiGLU）",
    "4": "Section 4: GQA + KV Cache（分组查询与增量缓存）",
    "5": "Section 5: Next-Token Prediction（错位交叉熵 Loss）",
}

SECTION_CHECKS: dict[str, list[tuple[str, Callable[[torch.device], None]]]] = {
    "1": [
        ("Section 1 | bpe_count_and_merge_once", _check_bpe_count_and_merge_once),
    ],
    "2": [
        ("Section 2 | scaled_dot_product_attention", _check_sdpa),
    ],
    "3": [
        ("Section 3A | rms_norm", _check_rms_norm),
        ("Section 3B | apply_rope", _check_apply_rope),
        ("Section 3C | swiglu_ffn", _check_swiglu_ffn),
    ],
    "4": [
        ("Section 4 | gqa_attention_with_kv_cache", _check_gqa_kv_cache),
    ],
    "5": [
        ("Section 5 | compute_next_token_loss", _check_next_token_loss),
    ],
}


def run_checks(section: str = "all", force_cpu: bool = False) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() and not force_cpu else "cpu")
    target_sections = ["1", "2", "3", "4", "5"] if section == "all" else [section]
    print(f"Running Phase 2 exercises on {device} | --section {section}\n")

    total_passed = 0
    total_checks = 0

    for sec in target_sections:
        checks = SECTION_CHECKS[sec]
        print(f"=== {SECTION_TITLES[sec]} ===")
        sec_passed = 0
        for name, fn in checks:
            torch.manual_seed(42)
            try:
                fn(device)
                print(f"[PASS] {name}")
                sec_passed += 1
            except NotImplementedError as exc:
                print(f"[TODO] {name} -> {exc}")
            except Exception as exc:
                print(f"[FAIL] {name} -> {type(exc).__name__}: {exc}")
        print(f"小节进度（Section {sec}）：{sec_passed}/{len(checks)} 已通过\n")
        total_passed += sec_passed
        total_checks += len(checks)

    if section == "all":
        print(f"总进度：{total_passed}/{total_checks} 已通过")
    elif total_passed == total_checks:
        next_sec = int(section) + 1
        if next_sec <= 5:
            print(
                f"🎉 Section {section} 全部通过！下一步进入 Section {next_sec} 演示：\n"
                f"   uv run python phase2/00_components_demo.py --section {next_sec}"
            )
        else:
            print(
                "🎉 Section 5 全部通过！建议跑一次全量总验收：\n"
                "   uv run python phase2/01_attention_exercises.py --section all"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase 2 核心算子手写练习校验器（按 Section 1~5 对齐演示）")
    parser.add_argument(
        "--section",
        choices=["1", "2", "3", "4", "5", "all"],
        default="all",
        help="选择校验的小节（1~5 或 all，默认 all）",
    )
    parser.add_argument("--cpu", action="store_true", help="强制在 CPU 上运行校验")
    args = parser.parse_args()
    run_checks(section=args.section, force_cpu=args.cpu)
