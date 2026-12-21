# Phase 2：吃透 Transformer 与手写 GPT（3～4 周）

> **阶段目标**：彻底拆解大模型“黑盒”，做到能手撕 Attention 与现代 LLM 核心组件，并从零预训练一个微型 GPT 模型。

---

## 学习内容拆解

### 第 1 周：语言模型基础与分词器（Tokenizer）
- 自回归语言模型（Causal Language Modeling）原理：Next Token Prediction 目标函数。
- 分词器原理：**BPE（Byte-Pair Encoding）** 与 SentencePiece，理解为什么中文在早期英文词表中 Token 消耗大、词表大小（Vocab Size）如何影响 Embedding 参数量。
- 动手实验：用 `tiktoken` 或 HuggingFace `tokenizers` 在一小段中文文本上训练一个微型 BPE 分词器。

### 第 2 周：现代 LLM 架构核心组件
对比原始 Transformer（2017）与现代主流 LLM（Llama 3 / Qwen / DeepSeek）的差异：
1. **Attention 演进**：
   - Scaled Dot-Product Attention 公式与 Causal Mask（下三角掩码）
   - **MHA -> MQA -> GQA（Grouped-Query Attention）**：为什么现代模型都用 GQA 减少 KV Cache 显存？
2. **位置编码**：
   - 绝对位置编码 vs **RoPE（旋转位置编码）** 的数学直觉与实现
3. **归一化与激活函数**：
   - Pre-Norm vs Post-Norm、**RMSNorm**（省去均值计算加速）
   - **SwiGLU** 激活函数
4. **推理加速核心**：
   - **KV Cache** 原理与显存占用计算（对比 Prefill 阶段与 Decode 阶段的计算特征）

### 第 3～4 周：手写 nanoGPT 与结构魔改
- **核心资源**：Andrej Karpathy 的 *Let's build GPT: from scratch, in code, spelled out* 及 `karpathy/nanoGPT` 仓库。
- 逐行手写并理解每个模块，在 Colab 或单卡 GPU 上用公开文本数据集（如微型中文小说或 Shakespeare 数据集）跑通从零预训练与文本采样生成。

---

## 本阶段必做实战任务

1. **手撕核心算子**：在独立脚本中不用 `nn.MultiheadAttention`，纯用 `torch.matmul` 实现支持 **GQA + RoPE + KV Cache** 的 Attention 模块，并验证带 KV Cache 和不带 KV Cache 生成结果完全一致。
2. **nanoGPT 魔改实验**：
   - 将基础 nanoGPT 的绝对位置编码替换为 **RoPE**，将 LayerNorm 替换为 **RMSNorm**，将 GELU 替换为 **SwiGLU**。
   - 对比改造前后在相同步数下的验证集 Loss（Val Loss）与训练速度，记录实验数据。

---

## 验收标准
- [ ] 能向他人清晰解释 Prefill 和 Decode 阶段的区别，以及为什么 Decode 阶段是 Memory-bound（访存受限）。
- [ ] 能不看参考资料手写出带 Causal Mask 的 Scaled Dot-Product Attention。
- [ ] 拥有一个自己手写并成功训练收敛的微型 GPT 仓库/脚本。
