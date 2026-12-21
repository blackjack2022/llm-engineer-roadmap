# Phase 4：后训练对齐（DPO / GRPO）与分布式训练（4～6 周）

> **阶段目标**：掌握现代大模型能力跃升的关键阶段——后训练对齐与强化学习（RL），并具备多卡显存估算与分布式训练基础。

---

## 学习内容拆解

### 第 1～2 周：偏好对齐算法（RLHF -> DPO）
- **RLHF（PPO）全流程**：SFT 模型 -> Reward Model 训练 -> PPO 四模型（Actor, Critic, Reference, Reward）协同与 KL 惩罚项作用。
- **DPO（Direct Preference Optimization）**：
  - 理解 DPO 如何跳过显式的 Reward Model，直接通过 Chosen / Rejected 成对偏好数据优化策略模型。
  - 关键超参 `beta` 的物理意义（控制偏离 Reference 模型的程度）。
- **实战**：使用 HuggingFace `TRL`（`DPOTrainer`）或 `LLaMA-Factory`，在偏好数据集上跑通一次 DPO 训练，对比 SFT 与 DPO 后的回复风格与拒答/遵循能力。

### 第 3～4 周：推理模型与可验证奖励强化学习（RLVR / GRPO）
- 理解 DeepSeek-R1 等推理模型的核心范式：**GRPO（Group Relative Policy Optimization）** 为什么能去掉 Critic 模型大幅省显存？
- **Reward 设计与防 Reward Hacking**：
  - 基于规则/沙盒的准确度奖励（Format Reward + Accuracy Reward）。
  - 观察训练过程中 Reward 曲线、KL 散度、平均生成长度的变化。
- **实战**：使用 `TRL`（`GRPOTrainer`）、`OpenRLHF` 或 `veRL`，在开源数学/逻辑小数据集（如 GSM8K）上用 1.5B/3B 模型跑通一次 GRPO 实验，观察模型是否自发出现更长推理链（CoT）。

### 第 5～6 周：显存估算与分布式训练基础
1. **手算显存公式（面试高频）**：
   - 混合精度（BF16 + FP32 主权重 + AdamW 优化器）训练一个 7B 模型：参数（14GB）+ 梯度（14GB）+ 优化器状态（84GB）+ Activation（随 Batch Size 和 Seq Len 变化）。
   - 理解 **Gradient Checkpointing（激活重计算）** 如何用计算时间换显存。
2. **分布式并行策略**：
   - **DP（数据并行）与 ZeRO-1 / ZeRO-2 / ZeRO-3 / FSDP**：分别切分了什么？通信量如何变化？
   - **TP（张量并行）与 PP（流水线并行）**：为什么 TP 通常限制在单机 8 卡 NVLink 内，而 PP 用于跨机？
3. **实战**：在多卡环境（如 2～4 张租用 GPU）下，用 **DeepSpeed ZeRO-2 / ZeRO-3** 配置跑通一次训练脚本，观察多卡显存分摊效果。

---

## 验收标准
- [ ] 能清晰对比 SFT、DPO、PPO、GRPO 四种训练范式的损失函数直觉、数据需求与显存开销差异。
- [ ] 能当场手算给定参数量模型在 FP16/BF16 + AdamW 下的静态显存占用，并给出降显存方案。
- [ ] 至少有 1 次 DPO 或 GRPO 的实际训练日志与效果对比记录。
