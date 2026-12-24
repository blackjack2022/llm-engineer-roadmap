# Phase 4 实战工作区：后训练对齐（DPO / GRPO）与分布式训练

对应学习计划：[phases/phase4-rl-alignment-distributed.md](../phases/phase4-rl-alignment-distributed.md) ｜ 教学规范：[AGENTS.md](../AGENTS.md)

> **本阶段核心问题**：
> 在 Phase 3（SFT 监督微调）里，模型学会了“照着标准答案抄作业”。但现实世界里，很多好坏没法靠唯一标准答案定义（比如“回答是否安全、有用、不啰嗦”），而数学/代码推理又需要模型自己摸索解题步骤。此外，一旦模型大到 7B、14B 甚至 70B，单张显卡根本塞不下。
> Phase 4 用**两根主线**打通现代大模型的最后两公里：
> - **主线 A（后训练对齐）**：从 RLHF（PPO）出发，掌握现代两大低成本主力算法 —— **DPO**（偏好对齐）与 **GRPO**（可验证推理强化学习）。
> - **主线 B（显存账本与分布式并行）**：能闭着眼手算 7B/14B 模型的每一字节显存去向，并搞懂 **Gradient Checkpointing**（梯度检查点：时间换显存）、**ZeRO-1/2/3 / FSDP**（把显存账本按卡数切分）、**TP**（张量并行：单机层内切矩阵）与 **PP**（流水线并行：跨机层间分摊）各自的适用边界。

---

## 文件说明

| 文件 | 对应步骤 / 任务 | 运行 / 阅读方式 |
| :--- | :--- | :--- |
| [00_mental_model.md](00_mental_model.md) | **Step 1**：Phase 4 第一性原理概念总骨架（零未定义术语，串起对齐与分布式两根主线） | 精读（推荐每次只啃 1 节，配合下方演示） |
| [00_alignment_and_memory_demo.py](00_alignment_and_memory_demo.py) | **Step 2**：4 大可运行直觉演示（DPO 数值、GRPO 与作弊、显存计算器、Checkpointing 实测） | `uv run python phase4/00_alignment_and_memory_demo.py` |
| [01_alignment_exercises.py](01_alignment_exercises.py) | **Step 3**：4 道核心算法与显存公式手写练习（带自动判题） | `uv run python phase4/01_alignment_exercises.py` |
| [02_dpo_grpo_zero_recipe.md](02_dpo_grpo_zero_recipe.md) | **Step 4 & 5**：家里 RTX 5060 Ti 16GB 跑 1.5B/3B DPO & GRPO + AutoDL 2 卡 DeepSpeed ZeRO 实战手册 | 下班 / 周末实操指南与 3 大破坏性实验 |

> **说明**：`00_alignment_and_memory_demo.py` 与 `01_alignment_exercises.py` **零外部大模型下载**，仅依赖 PyTorch / NumPy / Python 标准库，在公司 Codespaces 纯 CPU 上 3 秒内即可跑完。

---

## 推荐渐进学习路线（Step 0 → Step 5）

### Step 0：环境自检
确认当前机器（公司 Codespaces CPU 或家里 RTX 5060 Ti 16GB）Python 与 PyTorch 正常：
```bash
uv run python phase1/check_env.py
```

### Step 1：建立宏观骨架（先懂“为什么发明”，再看公式）
通读 [00_mental_model.md](00_mental_model.md)，按“发明四问”逐块吃透：
1. **主线 A（对齐）**：SFT 的天花板 → RLHF / PPO 为什么需要 4 个模型 → DPO 怎么干掉 Reward 和 Critic → GRPO 怎么靠“组内比高低”省掉 Critic 并涌现长思维链（CoT）。
2. **主线 B（显存与分布式）**：7B 模型 BF16+AdamW 的 **112GB 静态显存账本** → 动态激活值与 Gradient Checkpointing → ZeRO-1/2/3 与 FSDP → TP（单机 NVLink）vs PP（跨机流水线）。

### Step 2：运行 4 大直觉演示（用具体数字看懂机制）
每读完一节概念，立刻跑对应的 `--section` 观察真实数值变化：
```bash
# 分段运行（推荐：读一节、跑一节）
uv run python phase4/00_alignment_and_memory_demo.py --section 1   # DPO Loss 与 beta / 隐式奖励直觉
uv run python phase4/00_alignment_and_memory_demo.py --section 2   # GRPO 组内相对优势 + Reward Hacking 反例
uv run python phase4/00_alignment_and_memory_demo.py --section 3   # 1.5B/3B/7B/14B 显存精确计算器（标出 5060 Ti 16GB 边界）
uv run python phase4/00_alignment_and_memory_demo.py --section 4   # Gradient Checkpointing 输出一致性与耗时/显存权衡

# 一次性运行全部 4 个演示（可加 --cpu 强制在 CPU 上跑）
uv run python phase4/00_alignment_and_memory_demo.py --section all
```

### Step 3：闭卷手写 4 道核心练习
打开 [01_alignment_exercises.py](01_alignment_exercises.py)，依次补全以下 4 个函数，直到自动判题显示 `4/4 已通过`：
1. `compute_dpo_loss`：手写数值稳定的 DPO 损失函数。
2. `compute_grpo_group_advantages`：手写 GRPO 组内相对优势（含全组奖励相等时标准差为 0 的防 `NaN` 除零炸裂处理）。
3. `estimate_static_memory_gb`：手写 BF16 + FP32 主权重 + AdamW 在 ZeRO-0/1/2/3 下的单卡静态显存公式。
4. `math_verifiable_reward`：手写数学推理的可验证规则奖励（格式奖 + 数值正确奖，防空壳作弊）。

运行校验：
```bash
uv run python phase4/01_alignment_exercises.py
```

### Step 4：家里 RTX 5060 Ti 16GB 真实对齐训练（DPO + GRPO）
按照 [02_dpo_grpo_zero_recipe.md](02_dpo_grpo_zero_recipe.md) 的 Part 1 & Part 2：
1. 用 HuggingFace `TRL` 的 `DPOTrainer` + QLoRA（4-bit 量化基座 + LoRA 低秩微调），在 `Qwen2.5-1.5B-Instruct`（或 3B）上跑通一次偏好对齐，对比 SFT 与 DPO 后的回复风格。
2. 用 `TRL` 的 `GRPOTrainer` + GSM8K 数学数据集，在 `Qwen2.5-1.5B-Instruct` 上跑通一次可验证奖励强化学习，观察 Reward 曲线、KL 散度（衡量新模型偏离旧模型有多远）与平均回答长度（CoT）的变化。

### Step 5：按需周末租 AutoDL 2 卡实操 DeepSpeed ZeRO
按照 [02_dpo_grpo_zero_recipe.md](02_dpo_grpo_zero_recipe.md) 的 Part 3：
- 租用 2 张 24GB 显卡（如 2×RTX 4090，按小时计费，1～2 小时即可完成实验，花费约一杯奶茶钱）。
- 用同一份训练脚本分别切换 `ZeRO-0`、`ZeRO-2`、`ZeRO-3` 配置文件，对比 `nvidia-smi` 单卡显存实测值与 Step 3 手算公式的吻合度。

---

## 上班 / 下班双端分工速查

| 场景 | 硬件 | 推荐任务 | 命令 / 文件 |
| :--- | :--- | :--- | :--- |
| **上班（公司）** | GitHub Codespaces（CPU） | 精读概念骨架、跑 4 段数值演示、手算显存账本、完成 4 道手写练习 | `uv run python phase4/00_alignment_and_memory_demo.py --cpu`<br>`uv run python phase4/01_alignment_exercises.py` |
| **下班（家里）** | WSL2 + RTX 5060 Ti 16GB | 跑 GPU 版 Checkpointing 实测；按实战手册用 TRL 跑 1.5B/3B DPO & GRPO | `uv run python phase4/00_alignment_and_memory_demo.py --section 4`<br>参考 [02_dpo_grpo_zero_recipe.md](02_dpo_grpo_zero_recipe.md) |
| **周末（按需）** | AutoDL 2 卡 GPU | 实操 DeepSpeed ZeRO-2 / ZeRO-3，实测多卡显存分摊与通信开销 | 参考 [02_dpo_grpo_zero_recipe.md](02_dpo_grpo_zero_recipe.md) Part 3 |

---

## 3 个必做破坏性实验（Break-it Tests）

学完后不要只看“跑通了”，按 [02_dpo_grpo_zero_recipe.md](02_dpo_grpo_zero_recipe.md) Part 4 的步骤，**先预测后果，再故意改坏验证**：
1. **实验 A（极小 `beta` 触发 KL 漂移）**：把 DPO 的 `beta` 从 `0.1` 改成 `0.001`，预测模型脱离 Reference 约束后会发生什么（复读、乱码或胡言乱语），再实测观察。
2. **实验 B（开关 Gradient Checkpointing）**：在家里 5060 Ti 上对比 `gradient_checkpointing=True` vs `False` 的峰值显存（甚至故意触发 OOM 显存溢出）与每步训练耗时，亲眼验证“时间换显存”。
3. **实验 C（ZeRO-0 vs ZeRO-2 vs ZeRO-3 实测）**：在 2 卡环境用相同模型与 Batch Size 分别运行，记录单卡峰值显存与吞吐速度，验证“省下的每一 GB 显存都是靠增加通信换来的”。

---

## 验收标准（全部勾选即通过 Phase 4）

- [ ] **费曼口述（对齐篇）**：不看笔记，能用大白话讲清 SFT、PPO、DPO、GRPO 的区别，说清为什么 DPO 不用 Reward Model、为什么 GRPO 不用 Critic、`beta` 和 KL 惩罚在防什么、以及什么是 Reward Hacking（钻奖励漏洞刷分）。
- [ ] **费曼口述（显存与并行篇）**：面试白板级别当场手算出 7B 模型在 BF16 + FP32 主权重 + AdamW 下的 **112GB** 静态显存（14 + 14 + 28 + 56），并能立刻给出单卡 16GB（QLoRA + Checkpointing）与多卡（ZeRO-1/2/3、TP、PP）的降显存方案。
- [ ] **代码过关**：[01_alignment_exercises.py](01_alignment_exercises.py) 4 道题全部 `[PASS]`（`4/4 已通过`）。
- [ ] **真机实战**：在家里 5060 Ti 16GB 上至少完成 1 次真实 DPO 或 GRPO 训练，并留下 Loss / Reward / 生成长度对比记录；完成至少 2 个破坏性实验并记下观察结论。
