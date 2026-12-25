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
| [00_mental_model.md](00_mental_model.md) | **Step 1**：Phase 4 第一性原理概念总骨架（零未定义术语，串起对齐与分布式两根主线） | 精读（推荐按 1:1 节奏每次啃 1 节，配合下方演练闭环） |
| [00_alignment_and_memory_demo.py](00_alignment_and_memory_demo.py) | **Step 2 & 3（学）**：4 大可运行直觉演示（DPO 数值、GRPO 与作弊、显存计算器、Checkpointing 实测） | `uv run python phase4/00_alignment_and_memory_demo.py --section K` |
| [01_alignment_exercises.py](01_alignment_exercises.py) | **Step 2 & 3（练）**：1:1 对应 4 小节的 **5 道核心算法与显存手写练习**（支持 `--section 1~4` / `all` 与 `--cpu`） | `uv run python phase4/01_alignment_exercises.py --section K` |
| [02_dpo_grpo_zero_recipe.md](02_dpo_grpo_zero_recipe.md) | **Step 4 & 5**：家里 RTX 5060 Ti 16GB 跑 1.5B/3B DPO & GRPO + AutoDL 2 卡 DeepSpeed ZeRO 实战手册 | 下班 / 周末实操指南与 3 大破坏性实验 |

> **说明**：`00_alignment_and_memory_demo.py` 与 `01_alignment_exercises.py` **零外部大模型下载**，仅依赖 PyTorch / NumPy / Python 标准库，在公司 Codespaces 纯 CPU 上 3 秒内即可跑完（均可加 `--cpu` 强制 CPU 运行）。

---

## 推荐渐进学习路线（Step 0 → Step 5）

### Step 0：环境自检
确认当前机器（公司 Codespaces CPU 或家里 RTX 5060 Ti 16GB）Python 与 PyTorch 正常：
```bash
uv run python phase1/check_env.py
```

### Step 1：先立宏观骨架（再进入下方 4 步学练闭环）
按“发明四问”通读 [00_mental_model.md](00_mental_model.md) 的对应章节（不用一口气背完，推荐**读完一节概念 → 立刻做下面对应的一步学练闭环**）：
1. **主线 A（对齐）**：SFT 的天花板 → RLHF / PPO 为什么需要 4 个模型 → DPO 怎么干掉 Reward 和 Critic → GRPO 怎么靠“组内比高低”省掉 Critic 并涌现长思维链（CoT）。
2. **主线 B（显存与分布式）**：7B 模型 BF16+AdamW 的 **112GB 静态显存账本** → 动态激活值与 Gradient Checkpointing → ZeRO-1/2/3 与 FSDP → TP（单机 NVLink）vs PP（跨机流水线）。

### Step 2 & Step 3：“学 1 节 → 立刻练 1 节” 4 步 1:1 闭环对照表

严格遵循 **“看懂 1 节演示 → 立刻手写本节练习并通过自动判题”**，绝不光看不练！每个演示小节跑完都会在终端末尾自动打印本节校验命令：

| 步骤 | 配套概念（[00_mental_model.md](00_mental_model.md)） | ① 先跑直觉演示（学） | ② 立刻手写校验（练） | 本节手写目标函数 |
| :--- | :--- | :--- | :--- | :--- |
| **第 1 步：Section 1**<br>DPO 偏好对齐 | §1～§3（SFT 上限、PPO 四模型、KL 惩罚与 DPO `beta`） | `uv run python phase4/00_alignment_and_memory_demo.py --section 1` | `uv run python phase4/01_alignment_exercises.py --section 1` | `compute_dpo_loss` |
| **第 2 步：Section 2**<br>GRPO 与可验证规则奖励 | §4（RLVR 规则验证、GRPO 组内相对优势与 Reward Hacking） | `uv run python phase4/00_alignment_and_memory_demo.py --section 2` | `uv run python phase4/01_alignment_exercises.py --section 2` | `compute_grpo_group_advantages`<br>`math_verifiable_reward` |
| **第 3 步：Section 3**<br>显存账本与 ZeRO 切分 | §5 & §7（7B 模型 112GB 静态账本、ZeRO-1/2/3、TP vs PP） | `uv run python phase4/00_alignment_and_memory_demo.py --section 3` | `uv run python phase4/01_alignment_exercises.py --section 3` | `estimate_static_memory_gb` |
| **第 4 步：Section 4**<br>Gradient Checkpointing | §6（激活值 OOM 痛点与“时间换显存”重计算机制） | `uv run python phase4/00_alignment_and_memory_demo.py --section 4` | `uv run python phase4/01_alignment_exercises.py --section 4` | `forward_with_checkpointing` |

**5 道练习清单**（全部在 [01_alignment_exercises.py](01_alignment_exercises.py) 中按 Section 1～4 分组）：
1. **Section 1 — `compute_dpo_loss`**：手写数值稳定的 DPO 损失函数（用 `F.logsigmoid` 防止极端负值下 `log(0)` 炸出 `NaN`）。
2. **Section 2 — `compute_grpo_group_advantages`**：手写 GRPO 组内相对优势（含全组奖励相等时标准差为 0 的防 `NaN` 除零保护）。
3. **Section 2 — `math_verifiable_reward`**：手写数学推理的可验证规则奖励（格式奖 + 数值正确奖，堵死空壳与枚举作弊）。
4. **Section 3 — `estimate_static_memory_gb`**：手写 BF16 + FP32 主权重 + AdamW 在 ZeRO-0/1/2/3 下的单卡静态显存公式。
5. **Section 4 — `forward_with_checkpointing`**：手写逐块 Gradient Checkpointing 前向传播（用 `use_reentrant=False` 兼容冻结输入/LoRA，校验前向输出、参数梯度、输入梯度 100% 一致且真实触发激活重计算）。

**4 节逐一通关后，运行全量回归总验收**（目标：`5/5 已通过`）：
```bash
# 全量演示（可加 --cpu 强制在 CPU 上跑）
uv run python phase4/00_alignment_and_memory_demo.py --section all

# 全量判题总验收（默认 --section all；纯 CPU 环境可加 --cpu）
uv run python phase4/01_alignment_exercises.py --section all
uv run python phase4/01_alignment_exercises.py --section all --cpu
```

### Step 4：家里 RTX 5060 Ti 16GB 真实对齐训练（DPO + GRPO）
按照 [02_dpo_grpo_zero_recipe.md](02_dpo_grpo_zero_recipe.md) 的 Part 1 & Part 2：
1. 用 HuggingFace `TRL` 的 `DPOTrainer` + QLoRA（4-bit 量化基座 + LoRA 低秩微调），在 `Qwen2.5-1.5B-Instruct`（或 3B）上跑通一次偏好对齐，对比 SFT 与 DPO 后的回复风格。
2. 用 `TRL` 的 `GRPOTrainer` + GSM8K 数学数据集，在 `Qwen2.5-1.5B-Instruct` 上跑通一次可验证奖励强化学习，观察 Reward 曲线、KL 散度（衡量新模型偏离旧模型有多远）与平均回答长度（CoT）的变化。

### Step 5：按需周末租 AutoDL 2 卡实操 DeepSpeed ZeRO
按照 [02_dpo_grpo_zero_recipe.md](02_dpo_grpo_zero_recipe.md) 的 Part 3：
- 租用 2 张 24GB 显卡（如 2×RTX 4090，按小时计费，1～2 小时即可完成实验，花费约一杯奶茶钱）。
- 用同一份训练脚本分别切换 `ZeRO-0`、`ZeRO-2`、`ZeRO-3` 配置文件，对比 `nvidia-smi` 单卡显存实测值与 Section 3 手算公式的吻合度。

---

## 上班 / 下班双端分工速查

| 场景 | 硬件 | 推荐任务 | 命令 / 文件 |
| :--- | :--- | :--- | :--- |
| **上班（公司）** | GitHub Codespaces（CPU） | 按 1:1 对照表精读概念、逐节跑 `--section 1~4` 演示并立刻完成 5 道手写练习 | `uv run python phase4/00_alignment_and_memory_demo.py --section K --cpu`<br>`uv run python phase4/01_alignment_exercises.py --section K --cpu` |
| **下班（家里）** | WSL2 + RTX 5060 Ti 16GB | 跑 GPU 版 Section 4 Checkpointing 实测与校验；按实战手册用 TRL 跑 1.5B/3B DPO & GRPO | `uv run python phase4/00_alignment_and_memory_demo.py --section 4`<br>`uv run python phase4/01_alignment_exercises.py --section 4`<br>参考 [02_dpo_grpo_zero_recipe.md](02_dpo_grpo_zero_recipe.md) |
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
- [ ] **费曼口述（显存与并行篇）**：面试白板级别当场手算出 7B 模型在 BF16 + FP32 主权重 + AdamW 下的 **112GB** 静态显存（14 + 14 + 28 + 56），讲清 Gradient Checkpointing 为何必须写 `use_reentrant=False`，并能立刻给出单卡 16GB（QLoRA + Checkpointing）与多卡（ZeRO-1/2/3、TP、PP）的降显存方案。
- [ ] **代码过关**：[01_alignment_exercises.py](01_alignment_exercises.py) 4 个小节共 5 道题全部 `[PASS]`（`5/5 已通过`）。
- [ ] **真机实战**：在家里 5060 Ti 16GB 上至少完成 1 次真实 DPO 或 GRPO 训练，并留下 Loss / Reward / 生成长度对比记录；完成至少 2 个破坏性实验并记下观察结论。
