# Phase 3 实战工作区：开源大模型微调、数据工程与评测

对应学习计划：[phases/phase3-sft-data-eval.md](../phases/phase3-sft-data-eval.md) ｜ 仓库规范：[AGENTS.md](../AGENTS.md)

> **本阶段核心目标**：用第一性原理吃透 **SFT + LoRA/QLoRA + 数据清洗 + 自动化评测 + vLLM 部署** 全链路，在公司 CPU 上完成原理验证与手写练习，回家用 **RTX 5060 Ti 16GB** 跑通真实 `Qwen2.5-3B / 7B` 微调，沉淀你的**简历核心项目 1**。

---

## 文件说明

| 文件 | 对应步骤 / 任务 | 运行 / 阅读方式 |
| :--- | :--- | :--- |
| `00_mental_model.md` | **Step 0**：Phase 3 第一性原理概念总骨架（零未定义术语，7 块积木完整因果链） | 先精读，边读边跑演示脚本 |
| `00_sft_lora_demo.py` | **Step 1 & 2**：4 大核心原理可运行演示（零外部模型下载，纯 PyTorch/NumPy/标准库，支持 `--section 1..4`） | `uv run python phase3/00_sft_lora_demo.py` |
| `01_sft_exercises.py` | **Step 3**：4 道渐进手写练习（Prompt Masking / 手写 `LoRALinear` / 数据清洗去重 / JSON 评测，带自动判题） | `uv run python phase3/01_sft_exercises.py` |
| `02_qwen_lora_recipe.md` | **Step 4 & 5**：家里 RTX 5060 Ti 16GB (WSL2) 真实 `Qwen2.5-3B` LoRA / `7B` QLoRA 微调、Merge 与 vLLM 压测手册 | 回家按手册逐条执行 |

---

## 推荐渐进学习路线（Step 0 → Step 5）

### Step 0：建立宏观因果骨架
精读 [00_mental_model.md](00_mental_model.md)，把 7 块积木串成一条线：
- 为什么需要 SFT、ChatML 与 Prompt Masking（`-100`）？
- 为什么 LoRA 能把可训练参数压到 <5%、为什么 $B$ 必须全零初始化、为什么推理前可 Merge 做到零延迟？
- 为什么数据质量（去重、Replay、过滤）与防数据泄漏评测决定微调上限？
- 为什么 vLLM 的 `PagedAttention` 与 `Continuous Batching` 能大幅提升吞吐？

### Step 1：Prompt Masking 与 LoRA 原理实测（CPU 秒跑）
在公司 Codespaces（或家里任意终端）分段运行前 2 个演示，亲眼验证梯度屏蔽与权重合并：
```bash
# Section 1：ChatML 格式拼接 + Prompt Masking (-100) 逐 Token Loss 对比
uv run python phase3/00_sft_lora_demo.py --section 1 --cpu

# Section 2：手写 LoRALinear（验证 B=0 零步恒等性、参数占比 <5%、训练后 Merge 前后输出 100% 一致）
uv run python phase3/00_sft_lora_demo.py --section 2 --cpu
```

### Step 2：数据工程清洗与结构化评测流水线实测（CPU 秒跑）
运行后 2 个演示，体验工业级清洗过滤与 Jetpack Compose JSON 自动化评测：
```bash
# Section 3：乱码/截断过滤 + 精确去重 + 3-gram Jaccard 模糊去重（切 3 字碎片算交集÷并集抓近似重复）+ 垂类/通用 Replay 混比
uv run python phase3/00_sft_lora_demo.py --section 3 --cpu

# Section 4：自然语言 -> Jetpack Compose JSON 评测（合法率 / 必填字段率 / Exact Match / Bad Case 归因）
uv run python phase3/00_sft_lora_demo.py --section 4 --cpu

# 或一次性全量运行 4 个模块
uv run python phase3/00_sft_lora_demo.py
```

### Step 3：4 道核心手写练习验收
打开 [01_sft_exercises.py](01_sft_exercises.py)，亲手补全 4 个核心模块，直到自动判题输出 `4/4 已通过`：
1. `build_prompt_masked_labels`：构造仅对 Assistant 回复算 Loss 的 `labels`（Prompt 置 `-100`，避免浪费容量背诵用户提问）；
2. `LoRALinear`：实现冻结基座、$A$ 随机 / $B$ 全零初始化、`scaling = alpha / r`（调 `r` 时稳住更新量级）前向与幂等 `merge()`（调用多次也不重复叠加）；
3. `clean_and_dedup_samples`：实现长度过滤、精确去重与 3-gram Jaccard 模糊去重；
4. `evaluate_json_predictions`：实现 JSON 合法率、必填字段率、Exact Match 与漏斗式 Bad Case 归因（语法错/缺字段/值错各开各的药方）。

```bash
uv run python phase3/01_sft_exercises.py
```

### Step 4：真机实战——RTX 5060 Ti 16GB 微调 Qwen2.5 + vLLM 部署
回家切到 WSL2 + RTX 5060 Ti 16GB，严格按 [02_qwen_lora_recipe.md](02_qwen_lora_recipe.md) 执行：
1. 选定起步模型：优先 `Qwen2.5-3B-Instruct`（**BF16 LoRA**——保留 FP32 同等指数范围更防溢出，显存 ~10GB），跑通后再挑战 `Qwen2.5-7B-Instruct`（**4-bit QLoRA**——把冻结基座压进 4-bit 正态分桶，显存 ~11GB）；
2. 用 LLaMA-Factory 或 Unsloth 完成训练并观察 Loss / **Warmup**（冷启动慢热防踹飞）/ **Cosine**（后期平滑降速防谷底震荡）曲线；
3. 执行 Merge LoRA 导出独立权重（实现推理零额外延迟）；
4. 用 vLLM 拉起本地 OpenAI 兼容 API 服务，并跑通自动化评测与并发压测脚本。

### Step 5：消融实验与简历项目 1 沉淀
围绕你的业务选题（推荐：**自然语言 → Jetpack Compose UI / JSON Schema 生成**，天然结合你的 Android 背景且极易做确定性语法校验），至少跑完 2 组**消融实验**（控制变量法，每次只改一个因素：例如 Base 模型 vs 纯垂类微调 vs 垂类+15% 通用 Replay 微调），输出对比表格与 Bad Case 归因报告。

---

## 上班 / 下班双端分工速查

### 上班在公司（GitHub Codespaces · CPU）
适合做**不依赖大 GPU 的高价值工程工作**（原理理解、数据工程、评测脚本）：
```bash
uv run python phase3/00_sft_lora_demo.py --section 1 --cpu
uv run python phase3/01_sft_exercises.py
# 编写/调试你的真实数据清洗脚本、合成数据过滤脚本、JSON 自动化评测脚本
```

### 下班在家里（WSL2 · RTX 5060 Ti 16GB）
适合做**重算力训练、权重合并与 vLLM 推理压测**：
```bash
git pull
# 按 phase3/02_qwen_lora_recipe.md 执行：
# 1. LLaMA-Factory / Unsloth 启动 Qwen2.5-3B LoRA 或 7B QLoRA 训练
# 2. Merge LoRA 导出合并后权重
# 3. vLLM 启动本地 OpenAI 兼容服务并运行评测 + 压测脚本
```

---

## 破坏性实验清单（Break-it Tests · 费曼验收）

先在脑中**预测会发生什么**，再故意改坏代码/配置验证：

| 实验编号 | 环境 | 破坏操作 | 观察目标与核心直觉 |
| :--- | :--- | :--- | :--- |
| **实验 A** | CPU 演示脚本 | 在 `00_sft_lora_demo.py --section 1` 对比中观察**不置 `-100`** 的后果 | Prompt 部分产生非零 Loss，模型被迫浪费容量去背诵 User 提问 |
| **实验 B** | CPU 演示脚本 / 真机 | 把 LoRA 的 `lora_B` 改为**随机正态初始化**而非全零 | 第 0 步前向输出立刻偏离原模型；真机训练 Step 0 初始 Loss 飙升 |
| **实验 C** | 真机 5060 Ti | **纯垂类数据微调** vs **混入 15% 通用 Replay** | 纯垂类组在通用闲聊/推理题上出现明显**灾难性遗忘**，混入 Replay 后显著缓解 |
| **实验 D** | 真机 5060 Ti | **数据泄漏实验**：故意把 30 条测试集混进训练集 | 泄漏测试集指标虚高（如 98%+），但换一组未见过的新测试集立刻打回原形 |

---

## 简历项目 1 验收标准（Checklist）

完成以下全部勾选，才算真正拿下 Phase 3：
- [ ] `phase3/01_sft_exercises.py` 全部 4 道手写练习通过（`4/4 已通过`），且能用大白话讲清 Prompt Masking、`B=0` 初始化、`merge()` 与 `PagedAttention`。
- [ ] 独立构建并清洗一套 2,000～10,000 条高质量垂类 SFT 数据集 + 200 条**经模糊去重严格隔离**的测试集。
- [ ] 在 RTX 5060 Ti 16GB 上独立完成 `Qwen2.5-3B` (BF16 LoRA) 或 `Qwen2.5-7B` (4-bit QLoRA) 微调，并成功 **Merge LoRA** 后通过 **vLLM** 部署。
- [ ] 产出一份可复现的**消融实验对比表**（Base vs 纯垂类 SFT vs 垂类+Replay SFT，包含 JSON 合法率、字段完整率、Exact Match 与通用能力回归分）以及 **Bad Case 归因分析报告**。
