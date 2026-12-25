# Phase 3 实战工作区：开源大模型微调、数据工程与评测

对应学习计划：[phases/phase3-sft-data-eval.md](../phases/phase3-sft-data-eval.md) ｜ 仓库规范：[AGENTS.md](../AGENTS.md)

> **本阶段核心目标**：用第一性原理吃透 **SFT + LoRA/QLoRA + 数据清洗 + 自动化评测 + vLLM 部署** 全链路，在公司 CPU 上完成原理验证与手写练习，回家用 **RTX 5060 Ti 16GB** 跑通真实 `Qwen2.5-3B / 7B` 微调，沉淀你的**简历核心项目 1**。

---

## 文件说明

| 文件 | 对应步骤 / 任务 | 运行 / 阅读方式 |
| :--- | :--- | :--- |
| `00_mental_model.md` | **Step 0**：Phase 3 第一性原理概念总骨架（零未定义术语，7 块积木完整因果链，内置每节闭环提示） | 先精读对应积木，再成对跑演示与练习 |
| `00_sft_lora_demo.py` | **Step 1（看演示 · Section 1～4）**：4 大核心原理可运行演示（零外部模型下载，纯 PyTorch/NumPy/标准库，支持 `--section 1..4` 与 `--cpu`） | `uv run python phase3/00_sft_lora_demo.py --section K` |
| `01_sft_exercises.py` | **Step 1（立刻练 · Section 1～4 共 5 题）**：与演示 1:1 配套的手写练习（Prompt Masking / `LoRALinear` / 数据清洗去重 + Replay 混比计算 / JSON 评测），支持 `--section 1..4` / `all` 与 `--cpu` 自动判题 | `uv run python phase3/01_sft_exercises.py --section K` |
| `02_qwen_lora_recipe.md` | **Step 2 & 3**：家里 RTX 5060 Ti 16GB (WSL2) 真实 `Qwen2.5-3B` LoRA / `7B` QLoRA 微调、Merge 与 vLLM 压测手册 | 回家按手册逐条执行 |

---

## 推荐渐进学习路线：学 1 节 → 练 1 节（1:1 闭环）

> **核心原则（杜绝“只看不练”）**：不要一次性把 4 个演示脚本全看完再回头写题！每读完 1 块概念积木，立刻按下方 **4 步对照表** 跑完对应 `--section K` 演示，马上在同一节内手写并跑通 `01_sft_exercises.py --section K` 自动判题，确认肌肉记忆过关后再进入下一节。

### Step 0：建立宏观因果骨架
先快速通读 [00_mental_model.md](00_mental_model.md) 的全局因果图（约 5 分钟），知道 7 块积木各自解决什么原始问题，然后配合下方 4 步对照表**逐节精读 + 逐节敲代码**：
- 为什么需要 SFT、ChatML 与 Prompt Masking（`-100`）？
- 为什么 LoRA 能把可训练参数压到 <5%、为什么 $B$ 必须全零初始化、为什么推理前可 Merge 做到零延迟？
- 为什么数据质量（去重、Replay 混比公式 $R = V \cdot \frac{r}{1-r}$、过滤）与防数据泄漏评测决定微调上限？
- 为什么 vLLM 的 `PagedAttention` 与 `Continuous Batching` 能大幅提升吞吐？

### Step 1：“学 1 节 → 练 1 节” 4 步对照表（CPU 秒跑）

> 下方命令在公司 Codespaces（纯 CPU）可加 `--cpu` 强制走 CPU；家里有独立显卡时可省略 `--cpu`（脚本自动识别 `cuda` / `cpu`）。

| 步骤 | 精读概念（`00_mental_model.md`） | ① 先跑原理演示（看懂输出） | ② 立刻手写判题（1:1 闭环） | 本节必会手写目标（`01_sft_exercises.py`） |
| :--- | :--- | :--- | :--- | :--- |
| **第 1 步<br>Section 1** | **积木 1**：SFT、ChatML 与 Prompt Masking（`-100`） | `uv run python phase3/00_sft_lora_demo.py --section 1 --cpu` | `uv run python phase3/01_sft_exercises.py --section 1 --cpu` | **练习 1** `build_prompt_masked_labels`：把 Prompt 位置置 `-100`，仅对 Assistant 回复（含结束符）算 Loss，避免模型浪费容量背诵用户提问 |
| **第 2 步<br>Section 2** | **积木 2～3**：LoRA 低秩旁路、`B=0` 初始化与 Merge | `uv run python phase3/00_sft_lora_demo.py --section 2 --cpu` | `uv run python phase3/01_sft_exercises.py --section 2 --cpu` | **练习 2** `LoRALinear`：冻结基座、$A$ 随机 / $B$ 全零初始化、`scaling = alpha / r`（调 `r` 时稳住更新量级）前向与幂等 `merge()`（重复调用也不叠加两遍） |
| **第 3 步<br>Section 3** | **积木 5**：数据清洗、3-gram Jaccard 模糊去重与 Replay 防遗忘 | `uv run python phase3/00_sft_lora_demo.py --section 3 --cpu` | `uv run python phase3/01_sft_exercises.py --section 3 --cpu` | **练习 3a** `clean_and_dedup_samples`：长度过滤 + 精确去重 + 3-gram Jaccard 模糊去重（切 3 字碎片算交集÷并集抓近似重复）<br>**练习 3b** `compute_replay_mix_count`：亲手实现 Replay 混比公式 $R = V \cdot \frac{r}{1-r}$ 并校验非法比例抛 `ValueError` |
| **第 4 步<br>Section 4** | **积木 6**：防数据泄漏评测、Exact Match 与 Bad Case 归因 | `uv run python phase3/00_sft_lora_demo.py --section 4 --cpu` | `uv run python phase3/01_sft_exercises.py --section 4 --cpu` | **练习 4** `evaluate_json_predictions`：计算 JSON 合法率、必填字段率、Exact Match（字典比对不受 key 顺序影响）与三关漏斗式 Bad Case 归因 |

4 步逐节打通后，运行一次**全量总验收**，确认输出 **`进度：5/5 已通过`**：
```bash
# 全量运行全部 4 节 / 5 道练习自动判题（默认 --section all）
uv run python phase3/01_sft_exercises.py

# 公司纯 CPU 环境或排障时可显式加 --cpu
uv run python phase3/01_sft_exercises.py --cpu
```

### Step 2：真机实战——RTX 5060 Ti 16GB 微调 Qwen2.5 + vLLM 部署
回家切到 WSL2 + RTX 5060 Ti 16GB，补读 [00_mental_model.md](00_mental_model.md) 的**积木 3、4、7**（QLoRA / Warmup & Cosine / vLLM），再严格按 [02_qwen_lora_recipe.md](02_qwen_lora_recipe.md) 执行：
1. 选定起步模型：优先 `Qwen2.5-3B-Instruct`（**BF16 LoRA**——保留 FP32 同等指数范围更防溢出，显存 ~10GB），跑通后再挑战 `Qwen2.5-7B-Instruct`（**4-bit QLoRA**——把冻结基座压进 4-bit 正态分桶，显存 ~11GB）；
2. 用 LLaMA-Factory 或 Unsloth 完成训练并观察 Loss / **Warmup**（冷启动慢热防踹飞）/ **Cosine**（后期平滑降速防谷底震荡）曲线；
3. 执行 Merge LoRA 导出独立权重（实现推理零额外延迟）；
4. 用 vLLM 拉起本地 OpenAI 兼容 API 服务，并跑通自动化评测与并发压测脚本。

### Step 3：消融实验与简历项目 1 沉淀
围绕你的业务选题（推荐：**自然语言 → Jetpack Compose UI / JSON Schema 生成**，天然结合你的 Android 背景且极易做确定性语法校验），至少跑完 2 组**消融实验**（控制变量法，每次只改一个因素：例如 Base 模型 vs 纯垂类微调 vs 垂类+15% 通用 Replay 微调），输出对比表格与 Bad Case 归因报告。

---

## 上班 / 下班双端分工速查

### 上班在公司（GitHub Codespaces · CPU）
适合做**不依赖大 GPU 的高价值工程工作**（按节闭环练手写、数据清洗、评测脚本）：
```bash
# 每天利用碎片时间攻克 1～2 个 Section，严格“演示 + 练习”成对过关：
uv run python phase3/00_sft_lora_demo.py --section 1 --cpu
uv run python phase3/01_sft_exercises.py --section 1 --cpu

# 全部 4 节通关后跑一次总验收（5/5）：
uv run python phase3/01_sft_exercises.py --cpu
# 随后编写/调试你的真实数据清洗脚本、合成数据过滤脚本、JSON 自动化评测脚本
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
- [ ] `phase3/01_sft_exercises.py` Section 1～4 全部 5 道手写练习通过（`5/5 已通过`），且能用大白话讲清 Prompt Masking、`B=0` 初始化、`merge()`、Replay 混比公式 $R = V \cdot \frac{r}{1-r}$ 与 `PagedAttention`。
- [ ] 独立构建并清洗一套 2,000～10,000 条高质量垂类 SFT 数据集 + 200 条**经模糊去重严格隔离**的测试集。
- [ ] 在 RTX 5060 Ti 16GB 上独立完成 `Qwen2.5-3B` (BF16 LoRA) 或 `Qwen2.5-7B` (4-bit QLoRA) 微调，并成功 **Merge LoRA** 后通过 **vLLM** 部署。
- [ ] 产出一份可复现的**消融实验对比表**（Base vs 纯垂类 SFT vs 垂类+Replay SFT，包含 JSON 合法率、字段完整率、Exact Match 与通用能力回归分）以及 **Bad Case 归因分析报告**。
