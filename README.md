# LLM 算法工程师学习计划（Android 开发转型版）

> **目标定位**：基于 Android 应用开发的工程背景，系统转型为 **大模型算法工程师**，并结合端侧优势打造 **端侧大模型（On-device LLM）** 差异化竞争力。  
> **预计周期**：4～6 个月（按每周投入 12～15 小时估算，可根据个人节奏调整）。

---

## 一、背景分析与转型策略

### 已有优势（可直接复用）
- **工程基本功**：Kotlin/Java 工程架构、大型源码阅读、Debug 与问题定位能力、Git 协作。
- **端侧敏感度**：对内存限制（OOM）、首帧/首字延迟（Latency）、功耗与多线程调度有直观理解。

### 核心补齐项
1. **语言与计算范式**：从面向对象/协程转向 Python + **PyTorch 张量（Tensor）向量化并行思维**。
2. **数学与算法直觉**：矩阵运算、链式法则、交叉熵/KL 散度、Loss 收敛与过拟合分析。
3. **实验驱动思维**：用**数据构造 -> 训练 -> 消融实验 -> 定量评测 -> Bad Case 分析**闭环迭代，而不是只调 API。

---

## 二、全局路线图总览

| 阶段 | 主题 | 预计周期 | 核心产出 / 里程碑 | 详细计划 |
| :--- | :--- | :--- | :--- | :--- |
| **Phase 1** | Python、核心数学与 PyTorch 基础 | 2～3 周 | 纯手写 PyTorch 训练循环完成文本/图像分类 | [phase1-python-pytorch-math.md](phases/phase1-python-pytorch-math.md) |
| **Phase 2** | 吃透 Transformer 与手写 GPT | 3～4 周 | 复现 nanoGPT 并完成 RoPE / GQA 结构改造 | [phase2-transformer-nanogpt.md](phases/phase2-transformer-nanogpt.md) |
| **Phase 3** | 开源大模型微调、数据工程与评测 | 4～6 周 | 完成 1 个垂直领域 LoRA 微调 + vLLM 部署 + 评测报告 | [phase3-sft-data-eval.md](phases/phase3-sft-data-eval.md) |
| **Phase 4** | 后训练对齐（DPO / GRPO）与分布式认知 | 4～6 周 | 跑通 DPO 或 GRPO 实验，掌握显存估算与 ZeRO | [phase4-rl-alignment-distributed.md](phases/phase4-rl-alignment-distributed.md) |
| **Phase 5** | 差异化专题：端侧大模型与 Android 部署 | 3～4 周 | 小模型微调/蒸馏 + INT4 量化 + Android 手机真机实测 | [phase5-ondevice-llm-android.md](phases/phase5-ondevice-llm-android.md) |

---

## 三、算力与学习节奏建议

- **算力策略（低成本）**：
  - **Phase 1～2**：本地电脑或 Google Colab 免费 T4 GPU 即可完成。
  - **Phase 3～5**：使用按量计费的云端 GPU（如 AutoDL / 阿里云 / 腾讯云的 RTX 4090 或 A100，通常几元/小时），跑实验时开机，写代码/看数据时关机。
- **每日/每周节奏建议**：
  - **工作日**：每天 1.5～2 小时（看原理/读代码/写数据处理脚本）。
  - **周末**：集中 4～6 小时跑训练实验、记录指标和复盘（记录在 [PROGRESS.md](PROGRESS.md)）。
- **学习铁律**：每个阶段必须有**可运行的代码**和**量化的实验对比结果**，不陷入只看不练的“论文收藏家”陷阱。

---

## 四、总进度追踪

- [ ] **Phase 1**：掌握 NumPy/PyTorch 张量操作，纯手写训练循环跑通基础任务
- [ ] **Phase 2**：手撕 Self-Attention / RoPE / KV Cache，跑通 nanoGPT 预训练
- [ ] **Phase 3**：完成开源模型（如 Qwen2.5-3B/7B）数据清洗、LoRA 微调、vLLM 部署与评测
- [ ] **Phase 4**：跑通 DPO 或 GRPO 对齐实验，掌握模型显存计算与 DeepSpeed ZeRO
- [ ] **Phase 5**：完成端侧量化（GGUF/INT4）并在 Android 真机跑通推理，输出性能评测报告

---

## 五、双端无缝开发环境与快速开始

- **公司电脑（Codespaces）+ 家里 Windows（WSL2 + RTX 5060 Ti 16GB）无缝衔接指南**：[docs/workflow-setup.md](docs/workflow-setup.md)
- **第一性原理 + 费曼学习法概念体系与验收规划**：[docs/feynman-study-plan.md](docs/feynman-study-plan.md)
- **Agent 教学与协作强制铁律**：[AGENTS.md](AGENTS.md)
- **费曼学习卡片目录与模板**：[notes/feynman/README.md](notes/feynman/README.md)
- **各阶段第一性原理教程与实战入口**：
  - [Phase 1：地基概念、PyTorch 基础与训练闭环](phase1/README.md)
  - [Phase 2：Transformer 拆解、现代 LLM 组件与手写 GPT](phase2/README.md)
  - [Phase 3：开源大模型 SFT / LoRA 微调、数据工程与 vLLM 评测](phase3/README.md)
  - [Phase 4：后训练对齐（DPO / GRPO）与显存 / 分布式训练](phase4/README.md)
  - [Phase 5：端侧大模型蒸馏、量化与 Android 真机部署](phase5/README.md)

