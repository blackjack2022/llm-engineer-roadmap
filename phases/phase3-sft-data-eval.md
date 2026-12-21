# Phase 3：开源大模型微调、数据工程与评测（4～6 周）

> **阶段目标**：掌握工业界标准的开源大模型微调（SFT）、数据清洗与自动化评测全流程，做出第一个可写进简历的完整项目。

---

## 学习内容拆解

### 第 1 周：HuggingFace 生态与推理部署
- 核心库：`transformers`（`AutoModelForCausalLM`、`AutoTokenizer`、`GenerationConfig`）、`datasets`、`accelerate`、`peft`。
- 理解 Chat Template（如 ChatML 格式 `<|im_start|>user...`）以及 `labels` 中只计算 Assistant 回复部分 Loss（Prompt Masking）的原理。
- 推理部署实战：使用 **vLLM** 或 **SGLang** 拉起一个本地 OpenAI 兼容接口服务，理解 Continuous Batching 与 PagedAttention 的作用。

### 第 2 周：SFT 与参数高效微调（LoRA / QLoRA）
- 全量微调（Full Fine-tuning）vs **LoRA（Low-Rank Adaptation）** vs **QLoRA**。
- 关键超参调优直觉：
  - `lora_r`（秩）、`lora_alpha`（缩放系数）、`target_modules`（通常覆盖所有 Linear 层效果更好）
  - 学习率（LoRA 通常比全量微调大 1 个数量级，如 `1e-4` vs `1e-5`）、Warmup、Cosine Decay。
- 框架上手：熟练使用 **LLaMA-Factory** 或 **Unsloth**（显存占用更低、单卡速度更快）。

### 第 3～4 周：数据工程（决定微调效果的核心）
- **数据清洗**：去重（精确去重 + MinHash 模糊去重）、去除低质量/乱码/截断样本、长度分布统计。
- **数据配比与防遗忘**：为什么垂直领域微调需要混入一定比例的通用指令数据（Replay）来防止“灾难性遗忘”？
- **合成数据（Synthetic Data）**：学会调用强模型 API 构造高质量指令微调数据，并用规则/模型进行质量过滤（Rejection Sampling）。

### 第 5～6 周：评测体系与 Bad Case 分析
- 使用 `evalscope` 或 `lm-evaluation-harness` 跑通用基准测试（如 MMLU、CMMLU、IFEval）。
- 针对自建业务任务设计**客观评测指标**（如 JSON 解析成功率、Exact Match、LLM-as-a-Judge 打分）。
- **消融实验（Ablation Study）**：固定评测集，对比 Base 模型 vs 不同数据量/不同配比/不同 LoRA 超参微调后的指标变化。

---

## 本阶段必做实战项目（简历核心项目 1）

**推荐选题**（结合你的工程/安卓背景，更容易做出深度）：
- *选题 A*：自然语言 -> 严格格式化的 **Jetpack Compose UI 代码 / JSON Schema 生成**微调（易做自动化语法校验评测）。
- *选题 B*：垂直领域知识问答 / 客服意图识别与函数调用（Function Calling）微调。

**完整闭环步骤**：
1. 选定基座模型（如 **Qwen2.5-3B / 7B-Instruct**）。
2. 构造/清洗 2,000～10,000 条高质量训练数据 + 200 条严格隔离的测试集（防止数据泄漏）。
3. 用 LLaMA-Factory / Unsloth 做 LoRA 微调，至少做 2 组对比实验（例如：纯垂类数据 vs 垂类+通用数据混比）。
4. 用 vLLM 部署微调前后的模型，跑通自动化评测脚本，整理出对比表格和 Bad Case 归因报告。

---

## 验收标准
- [ ] 独立完成至少一次开源模型的 LoRA 微调并成功合并权重（Merge LoRA）通过 vLLM 部署。
- [ ] 有一份包含**数据清洗脚本、训练配置、消融实验对比表、Bad Case 分析**的完整项目沉淀。
