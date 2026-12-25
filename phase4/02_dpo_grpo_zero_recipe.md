# Phase 4 真机实战手册：RTX 5060 Ti 16GB（DPO / GRPO）与 AutoDL 2 卡 DeepSpeed ZeRO

> **前置条件**：请先在公司 Codespaces 上读完 [00_mental_model.md](00_mental_model.md)、按 1:1 节奏交替完成 [00_alignment_and_memory_demo.py](00_alignment_and_memory_demo.py) 与 [01_alignment_exercises.py](01_alignment_exercises.py) 的 4 个小节（全量 `5/5` 通过）。
> 本手册用于**下班在家里 RTX 5060 Ti 16GB（WSL2 Ubuntu 24.04）** 跑真实 1.5B/3B 对齐实验，以及**周末按需租用 AutoDL 2 卡**实操 DeepSpeed ZeRO-2/ZeRO-3。

---

## 环境准备（仅在家里 GPU 机器或 AutoDL 执行）

在家里 WSL2 环境中，除基础 PyTorch（`uv sync --extra cu128`）外，后训练对齐需要以下常用生态包（建议按需安装，不要装进公司 Codespaces CPU 环境）：

```bash
# 后训练对齐核心库：transformers + trl（HuggingFace 官方对齐库）+ peft（LoRA）+ bitsandbytes（4-bit QLoRA）+ datasets + accelerate
uv pip install "transformers>=4.49" "trl>=0.15" "peft>=0.14" "bitsandbytes>=0.45" "datasets>=3.2" "accelerate>=1.3"

# （仅 AutoDL 多卡 DeepSpeed 实验时安装）
uv pip install "deepspeed>=0.16"
```

---

## Part 1：家里 RTX 5060 Ti 16GB 跑真实 DPO（TRL `DPOTrainer`）

### 1.1 为什么 16GB 显存能稳跑 1.5B / 3B DPO？
回忆 `00_alignment_and_memory_demo.py --section 3` 的显存账本：
- 用 **QLoRA（4-bit NF4 基座）** 加载 `Qwen/Qwen2.5-1.5B-Instruct` 静态基座仅约 **1.1 GB**（3B 模型约 **2.1 GB**）。
- **TRL 省显存绝技**：当使用 LoRA（`peft_config`）运行 `DPOTrainer` 时，TRL **不需要在显存里加载第二个 Reference 模型**！算 Reference 的 `logp` 时，它会自动临时关闭（disable）LoRA 旁路，用同一个冻结基座直接前向算出来，瞬间省掉整整一个模型副本的显存！

### 1.2 可参考 DPO 训练脚本骨架（`train_dpo_local.py`）
以下配置专为 **16GB 显存** 调优（以开源偏好数据集 `trl-lib/ultrafeedback_binarized` 前 1000 条为例，约 10～15 分钟可见明显效果）：

```python
import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import DPOConfig, DPOTrainer

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"  # 显存充裕也可换成 Qwen/Qwen2.5-3B-Instruct

# 1. 4-bit QLoRA 量化配置（基座仅占 ~1.1GB / 2.1GB）
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",            # 神经网络权重多呈正态分布，NF4 按正态分布分桶比普通 int4 更保精度
    bnb_4bit_use_double_quant=True,       # 每组权重都要存一个缩放系数 scale；把 scale 再量化一次再省点显存
    bnb_4bit_compute_dtype=torch.bfloat16, # 计算矩阵乘法时临时解压回 BF16，吃满 Tensor Core 速度且防溢出
)

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=bnb_config,
    device_map="auto",
    torch_dtype=torch.bfloat16,
)
# 为什么必须关 use_cache？KV Cache 是为“推理逐字生成”缓存历史 K/V 的；
# 训练开启 Gradient Checkpointing 会丢弃中间激活值并重算，开着它既白占显存又会冲突报错！
model.config.use_cache = False

# 2. LoRA 配置（仅训练注意力与 MLP 投影层，不到 1% 参数）
peft_config = LoraConfig(
    r=16,            # 低秩旁路矩阵的“通道宽度”（越大表达力越强，但参数和显存略增）
    lora_alpha=32,   # 旁路输出的缩放倍数（工程经验常设为 2 * r）
    lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    bias="none",
    task_type="CAUSAL_LM",
)

# 3. 加载小型偏好数据集（含 chosen / rejected 列）
dataset = load_dataset("trl-lib/ultrafeedback_binarized", split="train[:1000]")

# 4. DPO 训练超参（16GB 安全配置）
training_args = DPOConfig(
    output_dir="outputs/qwen25-1.5b-dpo",
    beta=0.1,                         # 核心超参：KL 惩罚强度（破坏性实验 A 会改它！）
    per_device_train_batch_size=1,    # 单卡微批大小 = 1，压低激活值峰值
    gradient_accumulation_steps=8,    # 单卡塞不下大 batch，连跑 8 次微批累加梯度再更新，等效 Batch=8
    learning_rate=5e-5,               # DPO 学习率通常比 SFT 小 2~4 倍，防漂移
    num_train_epochs=1,
    bf16=True,
    gradient_checkpointing=True,      # 必开！用时间换显存（破坏性实验 B 会开关它！）
    max_length=1024,                  # 控制序列长度，防激活值 OOM
    max_prompt_length=512,
    logging_steps=10,
    save_strategy="epoch",
    report_to="none",                 # 如需看板可改为 "swanlab"
)

trainer = DPOTrainer(
    model=model,
    ref_model=None,                   # 配合 peft_config 时设为 None，TRL 自动复用冻结基座当 Reference！
    args=training_args,
    train_dataset=dataset,
    processing_class=tokenizer,
    peft_config=peft_config,
)

trainer.train()
trainer.save_model("outputs/qwen25-1.5b-dpo-final")
```

### 1.3 DPO 训练时重点盯哪 4 个指标？
- `rewards/chosen`：好回答的隐式奖励（应逐步上升）。
- `rewards/rejected`：差回答的隐式奖励（应逐步下降）。
- `rewards/margins`：`chosen - rejected`（应稳定为正且逐步拉大）。
- `rewards/accuracies`：当前 batch 里 `chosen > rejected` 的比例（应从 ~0.5 爬升到 0.75~0.90）。

---

## Part 2：家里 RTX 5060 Ti 16GB 跑真实 GRPO + GSM8K（TRL `GRPOTrainer`）

### 2.1 16GB 显存跑 GRPO 的核心难点与破解
GRPO 是在线采样（Rollout）训练：每道题要生成一组 `G` 个回答（`num_generations`），生成阶段和反向阶段都需要显存。在 16GB 上稳跑的秘诀是：
1. 首选 **1.5B 模型**（`Qwen/Qwen2.5-1.5B-Instruct`）+ LoRA/QLoRA；
2. 组大小设为 `num_generations=4`（不要一上来设 8 或 16）；
3. 限制最大生成长度 `max_completion_length=384` 或 `512`；
4. 开启 `bf16=True` + `gradient_checkpointing=True` + `per_device_train_batch_size=1` + `gradient_accumulation_steps=8`。

### 2.2 可参考 GRPO 训练脚本骨架（`train_grpo_gsm8k.py`）
直接复用你在 [01_alignment_exercises.py](01_alignment_exercises.py) 里手写过的严谨规则奖励思想：

```python
import re
import torch
from datasets import load_dataset
from peft import LoraConfig
from trl import GRPOConfig, GRPOTrainer

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"

SYSTEM_PROMPT = (
    "请先在 <think>...</think> 标签内一步步写出详细推导与验算过程，"
    "最后在 <answer>...</answer> 标签内仅输出最终数字答案。"
)


def extract_gsm8k_answer(text: str) -> str:
    """GSM8K 标准答案格式为 `... #### 42`，提取 #### 后的最终数字。"""
    return text.split("####")[-1].strip().replace(",", "")


def prepare_gsm8k(split: str = "train[:500]"):
    ds = load_dataset("openai/gsm8k", "main", split=split)

    def _format(example):
        return {
            "prompt": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": example["question"]},
            ],
            "ground_truth": extract_gsm8k_answer(example["answer"]),
        }

    return ds.map(_format)


# --- 可验证规则奖励函数 1：格式奖 (+0.5，防空壳作弊) ---
def format_reward_func(completions, **kwargs) -> list[float]:
    pattern = re.compile(r"^\s*<think>(.*?)</think>\s*<answer>(.*?)</answer>\s*$", re.DOTALL)
    rewards = []
    for comp in completions:
        text = comp[0]["content"] if isinstance(comp, list) else str(comp)
        m = pattern.match(text)
        rewards.append(0.5 if (m and len(m.group(1).strip()) > 0) else 0.0)
    return rewards


# --- 可验证规则奖励函数 2：数学正确奖 (+1.0) ---
def accuracy_reward_func(completions, ground_truth, **kwargs) -> list[float]:
    pattern = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
    rewards = []
    for comp, gt in zip(completions, ground_truth):
        text = comp[0]["content"] if isinstance(comp, list) else str(comp)
        m = pattern.search(text)
        if not m:
            rewards.append(0.0)
            continue
        pred = m.group(1).strip().replace(",", "")
        try:
            rewards.append(1.0 if abs(float(pred) - float(gt)) < 1e-6 else 0.0)
        except ValueError:
            rewards.append(1.0 if pred == gt else 0.0)
    return rewards


dataset = prepare_gsm8k("train[:500]")

peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    task_type="CAUSAL_LM",
)

training_args = GRPOConfig(
    output_dir="outputs/qwen25-1.5b-grpo-gsm8k",
    learning_rate=1e-5,
    beta=0.04,                        # GRPO 中的 KL 惩罚系数
    num_generations=4,                # 每道题采样一组 G=4 个回答（16GB 显存友好）
    max_prompt_length=256,
    max_completion_length=384,        # 足够模型写出清晰 CoT，同时不爆显存
    per_device_train_batch_size=4,    # 注意：TRL 要求 batch_size 能被 num_generations 整除（4 = 1 题 × 4 采样）
    gradient_accumulation_steps=4,
    num_train_epochs=1,
    bf16=True,
    gradient_checkpointing=True,
    logging_steps=5,
    report_to="none",
)

trainer = GRPOTrainer(
    model=MODEL_ID,
    reward_funcs=[format_reward_func, accuracy_reward_func],
    args=training_args,
    train_dataset=dataset,
    peft_config=peft_config,
)

trainer.train()
```

### 2.3 GRPO 训练时重点观察 3 条曲线
1. `reward` / `rewards/accuracy_reward_func`：是否稳步上升？
2. `completion_length`（平均生成长度）：观察是否出现经典的“先短后长”——模型逐渐学会在 `<think>` 里多写推导和验算步骤（CoT 涌现）！
3. `kl`（KL 散度）：如果飙升到 `> 0.5` 且生成内容开始胡言乱语，立刻调大 `beta` 或调小 `learning_rate`。

---

## Part 3：AutoDL 2 卡 DeepSpeed ZeRO-2 / ZeRO-3 实战配置

> **省钱建议**：周末在 AutoDL 租 2 张 RTX 4090（2×24GB，约 ¥4～6/小时），先在家里写好脚本并跑通 1 步冒烟，上云后只做 1 小时对比实验即可关机释放，总成本不到一杯奶茶钱。

### 3.0 看 JSON 前先懂：这 6 个 DeepSpeed 旋钮是为了解决什么痛点？

| 配置项 | 原始痛点（没有它会怎样？） | 一句话本质（核心解法） |
| :--- | :--- | :--- |
| `reduce_scatter` | 普通 `all-reduce` 会让每张卡都存下完整的总梯度，ZeRO-2 省不了显存。 | 求和后**顺便按卡切分**（每张卡只留自己那 1/N 梯度，配合 [00_mental_model.md](00_mental_model.md) §7.1）。 |
| `allgather_partitions` | 每张卡用自己的 1/N 优化器更新完自己那 1/N 参数后，别人手里还是旧权重。 | 用 `all-gather` 把各卡更新好的碎片**拼回完整权重**供下一步前向使用。 |
| `overlap_comm` | 等整张显卡算完再傻等网卡传数据，GPU 算力和网络带宽一半时间在干瞪眼。 | **计算与通信流水线重叠**：反向算第 `k` 层梯度时，后台同时把第 `k+1` 层的梯度传出去。 |
| `*_bucket_size` (`2e8`) | 几百个小张量各发一次网络包，协议握手开销爆炸。 | **攒够一桶再发**（像外卖打包顺路送），`2e8` 个元素攒成大包一口气走完带宽。 |
| `contiguous_gradients` | 碎小梯度散落在显存各处，既容易产生内存碎片，又没法直接发大包通信。 | 提前开一块**连续显存缓冲区**把梯度整齐排好队（减少碎片 + 加速通信）。 |
| `stage3_prefetch_*` / `persistence_*` / `gather_16bit_*` | ZeRO-3 算到哪层才临时拉取哪层权重，容易让 GPU 停下来等网络；存模型时权重碎在多卡上。 | **`prefetch` 提前预取**下一层参数隐藏等待；**`persistence` 常驻小参数**（如 LayerNorm）省得反复拉；**`gather_16bit`** 保存 checkpoint 时把碎片拼回完整 `bf16` 权重文件。 |

### 3.1 `ds_config_zero2.json`（2～8 卡全参训练性价比之王）
切分 **梯度（2B）+ 优化器状态（12B）**，通信量几乎与普通 DP 相同：

```json
{
  "bf16": {
    "enabled": true
  },
  "zero_optimization": {
    "stage": 2,
    "allgather_partitions": true,
    "allgather_bucket_size": 2e8,
    "overlap_comm": true,
    "reduce_scatter": true,
    "reduce_bucket_size": 2e8,
    "contiguous_gradients": true
  },
  "gradient_accumulation_steps": "auto",
  "gradient_clipping": 1.0,
  "train_batch_size": "auto",
  "train_micro_batch_size_per_gpu": "auto"
}
```

### 3.2 `ds_config_zero3.json`（全切分：参数 + 梯度 + 优化器状态）
把 **BF16 参数（2B）** 也按卡数切分，单卡静态显存直降到 `16P / N`，代价是通信量增加约 1.5×：

```json
{
  "bf16": {
    "enabled": true
  },
  "zero_optimization": {
    "stage": 3,
    "overlap_comm": true,
    "contiguous_gradients": true,
    "sub_group_size": 1e9,
    "reduce_bucket_size": "auto",
    "stage3_prefetch_bucket_size": "auto",
    "stage3_param_persistence_threshold": "auto",
    "stage3_max_live_parameters": 1e9,
    "stage3_max_reuse_distance": 1e9,
    "stage3_gather_16bit_weights_on_model_save": true
  },
  "gradient_accumulation_steps": "auto",
  "gradient_clipping": 1.0,
  "train_batch_size": "auto",
  "train_micro_batch_size_per_gpu": "auto"
}
```

### 3.3 2 卡启动命令（以全参微调 `Qwen2.5-1.5B` 为例）
结合 HuggingFace `Trainer` / `DPOTrainer` 时，只需传入 `--deepspeed ds_config_zero2.json`（或在 `TrainingArguments` 中设置 `deepspeed="ds_config_zero2.json"`），并用 `deepspeed` 启动。
**为什么不能直接用 `python train.py`？** 因为多卡训练需要启动器一次性拉起 2 个独立进程，并自动注入 `RANK` / `LOCAL_RANK` / `MASTER_ADDR` 等环境变量，让两张显卡“找到彼此”建立通信组。

```bash
# 方式 1：使用 DeepSpeed 启动器（2 张卡）
deepspeed --num_gpus=2 train_full_sft_or_dpo.py --deepspeed ds_config_zero2.json

# 方式 2：切换成 ZeRO-3 对比单卡显存下降幅度
deepspeed --num_gpus=2 train_full_sft_or_dpo.py --deepspeed ds_config_zero3.json
```

另开一个终端实时盯显存变化：
```bash
watch -n 1 nvidia-smi
```

---

## Part 4：3 个必做破坏性实验（Break-it Tests）

**费曼学习法铁律**：运行前先在纸上写下你的**预测结果**，再亲手把配置改坏，对照真实日志验证！

### 破坏性实验 A：极小 `beta` 触发 KL 漂移（家里 5060 Ti 即可做）
- **操作**：在 Part 1 的 DPO 脚本中，把 `beta=0.1` 改成 `beta=0.001`（并将学习率略调大到 `2e-4`），跑 100 步后让模型回答 3 个日常问题。
- **先预测**：刹车力度几乎归零后，模型的输出风格、流畅度和 `rewards/margins` 会发生什么变化？
- **预期现象**：Loss 可能依然看起来在降，但模型严重偏离 Reference 分布，开始出现**复读机（同一句话循环）、中英文乱码、答非所问**——这就是失去 KL 约束后的“模型崩坏（Model Collapse）”。

### 破坏性实验 B：开关 Gradient Checkpointing 实测显存与耗时（家里 5060 Ti 即可做）
- **操作**：在 Part 1 的 DPO 脚本（或直接跑 `uv run python phase4/00_alignment_and_memory_demo.py --section 4`）中，分别设置 `gradient_checkpointing=True` 与 `gradient_checkpointing=False`，保持 `batch_size` 和 `max_length=1024` 完全不变。
- **先预测**：关闭 Checkpointing 后，显存会涨多少？每步耗时（`sec/it`）会变快还是变慢？
- **预期现象**：关闭后单步速度会快 **20%～30%**，但峰值显存暴涨数 GB，甚至在 `max_length=1024` 时直接触发 `torch.OutOfMemoryError: CUDA out of memory`——亲眼印证“时间换显存”的工程权衡。

### 破坏性实验 C：ZeRO-0 vs ZeRO-2 vs ZeRO-3 单卡显存实测（AutoDL 2 卡）
- **操作**：在 2×24GB GPU 上对 `Qwen2.5-1.5B` 做全参 BF16+AdamW 训练，分别运行：
  1. `ZeRO-0`（普通 DDP，不用 DeepSpeed 切分）
  2. `ZeRO-2`（`ds_config_zero2.json`）
  3. `ZeRO-3`（`ds_config_zero3.json`）
- **先手算预测**（用你的 `estimate_static_memory_gb(1.5, stage, 2)`）：
  - `ZeRO-0`：静态 `24.0 GB/卡` → 加上激活值后在 24GB 卡上**直接 OOM**！
  - `ZeRO-2`：静态 `13.5 GB/卡` → **稳稳跑通**，且吞吐速度接近 DDP。
  - `ZeRO-3`：静态 `12.0 GB/卡` → 显存进一步下降约 1.5GB，但每步耗时因额外参数拉取通信而略微变慢。
- **验收记录**：把 `nvidia-smi` 看到的真实单卡显存峰值填进自己的学习笔记，对比理论静态显存与真实总显存的差值（差值部分就是 CUDA 上下文 + Activation 动态显存！）。
