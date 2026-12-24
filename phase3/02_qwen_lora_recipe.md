# Phase 3 真机实战手册：RTX 5060 Ti 16GB 微调 Qwen2.5 与 vLLM 部署

> **适用环境**：家里 Windows **WSL2 Ubuntu 24.04 + NVIDIA RTX 5060 Ti 16GB（Blackwell 架构 `sm_120`，CUDA 12.8）**。  
> **前置要求**：请先在公司或本地完成 `phase3/00_mental_model.md`、`00_sft_lora_demo.py` 与 `01_sft_exercises.py`，再开始真机微调。
> **严禁提交大文件**：下载的模型权重、LoRA Checkpoint、导出的 `*.safetensors` 与大数据集一律放在仓库外（如 `~/llm_workspace/`）或被 `.gitignore` 忽略的本地目录，**绝对不要 `git add`**。

---

## 1. 16GB 显存账本与方案选型

在 16GB 单卡上微调开源大模型，**最怕盲目拉大 `batch_size` 和 `cutoff_len` 导致 OOM（显存溢出）**。下面两套配置已为 RTX 5060 Ti 16GB 留出安全余量：

| 方案 | 基座模型 | 精度与方法 | 静态权重显存 | 峰值训练显存（`cutoff_len=1024`, 开 Gradient Checkpointing） | 推荐场景 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **方案 A（新手首选）** | `Qwen/Qwen2.5-3B-Instruct` | **BF16 LoRA** | ~6.2 GB | **~10.5 ～ 12.0 GB** | 速度快、无量化损失、适合快速跑通全流程与多组消融实验 |
| **方案 B（进阶主力）** | `Qwen/Qwen2.5-7B-Instruct` | **4-bit NF4 QLoRA** | ~4.6 GB | **~11.5 ～ 13.5 GB** | 指令遵循和复杂 JSON/Compose 代码生成上限更高 |

> **显存安全红线（16GB 铁律）**：
> - `per_device_train_batch_size` 保持 `1` 或 `2`，用 `gradient_accumulation_steps` 凑大等效 Batch Size（例如 `2 × 8 = 16`）：单次塞太大立刻 OOM，太小又导致每步梯度噪声剧烈，靠多次前向+反向累加梯度再统一更新即可兼得；
> - 务必开启 **Gradient Checkpointing（梯度检查点）**：默认训练时 PyTorch 会把**每一层**前向算出的中间激活值全留在显存里等反向传播用，序列稍长就爆显存；开启后前向时丢掉它们、反向需要时临时重算，用约 20%～30% 的额外耗时换取激活值显存骤降 60%+；
> - `cutoff_len`（单条样本最大 Token 数）起步设 `1024`：因为自注意力矩阵开销随长度 $L$ **平方级增长 $O(L^2)$**，偶尔混进几条超长样本就可能直接 OOM（JSON/组件生成任务 `1024` 绰绰有余），确需长上下文再试 `2048`；
> - **为什么选 `BF16` / `4-bit NF4`？**：普通 `FP16` 指数范围窄（最大约 65504）容易溢出变 `NaN`，**`BF16` 保留 `FP32` 同等指数范围**更防崩；`7B` 基座即使 `BF16` 也要 ~14GB，所以用 **`4-bit NF4`（按正态分布非均匀分桶）+ 双重量化（连缩放常数也压成 8-bit）** 压到 ~4.6GB，才腾得出训练活动空间。

---

## 2. 独立虚拟环境安装（LLaMA-Factory / Unsloth）

为了不污染学习仓库的轻量 `pyproject.toml`，建议在仓库外建一个独立的训练工作目录 `~/llm_workspace`：

```bash
mkdir -p ~/llm_workspace && cd ~/llm_workspace

# 1. 创建独立 Python 3.12 环境并安装支持 RTX 5060 Ti (sm_120) 的 PyTorch cu128
uv venv .venv-sft --python 3.12
source .venv-sft/bin/activate
uv pip install --index-url https://download.pytorch.org/whl/cu128 torch torchvision torchaudio

# 2. 路线一：安装 LLaMA-Factory（最推荐：YAML 配置清晰、自带 Merge 与 WebUI）
git clone --depth 1 https://github.com/hiyouga/LLaMA-Factory.git
cd LLaMA-Factory
uv pip install -e ".[torch,metrics,bitsandbytes]"

# 3. 路线二（可选）：安装 Unsloth（单卡训练速度更快、显存更省）
# uv pip install unsloth

# 4. 安装推理部署引擎 vLLM（建议单独建 .venv-vllm 避免依赖冲突）
# uv venv ~/llm_workspace/.venv-vllm --python 3.12
# source ~/llm_workspace/.venv-vllm/bin/activate
# uv pip install vllm openai
```

> **国内下载加速提示**：若直连 HuggingFace 较慢，可导出镜像环境变量或使用 ModelScope：
> ```bash
> export HF_ENDPOINT=https://hf-mirror.com
> ```

---

## 3. 准备垂类 SFT 数据集（以 Jetpack Compose JSON 为例）

在 `LLaMA-Factory/data/` 下放入经你清洗、去重并按 **85% 垂类 + 15% 通用 Replay** 混比后的训练集 `compose_sft_train.json`（Alpaca 格式，天然支持自动拼装 ChatML 模板与 Prompt Masking）：

```json
[
  {
    "instruction": "根据需求生成严格的 Jetpack Compose 组件 JSON，不要输出多余解释。",
    "input": "生成一个文案为“立即下单”的禁用主按钮，内边距 16dp。",
    "output": "{\"component\": \"Button\", \"text\": \"立即下单\", \"enabled\": false, \"modifier\": {\"padding_dp\": 16}}"
  },
  {
    "instruction": "用一句话解释 Kotlin 中 data class 的核心作用。",
    "input": "",
    "output": "data class 会自动为类生成 equals、hashCode、toString、copy 和解构声明等样板代码，专为承载不可变数据状态而设计。"
  }
]
```

然后在 `LLaMA-Factory/data/dataset_info.json` 中注册该数据集：

```json
"compose_sft_train": {
  "file_name": "compose_sft_train.json",
  "columns": {
    "prompt": "instruction",
    "query": "input",
    "response": "output"
  }
}
```

---

## 4. 训练配置模板与核心超参拆解

### 4.1 方案 A：`Qwen2.5-3B-Instruct`（BF16 LoRA）YAML 模板

保存为 `~/llm_workspace/configs/qwen2.5_3b_lora_sft.yaml`：

```yaml
### 模型与方法
model_name_or_path: Qwen/Qwen2.5-3B-Instruct
stage: sft
do_train: true
finetuning_type: lora
lora_rank: 16
lora_alpha: 32
lora_dropout: 0.05                # 训练时随机屏蔽 5% 旁路输入，防止小数据集死记硬背（过拟合）
lora_target: all                  # 覆盖 Attention + MLP 全部线性层（只挂 q_proj/v_proj 省不了多少显存，但表达力差一截）

### 数据集与对话模板
dataset: compose_sft_train
template: qwen                    # 自动应用 Qwen ChatML 格式 (<|im_start|>...)
cutoff_len: 1024
mask_history: false               # 是否屏蔽多轮对话里的“历史”Assistant 回复；false 表示全部 Assistant 轮次都算分（User/System 仍自动置 -100）
overwrite_cache: true
preprocessing_num_workers: 4

### 输出与日志
output_dir: ~/llm_workspace/saves/qwen2.5-3b/lora/compose_v1
logging_steps: 10
save_steps: 100
plot_loss: true
overwrite_output_dir: true

### 16GB 显存安全训练超参
per_device_train_batch_size: 2
gradient_accumulation_steps: 8    # 等效全局 Batch Size = 2 * 8 = 16
learning_rate: 1.0e-4             # LoRA 黄金起步学习率（比全量微调大 1 个数量级）
num_train_epochs: 3.0
lr_scheduler_type: cosine         # 余弦退火：后期平滑降到接近 0，避免在谷底来回震荡
warmup_ratio: 0.05                # 前 5% 步数线性预热，防止冷启动大梯度把旁路一脚踹飞
bf16: true                        # 保留 FP32 同等指数范围，比 FP16 更防溢出变 NaN
gradient_checkpointing: true      # 必开！丢弃中间激活值、反向时重算，大幅压显存
```

启动训练：
```bash
llamafactory-cli train ~/llm_workspace/configs/qwen2.5_3b_lora_sft.yaml
```

### 4.2 方案 B：`Qwen2.5-7B-Instruct`（4-bit NF4 QLoRA）YAML 模板

保存为 `~/llm_workspace/configs/qwen2.5_7b_qlora_sft.yaml`（相比 3B 方案，关键变化是加入 4-bit NF4 量化与 `batch_size: 1`）：

```yaml
### 模型与 4-bit QLoRA 量化
model_name_or_path: Qwen/Qwen2.5-7B-Instruct
quantization_bit: 4               # 启用 4-bit NF4 量化（正态分桶 + 双重量化，7B 权重从 ~14GB 压到 ~4.6GB）
quantization_method: bitsandbytes # 负责 4-bit 压缩存储与前向按需反量化的底层 CUDA 库
stage: sft
do_train: true
finetuning_type: lora
lora_rank: 16
lora_alpha: 32
lora_dropout: 0.05
lora_target: all

### 数据集与模板
dataset: compose_sft_train
template: qwen
cutoff_len: 1024
overwrite_cache: true
preprocessing_num_workers: 4

### 输出
output_dir: ~/llm_workspace/saves/qwen2.5-7b/qlora/compose_v1
logging_steps: 10
save_steps: 100
plot_loss: true
overwrite_output_dir: true

### 16GB 显存安全训练超参
per_device_train_batch_size: 1
gradient_accumulation_steps: 16   # 等效全局 Batch Size = 1 * 16 = 16
learning_rate: 1.0e-4
num_train_epochs: 3.0
lr_scheduler_type: cosine
warmup_ratio: 0.05
bf16: true
gradient_checkpointing: true
```

启动训练：
```bash
llamafactory-cli train ~/llm_workspace/configs/qwen2.5_7b_qlora_sft.yaml
```

### 4.3 核心超参直觉速查
1. **`learning_rate: 1.0e-4`**：LoRA 只训练不到 1% 的旁路权重，太小（如 `1e-5`）收敛过慢，太大（如 `1e-3`）容易训崩。
2. **`warmup_ratio: 0.05` + `cosine`**：没有预热，刚起步时梯度噪声大，满额学习率容易把参数踹飞；没有退火，后期接近谷底时学习率太大，Loss 会来回震荡沉不下去。组合起来就是“前 5% 线性爬坡到 `1e-4`，随后沿余弦曲线平滑降到 `0`”。
3. **`gradient_accumulation_steps`（梯度累积）**：16GB 显存一次只能塞进 `batch_size=2`，但每步只看 2 条样本梯度噪声太大。设 `gradient_accumulation_steps=8` 后，框架会连续做 8 次前向+反向把梯度累加起来，再统一调用一次 `optimizer.step()`，在**几乎不增加显存**的前提下等价于 `batch_size=16`。
4. **`lora_target: all`（覆盖 Attention + MLP 全部线性层）**：Attention 决定“看上下文里的哪些词”，MLP 负责“加工特征与记忆格式/知识”；实测只挂 `q_proj`/`v_proj` 几乎省不了多少显存，却会明显削弱 JSON Schema 等复杂指令的遵循能力。
5. **`lora_dropout: 0.05`**：微调数据集往往只有几千条，模型容易死记硬背；训练时随机把旁路 5% 的激活置零，逼模型学泛化规律。

### 4.4 附：Unsloth 极简 Python 脚本对照（可选路线）

如果你更喜欢纯 Python 代码掌控训练循环，可以用 Unsloth（底层原理与上面完全一致）：

```python
from datasets import load_dataset
from trl import SFTConfig, SFTTrainer
from unsloth import FastLanguageModel

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="Qwen/Qwen2.5-7B-Instruct",
    max_seq_length=1024,
    load_in_4bit=True,  # 4-bit NF4 QLoRA
)
model = FastLanguageModel.get_peft_model(
    model,
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_dropout=0,
    use_gradient_checkpointing="unsloth",
)

# 训练完成后直接合并并导出为标准 HuggingFace 权重：
# model.save_pretrained_merged("outputs/qwen2.5-7b-compose-merged", tokenizer, save_method="merged_16bit")
```

---

## 5. 合并权重（Merge LoRA）

训练产物只是一个几十 MB 的 Adapter 补丁目录。上线部署前，利用 $W_{\text{merged}} = W + \frac{\alpha}{r} B A$ 将补丁合并回基座模型，实现**推理零额外延迟**。

保存 `~/llm_workspace/configs/qwen2.5_3b_merge.yaml`：

```yaml
model_name_or_path: Qwen/Qwen2.5-3B-Instruct
adapter_name_or_path: ~/llm_workspace/saves/qwen2.5-3b/lora/compose_v1
template: qwen
finetuning_type: lora

export_dir: ~/llm_workspace/exports/qwen2.5-3b-compose-merged
export_size: 4                    # 按每片 4GB 切分权重文件，避免单文件过大撑爆加载时的内存/IO 峰值
export_device: cpu                # 合并时走 CPU 内存，稳妥不抢显存
export_legacy_format: false
```

执行合并命令：
```bash
llamafactory-cli export ~/llm_workspace/configs/qwen2.5_3b_merge.yaml
```

> **QLoRA 合并提示**：若你是用 4-bit QLoRA 训的 7B，合并时请**加载原始 BF16 基座 + LoRA Adapter 在 CPU/GPU 上反量化合并**，不要直接把 LoRA 合进 4-bit 权重，否则会引入二次量化误差（`llamafactory-cli export` 只要不写 `quantization_bit: 4` 即自动按 BF16 基座无损合并）。

---

## 6. vLLM 本地部署 OpenAI 兼容 API 与压测脚本

### 6.1 启动 vLLM 服务（16GB 显存安全参数）

切到 `.venv-vllm` 环境，启动本地 OpenAI 兼容服务（默认端口 `8000`）：

```bash
source ~/llm_workspace/.venv-vllm/bin/activate

# 部署合并后的 Qwen2.5-3B（BF16 仅占 ~6.2GB，剩余显存全部留给 PagedAttention KV Cache，并发极高）
vllm serve ~/llm_workspace/exports/qwen2.5-3b-compose-merged \
  --served-model-name qwen2.5-compose \
  --dtype bfloat16 \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.85 \
  --port 8000
```

> **这两个参数为什么这么填？**
> - **`--gpu-memory-utilization 0.85`**：vLLM 启动时会按这个比例**一次性圈定显存池**给 PagedAttention KV Cache 用。填太低（如 `0.5`）白白浪费显存、并发上不去；填太高（如 `0.99`）不给 CUDA 上下文和瞬时峰值留余量，一跑并发就 OOM。
> - **`--max-model-len 4096`**：限制单个请求“输入 + 输出”的最大总长度，防止某一个超长请求直接把 KV Cache 池撑爆。
> - **如果部署的是 7B-BF16 模型**：7B BF16 权重占 ~14.2GB，在 16GB 显卡上留给 KV Cache 的空间很紧；建议将 `--max-model-len` 调小到 `2048`，或导出为 **AWQ/GPTQ（面向推理加速的 4-bit 离线量化格式，区别于训练时用的 NF4）** 后再交给 vLLM 部署。

### 6.2 Python 并发压测 + JSON 合法率自动评测脚本

将下方脚本保存为 `~/llm_workspace/bench_vllm.py` 并运行，同时测出 **Continuous Batching 下的吞吐量（tokens/s）** 与 **业务 JSON 合法率**：

```python
"""vLLM 本地服务并发压测 + JSON 合法率快速验证脚本。"""

import concurrent.futures
import json
import time
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY")

PROMPTS = [
    "生成一个文案为“提交订单”的可点击主按钮 JSON",
    "生成一个文案为“取消”的禁用次级按钮 JSON",
    "生成一个带“请输入手机号”占位符的单行输入框 JSON",
    "生成一个内边距 16dp 的垂直布局容器 JSON",
] * 8  # 32 个并发请求，触发 vLLM Continuous Batching


def call_once(prompt: str) -> tuple[bool, int, float]:
    t0 = time.perf_counter()
    resp = client.chat.completions.create(
        model="qwen2.5-compose",
        messages=[
            {"role": "system", "content": "你是一个严格输出 JSON 的 Jetpack Compose 助手，不要输出多余文字。"},
            {"role": "user", "content": prompt},
        ],
        temperature=0.0,  # 评测/生成结构化 JSON 时设为 0（贪心解码，永远选概率最高的词），确保结果可复现不乱飘
        max_tokens=128,
    )
    elapsed = time.perf_counter() - t0
    content = resp.choices[0].message.content or ""
    out_tokens = resp.usage.completion_tokens if resp.usage else 0
    try:
        parsed = json.loads(content)
        is_valid = isinstance(parsed, dict)
    except Exception:
        is_valid = False
    return is_valid, out_tokens, elapsed


def main() -> None:
    t_start = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(call_once, PROMPTS))
    total_wall = time.perf_counter() - t_start

    valid_cnt = sum(1 for ok, _, _ in results if ok)
    total_tokens = sum(tok for _, tok, _ in results)
    avg_lat = sum(lat for _, _, lat in results) / len(results)

    print(f"总请求数       : {len(results)} (并发=8)")
    print(f"JSON 合法率    : {valid_cnt}/{len(results)} ({valid_cnt / len(results) * 100:.1f}%)")
    print(f"单请求平均延迟 : {avg_lat:.2f} s")
    print(f"总耗时         : {total_wall:.2f} s")
    print(f"系统总吞吐量   : {total_tokens / total_wall:.1f} tokens/s")


if __name__ == "__main__":
    main()
```

---

## 7. 3 个必做破坏性实验（Break-it Tests）

做完正常微调后，强烈建议按下面 3 个实验亲手“搞破坏”一次——这些真实踩坑数据放进面试和简历里，含金量远超空谈概念：

### 破坏性实验 1：纯垂类数据 vs 混入 15% 通用 Replay（亲眼见证灾难性遗忘）
- **操作**：
  - 实验组 1：只用 100% Jetpack Compose JSON 垂类数据训练 3 个 Epoch。
  - 实验组 2：用 85% 垂类 + 15% 通用中英文对话/推理数据（Replay）训练同样步数。
- **验收对比**：准备 20 道通用问题（翻译、代码解释、简单数学推理）+ 200 道垂类 JSON 评测题。
- **预期现象**：实验组 1 在垂类 JSON 上分数很高，但回答通用问题时会出现“硬套 JSON 格式”、胡言乱语或推理能力骤降；实验组 2 在保住垂类指标的同时，通用能力几乎无损。

### 破坏性实验 2：数据泄漏虚高实验（为什么评测集必须模糊去重隔离）
- **操作**：故意把 30 条测试集样本（或只改了标点的近似样本）混入训练集再训一遍。
- **验收对比**：分别在“被污染的测试集”和“另外新写的 50 条完全未见过的测试题”上跑评测脚本。
- **预期现象**：被污染测试集的 Exact Match 飙升到 95%+，让你误以为模型已经神功大成；但一换新题立刻跌回真实水平。**铁律：先划分、再做模糊去重，确认训练集与测试集 Jaccard 相似度全部 `< 0.7`。**

### 破坏性实验 3：破坏 `B=0` 初始化（验证 LoRA 启动稳定性）
- **操作**：在自定义 PyTorch / PEFT 脚本里，把 LoRA 层的 `lora_B` 从全零初始化临时改成 `nn.init.normal_(lora_B, std=0.1)`，然后跑前 20 步训练。
- **预期现象**：对比正常 `B=0` 初始化的训练日志——正常组的 Step 0 Loss 等于原基座模型的 Loss（平滑起步）；破坏组的 Step 0 Loss 会瞬间飙升数倍（相当于先往基座大脑里注入随机噪声，再费力把噪声擦掉）。
