# Phase 2 实战工作区：吃透 Transformer 与手写 GPT

对应学习计划：[phases/phase2-transformer-nanogpt.md](../phases/phase2-transformer-nanogpt.md) ｜ 学习方法：[docs/feynman-study-plan.md](../docs/feynman-study-plan.md)

> **本阶段核心目标**：把现代大语言模型（GPT / Llama 3 / Qwen / DeepSeek）的每一块积木彻底拆开，用大白话和具体数字搞懂“为什么发明它”：
> - **GQA（分组查询注意力）**：多组问题共享少量历史笔记，省显存；
> - **RoPE（旋转位置编码）**：用平面旋转角度记相对距离，长文本更好泛化；
> - **RMSNorm（均方根归一化）**：省去减均值，快速把数值幅度拉回稳定区间；
> - **SwiGLU（门控前馈网络）**：双支路乘法阀门，动态过滤特征与噪声；
> - **KV Cache（键值缓存）**：缓存已算过的历史键值，避免生成每个新字时全量重算。
> 最终亲手写出包含以上全部零件的微型 GPT，并从零训练到收敛。

---

## 文件说明

| 文件 | 对应步骤 / 任务 | 运行 / 阅读方式 |
| :--- | :--- | :--- |
| `00_mental_model.md` | **Step 1**：Phase 2 第一性原理概念总骨架（10 站完整因果链） | 先精读，边读边用小数字手算 |
| `00_components_demo.py` | **Step 2 & 3（学 1 节）**：5 大核心组件分段可运行演示（BPE 字节对分词 / 自注意力 / RoPE+RMSNorm+SwiGLU / GQA+KV Cache / 下一个词预测误差 Loss） | `uv run python phase2/00_components_demo.py --section 1`（1~5 或 `all`） |
| `01_attention_exercises.py` | **Step 2 & 3（练 1 节）**：与演示 1:1 对齐的 5 小节、7 道渐进手写算子练习（覆盖全部 `--section 1..5`，支持单节校验与全量总验收） | `uv run python phase2/01_attention_exercises.py --section 1`（1~5 或 `all`） |
| `02_mini_gpt.py` | **Step 4 & 5**：完整微型 GPT 预训练与文本采样脚本（支持 `classic` vs `modern` 架构一键消融——像控制变量法一样只换架构零件看效果差距） | 见下方 CPU / GPU 与破坏性实验命令 |

> 所有脚本均**零外部下载**（仅依赖 Python 标准库 + PyTorch + NumPy），自动适配公司 Codespaces CPU 与家里 WSL2 RTX 5060 Ti GPU。

---

## 推荐渐进学习路线（Step 0 → Step 5）

### Step 0：环境自检
复用 Phase 1 的环境检查脚本，确认当前设备（Codespaces CPU 或家里 RTX 5060 Ti `sm_120` CUDA）正常：
```bash
uv run python phase1/check_env.py
```

### Step 1：吃透第一性原理概念总骨架
先不要急着敲代码。按顺序精读 [00_mental_model.md](00_mental_model.md)，沿着这条因果链把 10 块积木一块一块串起来：

```text
Mean Pooling / RNN 死穴
  → Self-Attention (Q/K/V)
  → 为什么要除以 sqrt(d_k)
  → Causal Mask（因果掩码）
  → Multi-Head Attention (MHA)
  → KV Cache 与显存爆炸 → MQA / GQA
  → 绝对位置编码 → RoPE（旋转位置编码）
  → Residual + Pre-Norm/RMSNorm + SwiGLU
  → BPE 分词器
  → Prefill (Compute-bound) vs Decode (Memory-bound) + Perplexity
```

### Step 2 & 3：“学 1 节 → 练 1 节” 5 步 1:1 闭环（演示 + 手写算子）
不要一次性跑完 5 个演示再回头背代码！严格按下面这张 **5 步 1:1 对照表** 推进：每看完 1 节演示（亲眼看到张量 Shape、方差、显存与 Loss 变化），**立刻打开 [01_attention_exercises.py](01_attention_exercises.py) 补全本节对应的函数 `TODO` 并跑单节校验**，通过后再进下一节（全 5 节共 7 道题）：

| 步骤 / 小节 | 对应概念站（`00_mental_model.md`） | 1. 先跑组件演示（学 1 节） | 2. 立刻手写函数（`01_attention_exercises.py`） | 3. 单节自动校验（练 1 节） |
| :--- | :--- | :--- | :--- | :--- |
| **第 1 步 · Section 1**<br>BPE 分词 | 第 9 站 | `uv run python phase2/00_components_demo.py --section 1` | `bpe_count_and_merge_once` | `uv run python phase2/01_attention_exercises.py --section 1` |
| **第 2 步 · Section 2**<br>Scaled Dot-Product Attention | 第 1～4 站 | `uv run python phase2/00_components_demo.py --section 2` | `scaled_dot_product_attention` | `uv run python phase2/01_attention_exercises.py --section 2` |
| **第 3 步 · Section 3**<br>现代核心积木 | 第 7～8 站 | `uv run python phase2/00_components_demo.py --section 3` | `rms_norm`<br>`apply_rope`<br>`swiglu_ffn` | `uv run python phase2/01_attention_exercises.py --section 3` |
| **第 4 步 · Section 4**<br>GQA + KV Cache | 第 5～6 站 | `uv run python phase2/00_components_demo.py --section 4` | `gqa_attention_with_kv_cache` | `uv run python phase2/01_attention_exercises.py --section 4` |
| **第 5 步 · Section 5**<br>Next-Token 错位 Loss | 第 4 & 10 站 | `uv run python phase2/00_components_demo.py --section 5` | `compute_next_token_loss` | `uv run python phase2/01_attention_exercises.py --section 5` |

全部 5 个小节逐一通关后，再跑一次全量总验收（目标达成 `总进度：7/7 已通过`，加 `--cpu` 可强制在 CPU 运行）：
```bash
# 全量演示回顾
uv run python phase2/00_components_demo.py --section all

# 全量 7 道题总验收（默认等价于 --section all）
uv run python phase2/01_attention_exercises.py --section all
```

### Step 4：从零预训练微型 GPT 与架构消融
先在公司 CPU 上用 `--fast-dev-run` 几秒跑通整条流水线，回家再在 RTX 5060 Ti 上做 `classic`（2017 原始 Transformer 风格）vs `modern`（Llama 3 / Qwen 风格）的同条件对比：
```bash
# 公司 Codespaces CPU 快速冒烟（约几秒完成 20 步）
uv run python phase2/02_mini_gpt.py --arch modern --fast-dev-run

# 家里 GPU 完整消融对比（固定相同随机种子与步数）
uv run python phase2/02_mini_gpt.py --arch classic --max-steps 600 --seed 42
uv run python phase2/02_mini_gpt.py --arch modern  --max-steps 600 --seed 42
```

### Step 5：破坏性实验（Break-it Tests）与费曼验收
先在脑子里预测“改坏后会发生什么”，再动手运行验证：

1. **实验 A（关闭因果掩码：信息泄漏）**：
   - 运行 `uv run python phase2/02_mini_gpt.py --arch modern --max-steps 200 --no-causal-mask`
   - **预测与观察**：训练时模型直接“偷看”了未来答案，**Loss（预测误差分数，越小代表猜得越准）** 会离奇地暴跌到接近 `0`，但真到逐字自回归生成文本时（没有未来可看）却胡言乱语。
2. **实验 B（去掉 $\sqrt{d_k}$ 缩放：Softmax 饱和坍缩）**：
   - 其中 $d_k$ 是单个注意力头里查询/键向量的维度。查看 `00_components_demo.py --section 2` 中大维度（`d_k=512`）缩放前后的对比，或尝试在自己的 `01_attention_exercises.py` 里临时删掉 `/ math.sqrt(d_k)`，观察注意力权重退化成极端 `0 / 1` 尖峰（导致梯度断流、学不动）。
3. **实验 C（温度 `temperature` 极端值对比）**：
   - **`temperature`（采样温度）** 是把原始打分除掉的一个正数旋钮：温度越小，最高分优势被急剧放大（分布变尖锐）；温度越大，高低分差距被抹平（分布变平坦）。
   - 对比 `--temperature 0.0`（贪心解码，永远选最高分，确定性高但容易死循环重复）、`--temperature 0.8`（平衡流畅与多样性）与 `--temperature 2.5`（分布被抹平，胡言乱语）：
     ```bash
     uv run python phase2/02_mini_gpt.py --arch modern --max-steps 300 --temperature 0.0
     uv run python phase2/02_mini_gpt.py --arch modern --max-steps 300 --temperature 0.8
     uv run python phase2/02_mini_gpt.py --arch modern --max-steps 300 --temperature 2.5
     ```
4. **实验 D（KV Cache 缓存了错误维度或忘拼历史）**：
   - 在 `01_attention_exercises.py` 的 Section 4（`gqa_attention_with_kv_cache`）中，张量形状是 `(B, H, T, D)`（批次, 头数, 序列长度/时间, 单头维度），**下标 `2` 才是时间维 `T`**。如果不把 `past_k / past_v` 沿 `dim=2` 拼接，新旧 token 的历史就会错位或丢失；如果错把扩展后的 `H_q`（查询头数）而不是压缩后的 `H_kv`（键值头数）存进 `present_kv`，GQA 省显存的设计就会彻底白费——单元测试会立即抓出数值偏差或显存冗余。

---

## 上班 / 下班日常运行速查

### 上班在公司（GitHub Codespaces · CPU）
```bash
uv run python phase1/check_env.py
# 学 1 节 → 练 1 节（按需同步切换 --section 1~5）
uv run python phase2/00_components_demo.py --section 1 --cpu
uv run python phase2/01_attention_exercises.py --section 1 --cpu
uv run python phase2/02_mini_gpt.py --arch classic --fast-dev-run --cpu
uv run python phase2/02_mini_gpt.py --arch modern  --fast-dev-run --cpu
```

### 下班在家里（WSL2 · RTX 5060 Ti 16GB）
```bash
git pull
uv run python phase1/check_env.py
uv run python phase2/00_components_demo.py --section all
uv run python phase2/01_attention_exercises.py --section all
# 架构消融对比（内置语料）
uv run python phase2/02_mini_gpt.py --arch classic --max-steps 600 --seed 42
uv run python phase2/02_mini_gpt.py --arch modern  --max-steps 600 --seed 42
# 也支持加载你自己的外部文本文件（如微型中文小说或 Shakespeare 文本）
uv run python phase2/02_mini_gpt.py --arch modern --text-file data/my_corpus.txt --max-steps 1000
```

---

## Phase 2 费曼验收标准

全部打勾即可进入 Phase 3：
- [ ] **费曼口述 1**：不用公式，用大白话讲清 Q / K / V 分别是什么、为什么要除以 $\sqrt{d_k}$、以及为什么必须加下三角 Causal Mask。
- [ ] **费曼口述 2**：能给后端/Android 同事讲明白 **Prefill** 和 **Decode** 的本质区别、为什么 Decode 是 **Memory-bound（访存受限）**，以及 **GQA** 如何帮长上下文省下 KV Cache 显存。
- [ ] **费曼口述 3**：能解释为什么现代 LLM 放弃绝对位置编码改用 **RoPE**、放弃 LayerNorm 改用 **RMSNorm**、并用 **SwiGLU** 替代普通激活层。
- [ ] **代码实操 1**：不查资料完成 [01_attention_exercises.py](01_attention_exercises.py) 全部 5 个小节、7 道题（运行 `--section all` 达成 `总进度：7/7 已通过`）。
- [ ] **代码实操 2**：在 [02_mini_gpt.py](02_mini_gpt.py) 中成功训练收敛 `classic` 与 `modern` 两种微型 GPT，并记录相同步数下的 `val_loss`（`val_` = validation 验证集，没参与背题的“模拟考卷”误差分数）、困惑度（Perplexity，平均在几个候选词之间犹豫）与吞吐速度（`tok/s`，每秒处理多少个词元/token）。
