# Phase 1 实战工作区

对应学习计划：[phases/phase1-python-pytorch-math.md](../phases/phase1-python-pytorch-math.md) ｜ 学习方法：[docs/feynman-study-plan.md](../docs/feynman-study-plan.md)

## 文件说明

| 文件 | 对应步骤 / 任务 | 运行 / 阅读方式 |
| :--- | :--- | :--- |
| `check_env.py` | **Step 0**：环境与 GPU（含 RTX 5060 Ti `sm_120`）冒烟校验 | `uv run python phase1/check_env.py` |
| `00_pytorch_basics.md` | **Step 1**：PyTorch 核心 API 第一性原理入门教程（5 大模块） | 配合下方演示脚本边读边跑 |
| `00_pytorch_basics_demo.py` | **Step 1**：教程配套可运行演示（打印 Tensor 值与 `.shape`，支持 `--section 1..5`） | `uv run python phase1/00_pytorch_basics_demo.py` |
| `01_tensor_exercises.py` | **Step 2**：手写 Batch 矩阵乘法、Causal Mask 与数值稳定 Softmax | `uv run python phase1/01_tensor_exercises.py` |
| `02_sentiment_classifier.py` | **Step 3**：纯手写 PyTorch 文本情感分类完整训练/验证循环 | 见下方 CPU / GPU 与破坏性实验命令 |

---

## 推荐渐进学习路线（Step 0 → Step 3）

### Step 0：环境自检
确认 Python、PyTorch 与当前算力设备（Codespaces CPU 或家里 RTX 5060 Ti CUDA）正常工作：
```bash
uv run python phase1/check_env.py
```

### Step 1：PyTorch API 基础学习与运行演示
先不要直接硬啃练习题。按模块精读 [00_pytorch_basics.md](00_pytorch_basics.md)，每看完 1 个模块就跑一次对应的 `--section` 看实际数值与 `.shape` 变化：
```bash
# 按模块分段运行（推荐：读一章、跑一章）
uv run python phase1/00_pytorch_basics_demo.py --section 1   # Tensor 创建 / dtype / .to(device)
uv run python phase1/00_pytorch_basics_demo.py --section 2   # reshape / unsqueeze / transpose / 广播
uv run python phase1/00_pytorch_basics_demo.py --section 3   # @ / bmm / triu / masked_fill / Softmax 积木
uv run python phase1/00_pytorch_basics_demo.py --section 4   # Autograd / backward / 梯度清零 / no_grad
uv run python phase1/00_pytorch_basics_demo.py --section 5   # nn.Module / Embedding / DataLoader / train vs eval

# 或一次性全量运行 5 个模块
uv run python phase1/00_pytorch_basics_demo.py
```

### Step 2：张量手写练习
掌握 Step 1 模块 1～3 后，打开 [01_tensor_exercises.py](01_tensor_exercises.py)，补全 `batch_matmul`、`apply_causal_mask`、`stable_softmax` 三个函数并跑通校验（目标：`3/3 已通过`）：
```bash
uv run python phase1/01_tensor_exercises.py
```

### Step 3：完整训练循环与破坏性实验
掌握 Step 1 模块 4～5 后，精读并运行 [02_sentiment_classifier.py](02_sentiment_classifier.py)，完成“跑通冒烟 → 正则化消融 → 破坏性实验（Break-it Tests）”闭环：

1. **快速冒烟（公司 Codespaces · CPU）**：几秒内验证数据流水线、Tensor Shape 与五步训练循环：
   ```bash
   uv run python phase1/02_sentiment_classifier.py --fast-dev-run
   ```
2. **正则化消融对比（家里 WSL2 · RTX 5060 Ti 16GB）**：对比无正则化 vs Dropout + Weight Decay 的验证曲线：
   ```bash
   # Baseline（无正则化，观察过拟合）
   uv run python phase1/02_sentiment_classifier.py --epochs 40 --dropout 0.0 --weight-decay 0.0 --save-plot outputs/baseline_curves.png

   # 正则化对比（观察验证集 Loss / Accuracy 改善）
   uv run python phase1/02_sentiment_classifier.py --epochs 40 --dropout 0.3 --weight-decay 1e-2 --save-plot outputs/reg_curves.png
   ```
3. **破坏性实验（费曼验收：先预测后果，再故意改坏验证）**：
   - **实验 A（极端学习率）**：直接用命令行对比 `--lr 10.0`（梯度爆炸/震荡）与 `--lr 1e-6`（几乎不收敛）的曲线差异：
     ```bash
     uv run python phase1/02_sentiment_classifier.py --epochs 20 --lr 10.0
     uv run python phase1/02_sentiment_classifier.py --epochs 20 --lr 1e-6
     ```
   - **实验 B（忘记清零梯度）**：临时注释掉 `train_one_epoch` 中的 `optimizer.zero_grad()`，预测并观察 Loss 震荡/发散现象（验证完记得还原）。
   - **实验 C（失效的 Padding Mask）**：临时把 `attention_mask` 改为全 1，观察短句被大量 `<pad>` 稀释后的准确率变化（验证完记得还原）。

---

## 上班 / 下班日常运行速查

### 上班在公司（GitHub Codespaces · CPU）
```bash
uv run python phase1/check_env.py
uv run python phase1/00_pytorch_basics_demo.py --section 1   # 按需切换 1~5
uv run python phase1/01_tensor_exercises.py
uv run python phase1/02_sentiment_classifier.py --fast-dev-run
```

### 下班在家里（WSL2 · RTX 5060 Ti 16GB）
```bash
git pull
uv run python phase1/check_env.py
uv run python phase1/00_pytorch_basics_demo.py               # 在 GPU 上复跑一遍，观察 device=cuda:0
uv run python phase1/02_sentiment_classifier.py --epochs 40 --dropout 0.0 --weight-decay 0.0 --save-plot outputs/baseline_curves.png
uv run python phase1/02_sentiment_classifier.py --epochs 40 --dropout 0.3 --weight-decay 1e-2 --save-plot outputs/reg_curves.png
```

也支持加载你自己的 `.jsonl` 数据集（每行包含 `{"text": "...", "label": 0 或 1}`）：
```bash
uv run python phase1/02_sentiment_classifier.py --data-jsonl data/my_sentiment.jsonl --epochs 20
```
