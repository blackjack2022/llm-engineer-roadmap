# Phase 1 实战工作区

对应学习计划：[phases/phase1-python-pytorch-math.md](../phases/phase1-python-pytorch-math.md)

## 文件说明

| 文件 | 对应任务 | 运行命令 |
| :--- | :--- | :--- |
| `check_env.py` | 环境与 GPU（含 RTX 5060 Ti `sm_120`）冒烟校验 | `uv run python phase1/check_env.py` |
| `01_tensor_exercises.py` | 任务 1：手写 Batch 矩阵乘法、Causal Mask 与数值稳定 Softmax | `uv run python phase1/01_tensor_exercises.py` |
| `02_sentiment_classifier.py` | 任务 2：纯手写 PyTorch 文本情感分类完整训练/验证循环 | 见下方 CPU / GPU 命令 |

## 上班 / 下班运行姿势

### 上班在公司（GitHub Codespaces · CPU）
先做环境校验、完成张量练习、用 `--fast-dev-run` 在几秒内验证训练代码与 Tensor Shape：
```bash
uv run python phase1/check_env.py
uv run python phase1/01_tensor_exercises.py
uv run python phase1/02_sentiment_classifier.py --fast-dev-run
```

### 下班在家里（WSL2 · RTX 5060 Ti 16GB）
拉取白天提交的代码，用 GPU 跑完整实验并做正则化（Dropout / Weight Decay）消融对比：
```bash
git pull
uv run python phase1/check_env.py

# Baseline（无正则化，观察过拟合）
uv run python phase1/02_sentiment_classifier.py --epochs 40 --dropout 0.0 --weight-decay 0.0 --save-plot outputs/baseline_curves.png

# 正则化对比（观察验证集 Loss / Accuracy 改善）
uv run python phase1/02_sentiment_classifier.py --epochs 40 --dropout 0.3 --weight-decay 1e-2 --save-plot outputs/reg_curves.png
```

也支持加载你自己的 `.jsonl` 数据集（每行包含 `{"text": "...", "label": 0 或 1}`）：
```bash
uv run python phase1/02_sentiment_classifier.py --data-jsonl data/my_sentiment.jsonl --epochs 20
```
