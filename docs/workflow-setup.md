# 双端无缝学习与环境搭建指南

> 适用场景：**上班用公司电脑（纯浏览器零残留）** + **下班用家里 Windows（WSL2 + RTX 5060 Ti 16GB）**，通过 GitHub 仓库实现代码、笔记、进度与实验曲线的无缝衔接。

---

## 一、核心原则与算力分工

| 阶段 | 主力算力 | 上班（公司电脑） | 下班（家里 Windows） |
| :--- | :--- | :--- | :--- |
| **Phase 1～2** | 家里 RTX 5060 Ti 16GB | GitHub Codespaces (CPU) 写代码、跑 `--fast-dev-run`、记笔记 | WSL2 拉取代码，5060 Ti 跑完整训练与消融实验 |
| **Phase 3** | 家里 RTX 5060 Ti 16GB | Codespaces 清洗样本、写 Prompt 与评测脚本、看 SwanLab 曲线 | WSL2 跑 Qwen2.5-3B LoRA (BF16) / 7B QLoRA (4-bit) 与 vLLM |
| **Phase 4** | 家里 5060 Ti + 按需 AutoDL | 读 DPO/GRPO 源码、算显存、看曲线分析 Bad Case | 1.5B～3B 对齐本地跑；多卡 ZeRO / 7B+ 全精度按需开几小时 AutoDL |
| **Phase 5** | 家里 5060 Ti + Android 真机 | 调研量化方案、写评测与构建脚本 | 本地量化 GGUF/INT4 + Android Studio / ADB 真机实测并记录指标 |

---

## 二、上班环境：公司电脑（纯浏览器，零本地安装）

1. 在浏览器打开本仓库，点击绿色 **`Code` → `Codespaces` → `Create codespace on main`**。
2. 首次启动会自动依据 `.devcontainer/devcontainer.json` 安装 Python 3.12、`uv` 和 CPU 版 PyTorch（`uv sync --extra cpu`），后续每次打开几秒恢复。
3. 验证环境：
   ```bash
   uv run python phase1/check_env.py
   ```
4. 写完代码后先跑 CPU 冒烟测试确保 Tensor Shape 与逻辑无误：
   ```bash
   uv run python phase1/02_sentiment_classifier.py --fast-dev-run
   ```
5. 下班前务必更新 `PROGRESS.md` 顶部的 **当前断点（Hand-off）** 并推送：
   ```bash
   git add .
   git commit -m "chore: update phase1 progress"
   git push
   ```

> **合规提醒**：尽量不在公司本地硬盘 `git clone` 个人仓库，也不在公司机配置个人全局 Git 账号；不要将任何公司业务数据用于个人实验。

---

## 三、下班环境：家里 Windows（WSL2 + RTX 5060 Ti 16GB）

> **为什么必须用 WSL2？**
> Phase 2～4 涉及的 `vLLM`、`Triton`、`bitsandbytes`、`DeepSpeed` 对原生 Windows 支持极差；用 WSL2 (Ubuntu 24.04) 可以和 Codespaces、云端 GPU 保持 100% 一致的 Linux 环境。

### 1. Windows 宿主机准备（只需做一次）
1. 安装最新 **NVIDIA Game Ready / Studio 驱动**（确保支持 CUDA 12.8+）。
   - **切记**：千万不要在 WSL2 里面单独安装 Linux 版 NVIDIA 显卡驱动，WSL2 会自动透传 Windows 驱动。
2. 用管理员 PowerShell 安装 WSL2（Ubuntu 24.04）：
   ```powershell
   wsl --install -d Ubuntu-24.04
   ```
3. 安装本地 VS Code 及官方扩展 **WSL**（`ms-vscode-remote.remote-wsl`）。

### 2. WSL2 内部初始化（只需做一次）
进入 Ubuntu 24.04 终端，先确认显卡透传成功：
```bash
nvidia-smi
# 应看到 NVIDIA GeForce RTX 5060 Ti (16GB) 且 CUDA Version >= 12.8
```

安装 `uv` 并拉取仓库（建议放在 WSL2 的 Linux 文件系统 `~/workspace`，不要放在 `/mnt/c` 下，否则 IO 极慢）：
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.bashrc

mkdir -p ~/workspace && cd ~/workspace
git clone https://github.com/blackjack2022/llm-engineer-roadmap.git
cd llm-engineer-roadmap
```

安装适配 **RTX 5060 Ti (Blackwell / `sm_120`)** 的 **CUDA 12.8 (`cu128`)** 依赖：
```bash
uv sync --extra cu128
```

> **50 系列显卡必看避坑**：RTX 5060 Ti 是 Blackwell 架构（`sm_120`），必须使用 `--extra cu128` 安装 PyTorch 2.7+ (CUDA 12.8+)。如果误装旧版 `cu121`/`cu124`，运行 GPU 算子会报 `no kernel image is available for execution on the device`。

### 3. 验证 GPU 与 `sm_120` 算子可用
```bash
uv run python phase1/check_env.py
```
确认输出中 `CUDA available: True`、`Device: NVIDIA GeForce RTX 5060 Ti` 且矩阵乘法冒烟测试通过即可。

---

## 四、可选进阶：白天在公司直连家里 5060 Ti（VS Code Tunnel）

如果你某天上班也想直接用家里 5060 Ti 跑 GPU 训练，无需公网 IP、无需配置 SSH 端口转发：

1. 家里电脑保持开机，在 WSL2 终端启动官方隧道（首次运行按提示用 GitHub 账号授权）：
   ```bash
   # 如未安装 VS Code CLI，可先从官网下载 Linux CLI 或直接使用宿主机透传的 code 命令
   code tunnel --name home-5060ti
   ```
2. 上班在公司浏览器打开 `https://vscode.dev` → 登录同一个 GitHub 账号 → 左下角连接 Remote Tunnel `home-5060ti`。
3. 平时家里电脑关机时，继续使用 GitHub Codespaces，两套方式共用同一套 Git 流程。

---

## 五、实验曲线跨端同步（SwanLab）

训练日志推荐接入 **SwanLab**（国内直连免代理，已包含在 `pyproject.toml` 中）：

```bash
uv run swanlab login
# 训练时加上 --swanlab 参数即可自动上传 Loss / Acc 曲线
uv run python phase1/02_sentiment_classifier.py --epochs 30 --swanlab
```
晚上在家开训，第二天在公司用浏览器就能直接复盘 Loss 曲线与 Bad Case。

---

## 六、每日上下班交接 SOP（2 分钟养成习惯）

1. **开始学习前**：`git pull` → 看一眼 `PROGRESS.md` 顶部的「当前断点」。
2. **开发与实验**：公司用 `--fast-dev-run` 调通逻辑，回家用 GPU 跑完整实验。
3. **结束学习前**：更新 `PROGRESS.md` 顶部的「当前断点」→ `git status` 确认没有误提交权重/大文件 → `git commit && git push`。
