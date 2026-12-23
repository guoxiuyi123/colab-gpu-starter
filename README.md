# colab-gpu-starter

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/guoxiuyi123/colab-gpu-starter/blob/main/colab_launcher.ipynb)

一套面向 **Antigravity + Google AI Pro（Colab 200 CU）** 的轻量化 PyTorch GPU 实验模板：
- **代码托管在 GitHub**：在 Antigravity 中写代码、改代码并推送，Colab 启动时自动拉取最新代码（公开仓库免配置 Token）。
- **权重与日志持久化到 Google Drive**：默认保存到 `MyDrive/colab_workspace/`，支持原子写入与 `--resume` 断点续训，不怕 Colab 断连丢进度。
- **自动停表防白烧 CU**：最后一个 Cell 默认在同步完 Drive 后调用 `google.colab.runtime.unassign()` 自动释放 GPU 运行时。

## 目录结构

```text
colab-gpu-starter/
├── colab_launcher.ipynb   # Colab 一键启动 Notebook（同步上传到 MyDrive/Colab Notebooks/）
├── src/
│   └── train.py           # PyTorch GPU 模板（自动 AMP、原子保存 Checkpoint、断点续训）
├── requirements.txt       # 增量依赖（保留 Colab 预装 PyTorch/CUDA）
└── README.md
```

## 快速开始

1. 点击上方 **Open in Colab** 徽章，或直接打开 Google Drive 中 `MyDrive/Colab Notebooks/colab_launcher.ipynb`。
2. 在 Colab 顶部菜单选择 **`Runtime -> Change runtime type -> GPU`**（如 L4 / T4 / A100）。
3. 按需修改 Cell 1 中的参数（`RUN_NAME`、`EPOCHS`、`AUTO_DISCONNECT` 等），点击 **`Runtime -> Run all`**。
4. 跑完后：
   - Checkpoint 和 `summary.json` 位于 `MyDrive/colab_workspace/checkpoints/<RUN_NAME>/`
   - 完整训练日志位于 `MyDrive/colab_workspace/logs/<RUN_NAME>/`
   - 当 `AUTO_DISCONNECT=True` 时，Colab 会在 10 秒同步缓冲后自动释放 GPU，停止消耗 CU。

## 日常开发迭代方式

1. 在 Antigravity 对话中修改 `src/train.py`（或新增模型/数据模块）并推送到 GitHub。
2. 回到 Colab，只需重新运行 Cell 4（拉取最新代码）和 Cell 5（运行训练）即可。
3. 如需查看实验结果或分析日志，直接让 Antigravity 通过已连接的 Google Drive 插件读取 `MyDrive/colab_workspace/` 里的 `summary.json`、`metrics.jsonl` 和日志即可。

## 查看剩余 Pro CU

在 Google Colab 页面打开 **`Settings > Subscription`** 即可查看 Google AI Pro 每月 200 CU 的当前余额和刷新周期。
