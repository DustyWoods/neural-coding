# Neural-coding

本仓库为南京大学 2024 级本科生《神经科学导论》课程的期末作业。

研究题目为「基于 MNIST 手写数字识别 MLP 的人工神经网络编码、解码与信息分析」。

## 项目文档

- [实验大纲](documents/outline.md)包含研究问题、共用实验设置、分析方法和图表要求。
- [项目协作说明](documents/introduction.md)包含目录约定、环境管理、工作分工和交付物。

## 训练共用 MNIST 模型

在带有兼容 NVIDIA 驱动的 Windows 或 Linux 机器上，从仓库根目录运行以下命令。`cuda` 额外依赖安装锁定的 CUDA 13.2 版 PyTorch。第一次运行会将 MNIST 下载到 `data/`。

```sh
uv sync --locked --extra cuda
uv run --locked --extra cuda python -m neural_coding.train
```

训练入口检测到 CUDA 时会使用 GPU 训练并提取激活，否则使用 CPU。`--device cuda` 要求 CUDA 可用，`--device cpu` 强制使用 CPU。CPU 环境可直接运行以下命令。

```sh
uv sync --locked
uv run --locked python -m neural_coding.train
```

默认使用划分种子 42、训练种子 43，用 Adam 训练 10 轮，批大小为 256，学习率为 0.001。输出文件为 `artifacts/mnist_mlp.pt`，其中记录实际使用的设备。通过 `--help` 查看可调整的设置。

## 运行解码实验

生成共用激活文件后，在仓库根目录执行[解码 Notebook](notebooks/decoding.ipynb)。

```sh
uv run --locked --group notebooks python -m nbconvert --to notebook --execute --output-dir artifacts/decoding --output decoding.executed.ipynb notebooks/decoding.ipynb
```

已安装 CUDA 训练依赖时，在 `--group notebooks` 前加 `--extra cuda` 以沿用该环境。Notebook 将执行结果、准确率图和混淆矩阵写入 `artifacts/decoding/`。
