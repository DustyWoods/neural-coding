# Neural-coding

本仓库为南京大学 2024 级本科生《神经科学导论》课程的期末作业。

研究题目为「基于 MNIST 手写数字识别 MLP 的人工神经网络编码、解码与信息分析」。

## 项目文档

- [实验大纲](documents/outline.md)包含研究问题、共用实验设置、分析方法和图表要求。
- [项目协作说明](documents/introduction.md)包含目录约定、环境管理、工作分工和交付物。

## 训练共用 MNIST 模型

在仓库根目录运行以下命令。第一次运行会将 MNIST 下载到 `data/`。

```sh
uv sync --locked
uv run --locked python -m neural_coding.train
```

默认使用划分种子 42、训练种子 43，在 CPU 上用 Adam 训练 10 轮，批大小为 256，学习率为 0.001。输出文件为 `artifacts/mnist_mlp.pt`。通过 `--help` 查看可调整的设置。
