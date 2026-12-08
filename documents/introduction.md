# 项目协作说明

[实验大纲](outline.md)记录研究问题、数据划分、指标和各实验的图表要求。模型训练和三项主实验按大纲共用模型权重与隐藏层响应。输入噪声分析列为可选扩展。

## 目录约定

| 路径 | 用途 |
|---|---|
| `src/neural_coding/` | 数据加载、MLP 训练和隐藏层激活提取。 |
| `src/neural_coding/utils/` | 可由各实验成员新增或复用的工具函数。对共享工具说明输入、输出和适用范围。 |
| `notebooks/` | 三项主实验的 Jupyter Notebook，记录输入数据、运行配置和绘图过程。 |
| `report/` | 存放汇报 PPT，以及课程要求或团队约定的总结报告。 |

## 环境与复现

使用 `uv` 管理 Python 3.12 环境。依赖记录在 `pyproject.toml`，锁定版本记录在 `uv.lock`。成员在仓库根目录运行 `uv sync --locked` 同步环境。课程提交如需 `requirements.txt`，从 `uv.lock` 导出锁定的第三方依赖，并在依赖变更后重新导出。

## 共用模型与激活文件

按[训练说明](../README.md#训练共用-mnist-模型)生成 `artifacts/mnist_mlp.pt`。从仓库根目录运行 Notebook 时，可以用以下代码读取激活和原模型输出。

```python
import torch

artifact = torch.load("artifacts/mnist_mlp.pt", map_location="cpu", weights_only=True)
calibration = artifact["splits"]["calibration"]
test = artifact["splits"]["test"]
```

文件保存模型权重 `model_state_dict`、权重标识 `checkpoint_id`、随机种子、预处理及训练设备等配置 `config`，以及 `splits` 中的 `train`、`calibration`、`test` 三个划分。导出的张量均可在 CPU 上读取。每个划分中的 `indices`、`labels`、`activations` 和 `logits` 均按同一行序排列。样本 ID 由 `source`（MNIST 官方 `train` 或 `test`）和 `indices`（官方数据中的零基索引）组成。

`activations` 的形状为 `(样本数, 128)`，列按二号隐藏层的神经元索引排列，记录 ReLU 后的响应。`logits` 的形状为 `(样本数, 10)`，列对应数字 0 至 9。

## 工作划分

| 工作 | 成员 | 依赖 | 交付物 |
|---|---|---|---|
| 材料搜集 | 待认领 | 课程资料、实验大纲 | 研究背景、编码与解码方法及互信息估计的参考资料，附来源和适用范围。 |
| MLP 实现 | 待认领 | MNIST、共用实验设置 | 可运行的训练入口、模型权重、样本划分与训练配置、统一激活导出接口，以及线性输出层参数或对应 logits。 |
| 实验一 · 编码 | 待认领 | 测试集标签及激活 | 可复现的 Notebook、典型单元调谐曲线、偏好类别分布及相关统计。 |
| 实验二 · 解码 | 待认领 | 校准集与测试集的标签及激活、原模型线性输出 | 可复现的 Notebook、两种解码器的准确率和混淆矩阵、高斯解码器的参数或可复用估计函数。 |
| 实验三 · 信息 | 待认领 | 校准集与测试集的标签及激活、实验二的高斯解码器 | 可复现的 Notebook、单神经元互信息分布和群体规模与解码准确率曲线。 |
| 结果整理 | 待认领 | 三项主实验的 Notebook、图表和参考资料 | 统一的实验设置说明、核心结果、图注及局限，按课程要求整理报告。 |
| 汇报 | 待认领 | 结果整理稿和最终图表 | 汇报 PPT 与讲述提纲。 |

模型负责人和各实验负责人按上述接口读取激活，并用少量样本确认样本 ID、数据划分、标签和 128 维向量可正确对应。[实验二 Notebook](../notebooks/decoding.ipynb)用校准集拟合 `neural_coding.decoding.GaussianDecoder`。实验三可复用该类的 `log_likelihood_terms`，选取对应的神经元列后沿最后一轴求和，再用 `decoder.classes` 将得分最高的列索引映射为类别。

各实验成员可补充与自己实验相关的研究背景和参考资料。提交 Notebook 时记录所用模型、数据、随机种子和图表生成步骤，确保其他成员能够从头运行。
