# MNIST Digit Recognition

使用 NumPy 从零实现 BP 神经网络，使用 PyTorch 实现两层 CNN，比较损失函数、L2 正则化、激活函数、优化器、学习率、批量大小与随机平移增强。包含训练源码、真实实验日志、预测、模型与三次重复统计。

仓库：<https://github.com/Lyrah12/mnist-digit-recognition>。

## 实际结果

报告采用八组配置，每组使用 2026、2027、2028 三个随机种子，共 24 次训练。按平均验证准确率选出的随机平移 CNN，平均测试准确率为 **99.01% ± 0.07%**（样本标准差）；预先指定的种子 2026 测试准确率为 **99.09%**，10000 张图像中错分 91 张。单次结果与三次均值不同，未按测试集挑选种子。

完整记录见 `results/repeats/summary.json` 和 `.csv`。历史结果还包含 Dropout 与集成等额外探索，不能把全部记录都视为最终八组配置。

## 安装与数据

推荐 Python 3.12。以下命令在 PowerShell 中执行：

```powershell
git clone https://github.com/Lyrah12/mnist-digit-recognition.git
cd mnist-digit-recognition
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python download_mnist.py
```

下载器从 Michael Nielsen 示例仓库获取 `mnist.pkl.gz`，保存到本项目的 `data/`，检查 gzip 完整性并打印解压后 SHA-256。已有文件不会覆盖。数据不提交到 Git；也可通过 `--data` 指定自己从可信来源取得的 `.pkl` 或 `.pkl.gz`。Pickle 只能读取可信来源的文件。

数据使用原始的 50000 / 10000 / 10000 训练、验证、测试划分，像素保留 `[0, 0.99609375]` 范围，不再次除以 255，不合并验证集。

## 验证与复现

```powershell
python verify.py
# 完整复现报告中的八组配置及三次重复，输出目录必须为空或不存在
python report_runner.py --data data/mnist.pkl.gz --output reproduced_results
```

正式记录使用 CPU、4 线程。`verify.py` 检查 BP 手写梯度、参数更新、图像增强及 CNN 梯度。`report_runner.py` 先执行六组参数搜索，再按固定配置做三次重复；测试集在模型选择之后评估。

模块化实验可分阶段执行：

```powershell
python experiments.py --stage all --data data/mnist.pkl.gz --output results_new --device cpu --threads 4
```

阶段可选 `bp`、`tune`、`cnn`、`finalize`，`cnn` 依赖 `tune`，`finalize` 依赖所有训练结果。此入口还保留历史额外配置，与报告的八组配置入口不同。已有实验 JSON 会复用，因此变更配置后必须使用新的输出目录。CUDA 环境可传 `--device cuda`。

`robustness.py` 用于原有 `results/` 流程的重复训练管理，会复用已有种子 2026 的结果。从空目录完整复现请使用 `report_runner.py`。

## 文件

| 文件 | 用途 |
|---|---|
| `bp_numpy.py` | 向量化 BP、平方损失、Sigmoid 交叉熵与 L2 |
| `cnn.py` | 两层 CNN、激活函数、随机平移及 Dropout |
| `data.py`、`download_mnist.py` | 数据读取与下载 |
| `experiments.py` | 训练、调参、模型保存与最终测试 |
| `report_runner.py` | 八组配置的完整重复实验入口 |
| `robustness.py` | 历史实验的重复训练与统计 |
| `ensemble.py` | 额外探索中的预测平均与集成 |
| `verify.py` | 数值与算法校验 |
| `results/` | 原始实验记录、最佳模型、预测与汇总 |

报告源码、PDF、审阅备份、提交包、依赖环境与数据集仅保存在本地，不纳入本仓库。历史实验参数、耗时及结果保持原记录；依赖范围见 `requirements.txt`，本次仓库整理未重新训练。

## 参考与许可

BP 实现参考 Michael Nielsen 的 *Neural Networks and Deep Learning* 第 1–3、6 章及其示例代码，并改写为 Python 3 的向量化小批量实现。

- 教材：<http://neuralnetworksanddeeplearning.com/>
- 示例代码与数据：<https://github.com/mnielsen/neural-networks-and-deep-learning>
- 原始代码的 MIT 许可与来源说明见 `LICENSE_REFERENCE.txt`。

本项目的源码许可说明不改变 MNIST 数据自身的使用条件。
