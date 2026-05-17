# MNIST 数字化识别：从零实现神经网络 (Project 1)

本项目是复旦大学《神经网络与深度学习》课程的第二个实验。项目使用纯 NumPy 实现了多层感知机（MLP）和卷积神经网络（CNN），并对 MNIST 数据集进行了手写数字分类。

## 👨‍🎓 作者信息
- **姓名**：刘新卫
- **学号**：23300180110
- **项目权重 (ModelScope)**：https://www.modelscope.cn/models/Az1ng66/NIST-Project1-Weights-liuxinwei/summary

## 🛠️ 实现功能
1. **基础算子**：手动实现了 `Linear` 层、`ReLU` 激活函数、`MultiCrossEntropyLoss`（含 Softmax）。
2. **卷积层**：从底层实现了 `conv2D` 的前向传播和基于链式法则的反向传播。
3. **优化器**：实现了标准 `SGD` 和带有动量的 `MomentGD`。
4. **模型分析**：实现了混淆矩阵可视化和误分类样本分析。

## 📂 目录结构
- `mynn/`: 核心代码库，包含算子实现、模型定义、优化器等。
- `test_train.py`: 训练脚本，支持切换 MLP 和 CNN。
- `analyze_results.py`: 评估脚本，用于生成混淆矩阵和查看错题。
- `compare_optimizers.py`: 优化器对比实验脚本。

## 🚀 如何运行
1. **安装依赖**：
   ```bash
   pip install numpy matplotlib tqdm
