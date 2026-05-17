import mynn as nn
from draw_tools.plot import plot
import numpy as np
from struct import unpack
import gzip
import matplotlib.pyplot as plt
import pickle
import os

# 1. 固定随机种子，保证结果可复现
np.random.seed(309)

# 2. 读取数据 (保持路径与你电脑一致)
train_images_path = r'.\dataset\MNIST\train-images-idx3-ubyte.gz'
train_labels_path = r'.\dataset\MNIST\train-labels-idx1-ubyte.gz'

def load_mnist(images_path, labels_path):
    with gzip.open(images_path, 'rb') as f:
        magic, num, rows, cols = unpack('>4I', f.read(16))
        imgs = np.frombuffer(f.read(), dtype=np.uint8).reshape(num, 28*28)
    with gzip.open(labels_path, 'rb') as f:
        magic, num = unpack('>2I', f.read(8))
        labs = np.frombuffer(f.read(), dtype=np.uint8)
    return imgs, labs

train_imgs, train_labs = load_mnist(train_images_path, train_labels_path)

# 3. 划分验证集并进行归一化
idx = np.random.permutation(np.arange(len(train_imgs)))
train_imgs = train_imgs[idx]
train_labs = train_labs[idx]

# --- 关键修改：缩减数据集以提速 ---
# 只取 5000 张用于训练，1000 张用于验证
train_imgs_small = train_imgs[10000:15000] / 255.0
train_labs_small = train_labs[10000:15000]
valid_imgs_small = train_imgs[:1000] / 255.0
valid_labs_small = train_labs[:1000]

print(f"数据准备就绪。训练集大小: {len(train_imgs_small)}, 验证集大小: {len(valid_imgs_small)}")

# 4. 初始化 CNN 模型
# 注意：确保你的 models.py 里已经实现了 Model_CNN
cnn_model = nn.models.Model_CNN(weight_decay=True, wd_lambda=1e-4)

# 5. 设置优化器
# 使用 SGD，学习率 0.01 比较稳定
optimizer = nn.optimizer.SGD(init_lr=0.01, model=cnn_model)

# 6. 设置损失函数
loss_fn = nn.op.MultiCrossEntropyLoss(model=cnn_model, max_classes=10)

# 7. 初始化训练器 (Runner)
# 设置 batch_size=32，log_iters=20 (每20次迭代打印一次)
runner = nn.runner.RunnerM(cnn_model, optimizer, nn.metric.accuracy, loss_fn, batch_size=32)

# 8. 开始训练
print("开始训练 CNN (缩减版)...")
save_dir = r'./best_cnn_models'
if not os.path.exists(save_dir):
    os.makedirs(save_dir)

# 只跑 2 个 Epoch，足以看到明显的上升趋势
runner.train([train_imgs_small, train_labs_small], 
             [valid_imgs_small, valid_labs_small], 
             num_epochs=2, 
             log_iters=20, 
             save_dir=save_dir)

print("训练结束！正在生成图表...")

# 9. 自动绘图并显示
# 程序运行到这里会弹窗，截图后关闭窗口，程序才会彻底结束并保存 pickle
_, axes = plt.subplots(1, 2)
axes.reshape(-1)
_.set_tight_layout(1)
plot(runner, axes)

plt.show()

print(f"最高验证集准确率: {runner.best_score:.4f}")
print(f"模型已保存至: {os.path.join(save_dir, 'best_model.pickle')}")