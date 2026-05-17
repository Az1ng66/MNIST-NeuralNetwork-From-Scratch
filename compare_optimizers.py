import mynn as nn
import numpy as np
import matplotlib.pyplot as plt
import gzip
from struct import unpack

# --- 1. 加载缩减版数据  ---
def load_mnist():
    with gzip.open(r'.\dataset\MNIST\train-images-idx3-ubyte.gz', 'rb') as f:
        _, num, _, _ = unpack('>4I', f.read(16))
        imgs = np.frombuffer(f.read(), dtype=np.uint8).reshape(num, 28*28) / 255.0
    with gzip.open(r'.\dataset\MNIST\train-labels-idx1-ubyte.gz', 'rb') as f:
        _, num = unpack('>2I', f.read(8))
        labs = np.frombuffer(f.read(), dtype=np.uint8)
    return imgs[:5000], labs[:5000]

train_imgs, train_labs = load_mnist()
# 简单的验证集
val_imgs, val_labs = train_imgs[:500], train_labs[:500]

# --- 2. 实验 A: 普通 SGD ---
print("正在训练: SGD...")
np.random.seed(42) # 固定种子保证公平
model_sgd = nn.models.Model_CNN()
opt_sgd = nn.optimizer.SGD(init_lr=0.01, model=model_sgd)
loss_fn_sgd = nn.op.MultiCrossEntropyLoss(model=model_sgd)
runner_sgd = nn.runner.RunnerM(model_sgd, opt_sgd, nn.metric.accuracy, loss_fn_sgd, batch_size=32)
runner_sgd.train([train_imgs, train_labs], [val_imgs, val_labs], num_epochs=1, log_iters=50)

# --- 3. 实验 B: MomentGD ---
print("\n正在训练: MomentGD...")
np.random.seed(42)
model_mom = nn.models.Model_CNN()
opt_mom = nn.optimizer.MomentGD(init_lr=0.01, model=model_mom, mu=0.9) # 使用 0.9 的动量
loss_fn_mom = nn.op.MultiCrossEntropyLoss(model=model_mom)
runner_mom = nn.runner.RunnerM(model_mom, opt_mom, nn.metric.accuracy, loss_fn_mom, batch_size=32)
runner_mom.train([train_imgs, train_labs], [val_imgs, val_labs], num_epochs=1, log_iters=50)

# --- 4. 绘图对比 ---
plt.figure(figsize=(10, 5))
plt.plot(runner_sgd.train_loss, label='SGD Loss', alpha=0.5)
plt.plot(runner_mom.train_loss, label='Momentum Loss', alpha=0.8)
plt.title('Optimization Comparison: SGD vs Momentum')
plt.xlabel('Iterations')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)
plt.show()

print(f"\n实验完成!")
print(f"SGD 最高准确率: {max(runner_sgd.dev_scores):.4f}")
print(f"Momentum 最高准确率: {max(runner_mom.dev_scores):.4f}")