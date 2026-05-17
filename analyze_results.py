import mynn as nn
import numpy as np
import matplotlib.pyplot as plt
import pickle
import gzip
from struct import unpack

def load_mnist_test():
    images_path = r'.\dataset\MNIST\t10k-images-idx3-ubyte.gz'
    labels_path = r'.\dataset\MNIST\t10k-labels-idx1-ubyte.gz'
    
    with gzip.open(images_path, 'rb') as f:
        unpack('>4I', f.read(16))
        imgs = np.frombuffer(f.read(), dtype=np.uint8).reshape(10000, 28*28) / 255.0
    with gzip.open(labels_path, 'rb') as f:
        unpack('>2I', f.read(8))
        labs = np.frombuffer(f.read(), dtype=np.uint8)
    return imgs, labs

test_imgs, test_labs = load_mnist_test()

# --- 2. 加载训练好的 CNN 模型 ---
model = nn.models.Model_CNN()
model.load_model(r'./best_cnn_models/best_model.pickle')

# --- 3. 执行预测 ---
print("正在测试集上评估模型...")
logits = model(test_imgs)
preds = np.argmax(logits, axis=1)

# --- 4. 绘制混淆矩阵 (Confusion Matrix) ---
cm = np.zeros((10, 10), dtype=int)
for t, p in zip(test_labs, preds):
    cm[t, p] += 1

plt.figure(figsize=(10, 8))
plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
plt.title('Confusion Matrix (CNN on Test Set)')
plt.colorbar()
tick_marks = np.arange(10)
plt.xticks(tick_marks, tick_marks)
plt.yticks(tick_marks, tick_marks)

for i in range(10):
    for j in range(10):
        plt.text(j, i, format(cm[i, j], 'd'),
                 horizontalalignment="center",
                 color="white" if cm[i, j] > cm.max()/2 else "black")

plt.ylabel('True label')
plt.xlabel('Predicted label')
plt.tight_layout()
plt.savefig('confusion_matrix.png') 
plt.show()

# --- 5. 展示误分类的样本案例 ---
misclassified_idx = np.where(preds != test_labs)[0]
plt.figure(figsize=(12, 5))
for i in range(10): 
    idx = misclassified_idx[i]
    plt.subplot(2, 5, i+1)
    plt.imshow(test_imgs[idx].reshape(28, 28), cmap='gray')
    plt.title(f"True: {test_labs[idx]}, Pred: {preds[idx]}")
    plt.axis('off')
plt.suptitle('Examples of Misclassified Images')
plt.tight_layout()
plt.savefig('error_samples.png') 
plt.show()

accuracy = np.mean(preds == test_labs)
print(f"最终测试集准确率: {accuracy * 100:.2f}%")