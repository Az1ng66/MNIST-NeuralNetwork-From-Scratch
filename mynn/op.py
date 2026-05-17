from abc import abstractmethod
import numpy as np

class Layer():
    def __init__(self) -> None:
        self.optimizable = True
    
    @abstractmethod
    def forward():
        pass

    @abstractmethod
    def backward():
        pass


class Linear(Layer):
    """
    神经网络的全连接层。
    """
    def __init__(self, in_dim, out_dim, initialize_method=np.random.normal, weight_decay=False, weight_decay_lambda=1e-8) -> None:
        super().__init__()
        self.W = initialize_method(size=(in_dim, out_dim)) * 0.01
        self.b = np.zeros((1, out_dim))
        
        self.grads = {'W' : None, 'b' : None}
        self.input = None 

        self.params = {'W' : self.W, 'b' : self.b}

        self.weight_decay = weight_decay
        self.weight_decay_lambda = weight_decay_lambda
            
    def __call__(self, X) -> np.ndarray:
        return self.forward(X)

    def forward(self, X):
        """
        前向传播
        input: X [batch_size, in_dim]
        output: [batch_size, out_dim]
        """
        self.input = X 
        # 计算 Y = XW + b
        output = np.dot(X, self.params['W']) + self.params['b']
        return output

    def backward(self, grad : np.ndarray):
        """
        反向传播
        input: grad [batch_size, out_dim] (下一层传回的梯度)
        output: [batch_size, in_dim] (传给上一层的梯度)
        """
        # 1. 计算对 W 的梯度: dL/dW = X.T @ grad
        self.grads['W'] = np.dot(self.input.T, grad)
        
        # 2. 计算对 b 的梯度: dL/db = sum(grad) across batch
        self.grads['b'] = np.sum(grad, axis=0, keepdims=True)
        
        # 3. 处理 L2 权重衰减 
        if self.weight_decay:
            self.grads['W'] += self.weight_decay_lambda * self.W
            
        # 4. 计算并返回传给前一层的梯度: dL/dX = grad @ W.T
        return np.dot(grad, self.W.T)
    
    def clear_grad(self):
        self.grads = {'W' : None, 'b' : None}

class conv2D(Layer):
    """
    The 2D convolutional layer. Try to implement it on your own.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, initialize_method=np.random.normal, weight_decay=False, weight_decay_lambda=1e-8) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.k = kernel_size
        self.stride = stride
        self.padding = padding
        
        # 初始化参数: [out_c, in_c, k, k]
        self.W = initialize_method(size=(out_channels, in_channels, self.k, self.k)) * 0.01
        self.b = np.zeros((out_channels,))
        
        self.grads = {'W': None, 'b': None}
        self.params = {'W': self.W, 'b': self.b}
        self.weight_decay = weight_decay
        self.weight_decay_lambda = weight_decay_lambda

    def __call__(self, X) -> np.ndarray:
        return self.forward(X)
    
    def forward(self, X):
        # X shape: [batch, in_c, H, W]
        self.input = X
        batch, in_c, h, w = X.shape
        
        # 计算输出维度
        out_h = (h + 2 * self.padding - self.k) // self.stride + 1
        out_w = (w + 2 * self.padding - self.k) // self.stride + 1
        
        # Padding 处理
        if self.padding > 0:
            self.X_padded = np.pad(X, ((0,0), (0,0), (self.padding, self.padding), (self.padding, self.padding)), 'constant')
        else:
            self.X_padded = X
            
        output = np.zeros((batch, self.out_channels, out_h, out_w))
        
        # 卷积核循环 
        for i in range(out_h):
            for j in range(out_w):
                h_start, w_start = i * self.stride, j * self.stride
                h_end, w_end = h_start + self.k, w_start + self.k
                # 提取当前感受野的数据 [batch, in_c, k, k]
                X_slice = self.X_padded[:, :, h_start:h_end, w_start:w_end]
                # 计算卷积: 对应位置相乘并求和
                # 输出结果 shape: [batch, out_c]
                output[:, :, i, j] = np.sum(X_slice[:, np.newaxis, :, :, :] * self.params['W'], axis=(2, 3, 4)) + self.params['b']
                
        return output

    def backward(self, grads):
        # grads shape: [batch, out_c, out_h, out_w]
        batch, out_c, out_h, out_w = grads.shape
        _, in_c, h, w = self.input.shape
        
        # 初始化梯度
        dw = np.zeros_like(self.W)
        db = np.sum(grads, axis=(0, 2, 3))
        dx_padded = np.zeros_like(self.X_padded)
        
        for i in range(out_h):
            for j in range(out_w):
                h_start, w_start = i * self.stride, j * self.stride
                h_end, w_end = h_start + self.k, w_start + self.k
                
                # 1. 计算对 W 的梯度: dL/dW = X_slice * grads
                X_slice = self.X_padded[:, :, h_start:h_end, w_start:w_end]
                # dw shape: [out_c, in_c, k, k]
                dw += np.sum(X_slice[:, np.newaxis, :, :, :] * grads[:, :, i:i+1, j:j+1, np.newaxis], axis=0)
                
                # 2. 计算对 X 的梯度: dL/dX = W * grads
                # dx_padded shape 对应位置累加
                dx_padded[:, :, h_start:h_end, w_start:w_end] += np.sum(self.params['W'][np.newaxis, :, :, :, :] * grads[:, :, i:i+1, j:j+1, np.newaxis], axis=1)
        
        self.grads['W'] = dw
        self.grads['b'] = db
        
        if self.weight_decay:
            self.grads['W'] += self.weight_decay_lambda * self.params['W']
            
        if self.padding > 0:
            return dx_padded[:, :, self.padding:-self.padding, self.padding:-self.padding]
        return dx_padded
    
    def clear_grad(self):
        self.grads = {'W' : None, 'b' : None}
        
class ReLU(Layer):
    """
    An activation layer.
    """
    def __init__(self) -> None:
        super().__init__()
        self.input = None

        self.optimizable =False

    def __call__(self, X):
        return self.forward(X)

    def forward(self, X):
        self.input = X
        output = np.where(X<0, 0, X)
        return output
    
    def backward(self, grads):
        assert self.input.shape == grads.shape
        output = np.where(self.input < 0, 0, grads)
        return output

class MultiCrossEntropyLoss(Layer):
    """
    A multi-cross-entropy loss layer, with Softmax layer in it, which could be cancelled by method cancel_softmax
    """
    def __init__(self, model = None, max_classes = 10) -> None:
        super().__init__()
        self.model = model
        self.max_classes = max_classes
        self.probs = None
        self.labels = None

    def __call__(self, predicts, labels):
        return self.forward(predicts, labels)
    
    def forward(self, predicts, labels):
        self.labels = labels
        self.probs = softmax(predicts) 
        batch_size = predicts.shape[0]
        # 防止 log(0)
        loss = -np.sum(np.log(self.probs[np.arange(batch_size), labels] + 1e-12)) / batch_size
        return loss
    
    def backward(self):
        # 计算梯度
        batch_size = self.probs.shape[0]
        self.grads = self.probs.copy()
        self.grads[np.arange(batch_size), self.labels] -= 1
        self.grads /= batch_size
        
        self.model.backward(self.grads)

    def cancel_soft_max(self):
        self.has_softmax = False
        return self
    
class L2Regularization(Layer):
    """
    L2 Reg can act as weight decay that can be implemented in class Linear.
    """
    pass
       
def softmax(X):
    x_max = np.max(X, axis=1, keepdims=True)
    x_exp = np.exp(X - x_max)
    partition = np.sum(x_exp, axis=1, keepdims=True)
    return x_exp / partition