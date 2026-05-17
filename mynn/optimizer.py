from abc import abstractmethod
import numpy as np


class Optimizer:
    def __init__(self, init_lr, model) -> None:
        self.init_lr = init_lr
        self.model = model

    @abstractmethod
    def step(self):
        pass


class SGD(Optimizer):
    def __init__(self, init_lr, model):
        super().__init__(init_lr, model)
    
    def step(self):
        for layer in self.model.layers:
            if layer.optimizable:
                for key in layer.params.keys():
                    if layer.weight_decay:
                        # 使用原地乘法
                        layer.params[key] *= (1 - self.init_lr * layer.weight_decay_lambda)
        
                    layer.params[key] -= self.init_lr * layer.grads[key]

class MomentGD(Optimizer):
    def __init__(self, init_lr, model, mu):
        super().__init__(init_lr, model)
        self.mu = mu
        self.v = {} # 存储动量
    
    def step(self):
        for layer in self.model.layers:
            if layer.optimizable:
                # 为该层初始化动量缓存
                if id(layer) not in self.v:
                    self.v[id(layer)] = {
                        'W': np.zeros_like(layer.params['W']),
                        'b': np.zeros_like(layer.params['b'])
                    }
                
                for key in layer.params.keys():
                    # 计算当前梯度（包含权重衰减）
                    grad = layer.grads[key]
                    if layer.weight_decay:
                        grad += layer.weight_decay_lambda * layer.params[key]
                    
                    # 更新公式：
                    # v = mu * v + grad
                    self.v[id(layer)][key] = self.mu * self.v[id(layer)][key] + grad
                    
                    # theta = theta - lr * v
                    layer.params[key] -= self.init_lr * self.v[id(layer)][key]