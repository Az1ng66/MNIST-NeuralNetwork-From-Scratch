from .op import *
import pickle

class Model_MLP(Layer):
    """
    A model with linear layers. We provied you with this example about a structure of a model.
    """
    def __init__(self, size_list=None, act_func=None, lambda_list=None):
        self.size_list = size_list
        self.act_func = act_func

        if size_list is not None and act_func is not None:
            self.layers = []
            for i in range(len(size_list) - 1):
                layer = Linear(in_dim=size_list[i], out_dim=size_list[i + 1])
                if lambda_list is not None:
                    layer.weight_decay = True
                    layer.weight_decay_lambda = lambda_list[i]
                if act_func == 'Logistic':
                    raise NotImplementedError
                elif act_func == 'ReLU':
                    layer_f = ReLU()
                self.layers.append(layer)
                if i < len(size_list) - 2:
                    self.layers.append(layer_f)

    def __call__(self, X):
        return self.forward(X)

    def forward(self, X):
        assert self.size_list is not None and self.act_func is not None, 'Model has not initialized yet. Use model.load_model to load a model or create a new model with size_list and act_func offered.'
        outputs = X
        for layer in self.layers:
            outputs = layer(outputs)
        return outputs

    def backward(self, loss_grad):
        grads = loss_grad
        for layer in reversed(self.layers):
            grads = layer.backward(grads)
        return grads

    def load_model(self, param_list):
        with open(param_list, 'rb') as f:
            param_list = pickle.load(f)
        self.size_list = param_list[0]
        self.act_func = param_list[1]

        for i in range(len(self.size_list) - 1):
            self.layers = []
            for i in range(len(self.size_list) - 1):
                layer = Linear(in_dim=self.size_list[i], out_dim=self.size_list[i + 1])
                layer.W = param_list[i + 2]['W']
                layer.b = param_list[i + 2]['b']
                layer.params['W'] = layer.W
                layer.params['b'] = layer.b
                layer.weight_decay = param_list[i + 2]['weight_decay']
                layer.weight_decay_lambda = param_list[i+2]['lambda']
                if self.act_func == 'Logistic':
                    raise NotImplemented
                elif self.act_func == 'ReLU':
                    layer_f = ReLU()
                self.layers.append(layer)
                if i < len(self.size_list) - 2:
                    self.layers.append(layer_f)
        
    def save_model(self, save_path):
        param_list = [self.size_list, self.act_func]
        for layer in self.layers:
            if layer.optimizable:
                param_list.append({'W' : layer.params['W'], 'b' : layer.params['b'], 'weight_decay' : layer.weight_decay, 'lambda' : layer.weight_decay_lambda})
        
        with open(save_path, 'wb') as f:
            pickle.dump(param_list, f)
        

class Model_CNN(Layer):
    """
    A model with conv2D layers. Implement it using the operators you have written in op.py
    """
    def __init__(self, weight_decay=False, wd_lambda=1e-4):
        super().__init__()
        self.conv1 = conv2D(in_channels=1, out_channels=8, kernel_size=5, stride=1, padding=0, 
                            weight_decay=weight_decay, weight_decay_lambda=wd_lambda)
        self.relu1 = ReLU()
        self.fc1 = Linear(in_dim=8 * 24 * 24, out_dim=10, 
                          weight_decay=weight_decay, weight_decay_lambda=wd_lambda)
        
        self.layers = [self.conv1, self.relu1, self.fc1]

    def __call__(self, X):
        return self.forward(X)

    def forward(self, X):
        if len(X.shape) == 2:
            X = X.reshape(X.shape[0], 1, 28, 28)
        
        out = self.conv1(X)
        out = self.relu1(out)
        
        self.shape_before_flatten = out.shape 
        out = out.reshape(out.shape[0], -1)
        
        logits = self.fc1(out)
        return logits

    def backward(self, loss_grad):
        # 1. FC 层回传
        grad = self.fc1.backward(loss_grad)
        # 2. Reshape 梯度回卷积形状
        grad = grad.reshape(self.shape_before_flatten)
        # 3. ReLU 和 Conv 回传
        grad = self.relu1.backward(grad)
        grad = self.conv1.backward(grad)
        return grad
    
    def save_model(self, save_path):
        param_list = []
        for layer in self.layers:
            if layer.optimizable:
                param_list.append({'W': layer.params['W'], 'b': layer.params['b']})
        with open(save_path, 'wb') as f:
            pickle.dump(param_list, f)

    def load_model(self, save_path):
        with open(save_path, 'rb') as f:
            param_list = pickle.load(f)
        idx = 0
        for layer in self.layers:
            if layer.optimizable:
                layer.params['W'] = param_list[idx]['W']
                layer.params['b'] = param_list[idx]['b']
                idx += 1