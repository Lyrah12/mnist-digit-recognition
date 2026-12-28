"""用 NumPy 批量实现前向传播、手写反向传播及参数更新。"""
import os

# 数值计算使用 4 个线程。
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np


# 限制指数输入范围，稳定计算 Sigmoid 激活。
def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -80, 80)))


# 全连接 BP 网络。
class BPNetwork:
    def __init__(self, sizes=(784, 64, 10), loss="mse", l2=0., seed=2026):
        if loss not in ("mse", "ce"):
            raise ValueError("loss must be 'mse' or 'ce'")
        if not np.isfinite(l2) or l2 < 0:
            raise ValueError("l2 must be finite and nonnegative")
        self.sizes, self.loss, self.l2 = sizes, loss, l2
        rng = np.random.default_rng(seed)
        self.weights = [(rng.standard_normal((a, b)) / np.sqrt(a)).astype(np.float32)
                        for a, b in zip(sizes[:-1], sizes[1:])]
        self.biases = [np.zeros(b, dtype=np.float32) for b in sizes[1:]]

    # 保存各层激活与线性输出，供损失及反向传播使用。
    def forward(self, x):
        activations, logits = [x], []
        for w, b in zip(self.weights, self.biases):
            z = activations[-1] @ w + b
            logits.append(z)
            activations.append(sigmoid(z))
        return activations, logits

    # 计算平均数据损失及只作用于权重的 L2 惩罚。
    def objective(self, x, y, n_train):
        a, z = self.forward(x)
        target = np.eye(10, dtype=np.float32)[y]
        if self.loss == "mse":
            cost = .5 * np.square(a[-1] - target).sum(axis=1).mean()
        else:
            # 对十个独立 Sigmoid 输出的二元交叉熵求和。
            cost = (np.logaddexp(0, z[-1]) - target * z[-1]).sum(axis=1).mean()
        return float(cost + self.l2 / (2 * n_train) *
                     sum(float(np.square(w).sum()) for w in self.weights))

    # 从输出层向前递推误差，对批量内的参数梯度取平均。
    def gradients(self, x, y):
        a, _ = self.forward(x)
        target = np.eye(10, dtype=np.float32)[y]
        delta = a[-1] - target
        if self.loss == "mse":
            delta *= a[-1] * (1 - a[-1])
        gw, gb = [None] * len(self.weights), [None] * len(self.biases)
        for layer in reversed(range(len(self.weights))):
            gw[layer] = a[layer].T @ delta / len(x)
            gb[layer] = delta.mean(axis=0)
            if layer:
                delta = (delta @ self.weights[layer].T) * a[layer] * (1 - a[layer])
        return gw, gb

    # 更新权重和偏置，偏置不施加正则化。
    def update(self, x, y, lr, n_train):
        gw, gb = self.gradients(x, y)
        for i in range(len(self.weights)):
            self.weights[i] -= lr * (gw[i] + self.l2 / n_train * self.weights[i])
            self.biases[i] -= lr * gb[i]

    def predict(self, x):
        return self.forward(x)[0][-1].argmax(axis=1)

    @property
    def parameter_count(self):
        return sum(w.size + b.size for w, b in zip(self.weights, self.biases))
