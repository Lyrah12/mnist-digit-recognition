"""两层卷积分类器与训练阶段的随机平移增强。"""
import torch
from torch import nn
from torch.nn import functional as F


class SmallCNN(nn.Module):
    def __init__(self, activation="relu", dropout=0.):
        super().__init__()
        if activation not in ("relu", "sigmoid"):
            raise ValueError("activation must be 'relu' or 'sigmoid'")
        act = nn.ReLU if activation == "relu" else nn.Sigmoid
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), act(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), act(), nn.MaxPool2d(2))
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(32 * 7 * 7, 64),
                                        act(), nn.Dropout(dropout), nn.Linear(64, 10))
        # 两种激活配置采用相同的 Xavier 初始化和零偏置。
        for layer in self.modules():
            if isinstance(layer, (nn.Conv2d, nn.Linear)):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, x):
        return self.classifier(self.features(x))


# 各图像独立采样整数位移，边缘用零填充。
def random_translation(x, generator, max_shift=2):
    b, _, h, w = x.shape
    padded = F.pad(x, (max_shift,) * 4)
    shifts = torch.randint(0, 2 * max_shift + 1, (b, 2),
                           generator=generator, device=x.device)
    rows = torch.arange(h, device=x.device)[None, :, None] + shifts[:, 0, None, None]
    cols = torch.arange(w, device=x.device)[None, None, :] + shifts[:, 1, None, None]
    indices = torch.arange(b, device=x.device)[:, None, None]
    return padded[indices, 0, rows, cols][:, None]
