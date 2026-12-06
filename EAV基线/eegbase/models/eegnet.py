"""EEGNet (Lawhern et al., 2018, J. Neural Eng. 15:056013) 的 PyTorch 实现。

输入 [B, C, T](通道, 时间)或 [B, 1, C, T],直接吃预处理后的波形,输出 logits [B, n_classes]。
结构: 时间卷积(学频率滤波器) -> 深度空间卷积(每个滤波器各自学空间模式) -> 可分离卷积 -> 全连接。
max-norm 约束(depthwise 权重 <= 1, 全连接权重 <= 0.25)通过 apply_constraints() 在每次 optimizer.step() 后施加。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class EEGNet(nn.Module):
    def __init__(self, n_chans, n_times, n_classes, F1=8, D=2, F2=16, kernel_length=64, sep_kernel=16,
                 pool1=4, pool2=8, dropout=0.5, depthwise_max_norm=1.0, dense_max_norm=0.25, **_unused):
        super().__init__()
        self.conv1 = nn.Conv2d(1, F1, (1, kernel_length), padding="same", bias=False)
        self.bn1 = nn.BatchNorm2d(F1)
        self.depthwise = nn.Conv2d(F1, F1 * D, (n_chans, 1), groups=F1, bias=False)
        self.bn2 = nn.BatchNorm2d(F1 * D)
        self.pool1 = nn.AvgPool2d((1, pool1))
        self.drop1 = nn.Dropout(dropout)
        self.sep_depth = nn.Conv2d(F1 * D, F1 * D, (1, sep_kernel), groups=F1 * D, padding="same", bias=False)
        self.sep_point = nn.Conv2d(F1 * D, F2, (1, 1), bias=False)
        self.bn3 = nn.BatchNorm2d(F2)
        self.pool2 = nn.AvgPool2d((1, pool2))
        self.drop2 = nn.Dropout(dropout)
        self.depthwise_max_norm = depthwise_max_norm
        self.dense_max_norm = dense_max_norm
        with torch.no_grad():
            was = self.training
            self.eval()
            feat_dim = self._features(torch.zeros(2, 1, n_chans, n_times)).shape[1]
            self.train(was)
        self.feat_dim = feat_dim
        self.classifier = nn.Linear(feat_dim, n_classes)

    def _features(self, x):
        x = self.bn1(self.conv1(x))
        x = self.drop1(self.pool1(F.elu(self.bn2(self.depthwise(x)))))
        x = self.sep_point(self.sep_depth(x))
        x = self.drop2(self.pool2(F.elu(self.bn3(x))))
        return x.flatten(1)

    def forward(self, x):
        if x.dim() == 3:
            x = x.unsqueeze(1)
        return self.classifier(self._features(x))

    @torch.no_grad()
    def apply_constraints(self):
        if self.depthwise_max_norm:
            self.depthwise.weight.data = torch.renorm(self.depthwise.weight.data, p=2, dim=0,
                                                       maxnorm=self.depthwise_max_norm)
        if self.dense_max_norm:
            self.classifier.weight.data = torch.renorm(self.classifier.weight.data, p=2, dim=0,
                                                        maxnorm=self.dense_max_norm)
