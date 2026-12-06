"""DAEST 的 EEG 主干(Dynamic-Attention-based EEG State Transition,RunminGan1218/DAEST)。

主干代码取自官方仓库 model/models.py 的 Conv_att_simple_new(只去掉了仅服务于对比学习的 stratified_layerNorm
和投影头 projector),结构不变:
    时间卷积 timeConv -> 4 路不同膨胀率(dilation)的"多尺度空间卷积" msConv1..4(跨全部通道)
    -> 动态注意力 DyA: att_conv(因果, 分组) -> att_pool(因果平均) -> att_pointConv(1x1) -> softmax(沿通道维)
    -> out = att * relu(out),得到特征 [B, 256, 1, T]  (256 = n_timeFilters * n_msFilters * 4)
官方做法: 先用对比学习预训练主干,再取特征(沿时间平均)喂给 MLP [128, 64](dropout 0.1)。
这里是"纯监督、从头端到端训练"的基线:主干特征 -> 沿时间平均 -> BatchNorm1d(对应官方对特征做的训练集标准化)
-> MLP [128, 64] -> 分类。DAEST 的参数是为 125 Hz 采样率给的,换采样率要按比例缩放(见入口脚本里的注释)。
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class DAESTBackbone(nn.Module):
    def __init__(self, n_chans, n_timeFilters=16, timeFilterLen=30, n_msFilters=4, msFilter_timeLen=3,
                 dilation_array=(1, 3, 6, 12), seg_att=15, activ="softmax", temp=1.0, has_att=True):
        super().__init__()
        self.msFilter_timeLen = msFilter_timeLen
        self.activ, self.temp, self.has_att = activ, temp, has_att
        self.dilation_array = np.array(dilation_array)
        self.seg_att = seg_att
        self.timeConv = nn.Conv2d(1, n_timeFilters, (1, timeFilterLen), padding=(0, (timeFilterLen - 1) // 2))
        d = self.dilation_array
        self.msConv1 = nn.Conv2d(n_timeFilters, n_timeFilters * n_msFilters, (n_chans, msFilter_timeLen), groups=n_timeFilters)
        self.msConv2 = nn.Conv2d(n_timeFilters, n_timeFilters * n_msFilters, (n_chans, msFilter_timeLen), dilation=(1, int(d[1])), groups=n_timeFilters)
        self.msConv3 = nn.Conv2d(n_timeFilters, n_timeFilters * n_msFilters, (n_chans, msFilter_timeLen), dilation=(1, int(d[2])), groups=n_timeFilters)
        self.msConv4 = nn.Conv2d(n_timeFilters, n_timeFilters * n_msFilters, (n_chans, msFilter_timeLen), dilation=(1, int(d[3])), groups=n_timeFilters)
        self.out_dim = n_timeFilters * n_msFilters * 4
        self.att_conv = nn.Conv2d(self.out_dim, self.out_dim, (1, seg_att), groups=self.out_dim)
        self.att_pool = nn.AvgPool2d((1, seg_att), stride=1)
        self.att_pointConv = nn.Conv2d(self.out_dim, self.out_dim, (1, 1))

    def forward(self, x):                                   # x: [B, 1, C, T]
        out = self.timeConv(x)
        p = self.dilation_array * (self.msFilter_timeLen - 1)
        pads = [(int(q // 2), int(q - q // 2)) for q in p]
        o1 = self.msConv1(F.pad(out, pads[0], "constant", 0))
        o2 = self.msConv2(F.pad(out, pads[1], "constant", 0))
        o3 = self.msConv3(F.pad(out, pads[2], "constant", 0))
        o4 = self.msConv4(F.pad(out, pads[3], "constant", 0))
        out = torch.cat((o1, o2, o3, o4), 1)                 # [B, dims, 1, T']
        if self.has_att:
            a = F.relu(self.att_conv(F.pad(out, (self.seg_att - 1, 0), "constant", 0)))
            a = self.att_pool(F.pad(a, (self.seg_att - 1, 0), "constant", 0))
            a = self.att_pointConv(a)
            if self.activ == "relu":
                a = F.relu(a)
            elif self.activ == "softmax":
                a = F.softmax(a / self.temp, dim=1)
            elif self.activ == "sigmoid":
                a = torch.sigmoid(a)
            out = a * F.relu(out)
        else:
            out = F.relu(out)
        return out


class DAESTClassifier(nn.Module):
    def __init__(self, n_chans, n_times, n_classes, head_hidden=(128, 64), head_dropout=0.1, **backbone_kwargs):
        super().__init__()
        backbone_kwargs.pop("name", None)
        self.backbone = DAESTBackbone(n_chans, **backbone_kwargs)
        d = self.backbone.out_dim
        self.feat_bn = nn.BatchNorm1d(d)
        layers, last = [], d
        for h in head_hidden:
            layers += [nn.Linear(last, h), nn.ReLU(), nn.Dropout(head_dropout)]
            last = h
        layers.append(nn.Linear(last, n_classes))
        self.head = nn.Sequential(*layers)
        self.feat_dim = d

    def forward(self, x):
        if x.dim() == 3:
            x = x.unsqueeze(1)
        f = self.backbone(x).mean(dim=(2, 3))                # 沿(长度为 1 的)空间轴和时间轴平均 -> [B, dims]
        return self.head(self.feat_bn(f))
