import torch
import torch.nn as nn
import torch.nn.functional as F

# SEBlock 模块
class SEBlock(nn.Module):
    def __init__(self, in_channels, reduction=16):
        super(SEBlock, self).__init__()
        self.fc1 = nn.Linear(in_channels, in_channels // reduction, bias=False)
        self.fc2 = nn.Linear(in_channels // reduction, in_channels, bias=False)

    def forward(self, x):
        b, c, _, _ = x.size()
        avg_pool = torch.mean(x, dim=[2, 3])
        scale = torch.sigmoid(self.fc2(F.relu(self.fc1(avg_pool)))).view(b, c, 1, 1)
        return x * scale

# EEGNet2 模型
class EEGNet2(nn.Module):
    def __init__(self, num_classes=2, dropout_rate=0.25):
        super(EEGNet2, self).__init__()

        # 第一层卷积
        self.conv1 = nn.Conv2d(1, 16, kernel_size=(128, 18), padding=(64, 0), bias=False)
        self.batchnorm1 = nn.BatchNorm2d(16)

        # 深度卷积和逐点卷积
        self.depthwiseConv = nn.Conv2d(16, 16, kernel_size=(1, 1), groups=16, bias=False)
        self.pointwiseConv = nn.Conv2d(16, 32, kernel_size=(1, 1), bias=False)
        self.batchnorm2 = nn.BatchNorm2d(32)
        self.dropout1 = nn.Dropout(dropout_rate)

        # 分离卷积
        self.separableConv1 = nn.Conv2d(32, 32, kernel_size=(1, 8), padding=(0, 4), bias=False)
        self.batchnorm3 = nn.BatchNorm2d(32)

        # SE 块
        self.seblock = SEBlock(32)

        # 全局池化
        self.global_pooling = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout2 = nn.Dropout(dropout_rate)

        # 全连接层，输入维度为 32
        self.fc = nn.Linear(32, num_classes)

    def forward(self, x, mode='classifier'):
        # 第一层卷积
        x = F.elu(self.batchnorm1(self.conv1(x)))

        # 深度卷积和逐点卷积
        x = self.depthwiseConv(x)
        x = F.elu(self.batchnorm2(self.pointwiseConv(x)))
        x = self.dropout1(x)

        # 分离卷积
        x = F.elu(self.batchnorm3(self.separableConv1(x)))

        # SE 块
        x = self.seblock(x)

        # 全局池化
        x = self.global_pooling(x)

        # 展平
        x = x.view(x.size(0), -1)

        # Dropout 和全连接层
        x = self.dropout2(x)
        if mode == 'classifier':
            x = self.fc(x)
        return x