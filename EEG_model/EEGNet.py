import torch
import torch.nn as nn
import torch.nn.functional as F
class EEGNet(nn.Module):
    def __init__(self, num_classes=2, dropout_rate=0.25, channels=1, samples=128):
        super(EEGNet, self).__init__()

        # 卷积层
        self.conv1 = nn.Conv2d(1, 16, kernel_size=(1, 64), padding=(0, 32), bias=False)
        self.batchnorm1 = nn.BatchNorm2d(16)

        self.depthwiseConv = nn.Conv2d(16, 32, kernel_size=(channels, 1), groups=16, bias=False)
        self.batchnorm2 = nn.BatchNorm2d(32)
        self.dropout1 = nn.Dropout(dropout_rate)

        self.separableConv1 = nn.Conv2d(32, 32, kernel_size=(1, 16), padding=(0, 8), bias=False)
        self.batchnorm3 = nn.BatchNorm2d(32)
        self.separableConv2 = nn.Conv2d(32, 32, kernel_size=(1, 16), padding=(0, 8), bias=False)
        self.batchnorm4 = nn.BatchNorm2d(32)

        self.pooling = nn.AvgPool2d(kernel_size=(1, 8))
        self.dropout2 = nn.Dropout(dropout_rate)

        # 修改全连接层输入大小为 65536
        self.fc = nn.Linear(65536, num_classes)

    def forward(self, x, mode='classifier'):
        x = self.conv1(x)
        x = self.batchnorm1(x)
        x = F.elu(x)

        x = self.depthwiseConv(x)
        x = self.batchnorm2(x)
        x = F.elu(x)
        x = self.dropout1(x)

        x = self.separableConv1(x)
        x = self.batchnorm3(x)
        x = F.elu(x)

        x = self.separableConv2(x)
        x = self.batchnorm4(x)
        x = F.elu(x)

        x = self.pooling(x)
        x = self.dropout2(x)

        # 展平卷积层的输出
        x = torch.flatten(x, 1)

        if mode == 'classifier':
            x = self.fc(x)  # 确保输入到全连接层时维度正确
            return x
        else:
            return x