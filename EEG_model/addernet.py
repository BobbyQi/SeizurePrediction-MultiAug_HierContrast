import torch.nn as nn
import torch
from EEG_model import adder


def conv3x3(in_planes, out_planes, stride=(1,1)):
    " 3x3 convolution with padding "
    return adder.adder2d(in_planes, out_planes, kernel_size=(3,3), stride=stride, padding=(1,1), bias=False)


def conv(in_planes, out_planes, kernel_size, stride=1, padding=0, bias=False):
    return adder.adder2d(in_planes, out_planes, kernel_size=kernel_size, stride=stride, padding=padding, bias=bias)


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, kernel_size, stride=1, padding=0, bias=False, downsample=None):
        super(BasicBlock, self).__init__()
        self.conv1 = conv(inplanes,planes, kernel_size=kernel_size, stride=stride, padding=padding, bias=bias)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.relu(out)

        return out


class AddNet(nn.Module):

    def __init__(self, block, layers, num_classes=2):
        super(AddNet, self).__init__()
        self.inplanes = 16
        self.conv1 = nn.Conv2d(1, 16, kernel_size=(21,1), stride=(1,1), padding=(10,0))
        self.bn1 = nn.BatchNorm2d(16)
        self.mp1 = nn.MaxPool2d((8,1))
        self.relu = nn.ReLU(inplace=True)
        self.mp2 = nn.MaxPool2d((4, 1))
        self.layer1 = self._make_layer(block, 16, layers[0], kernel_size=(11,1), stride=(1,1), padding=(5,0))
        self.layer2 = self._make_layer(block, 32, layers[1], kernel_size=(5,5), stride=(2,2), padding=(2,2))
        self.layer3 = self._make_layer(block, 64, layers[2], kernel_size=(5,5), stride=(2,2), padding=(2,2))
        self.avgpool = nn.AdaptiveAvgPool2d((1,1))

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight)
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

    def _make_layer(self, block, planes, blocks, kernel_size, stride=(1,1), padding=(0,0), bias=False):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                adder.adder2d(self.inplanes, planes * block.expansion, kernel_size=(1,1), stride=stride, bias=False),
                nn.BatchNorm2d(planes * block.expansion)
            )

        layers = []
        layers.append(block(inplanes=self.inplanes, planes=planes, kernel_size=kernel_size, stride=stride, padding=padding, bias=bias, downsample=downsample))
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(inplanes=self.inplanes, planes=planes, kernel_size=kernel_size, stride=stride, padding=padding, bias=bias, downsample=downsample))

        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.mp1(x)

        x = self.layer1(x)
        x = self.mp2(x)
        x = self.layer2(x)
        x = self.layer3(x)


        x = self.avgpool(x)

        return x.view(x.size(0), -1)


def AdderNet(**kwargs):
    return AddNet(BasicBlock, [1, 1, 1], **kwargs)


if __name__=='__main__':
    model = AdderNet()
    model.eval()
    print(model)
    input = torch.randn(32,1,1024,22)
    y = model(input)
    print(y)
