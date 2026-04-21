import torch
import torch.nn as nn
import torch.nn.functional as F


class MyAttention(nn.Module):
    def __init__(self, c1, in_planes=64):
        super(MyAttention, self).__init__()
        self.f1 = nn.Conv2d(c1, in_planes, kernel_size=3, stride=1, padding=1)
        self.relu = nn.ReLU()
        self.f2 = nn.Conv2d(in_planes, 1, kernel_size=3, stride=1, padding=1)
        # self.up_sample_layer = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.relu(self.f1(x))
        x = self.relu(self.f2(x))
        x = self.pool(x)
        return self.sigmoid(x)


class MyFuse(nn.Module):
    def __init__(self, inplanes=64):
        super(MyFuse, self).__init__()
        self.conv = nn.Conv2d(3, inplanes, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn = nn.BatchNorm2d(inplanes)
        self.relu = nn.ReLU(inplace=True)
        self.fuse_layer = nn.Conv2d(in_channels=inplanes * 2, out_channels=inplanes, kernel_size=1)

    def forward(self, x, after):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)

        # print('x.shape', x.shape)
        fuse = torch.cat((x, after), dim=1)
        # 打乱
        # batchsize, channels, height, width = fuse.size()
        # groups = 2
        # channels_per_group = int(channels / groups)
        # fuse = fuse.view(batchsize, groups, channels_per_group, height, width)
        # fuse = fuse.transpose(1, 2).contiguous()
        # fuse = fuse.view(batchsize, -1, height, width)
        # print('fuse.shape', fuse.shape)
        # 通道平均池化合并
        fuse = self.fuse_layer(fuse)
        # print('fuse_layer.shape', fuse.shape)
        return fuse

