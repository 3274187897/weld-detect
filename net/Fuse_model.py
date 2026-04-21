import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
import torchvision.models as models

import ResNet
from ResNet import resnet18
from mobilenetv3 import MobileNetV3_Small
from MobileNetV2 import MobileNetV2

from att.CBAM import ChannelAttention, SpatialAttention


class CrossAttention(nn.Module):
    def __init__(self, in_channels):
        super(CrossAttention, self).__init__()
        self.query = nn.Linear(in_channels, in_channels)
        self.key = nn.Linear(in_channels, in_channels)
        self.value = nn.Linear(in_channels, in_channels)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x1, x2):
        query = self.query(x1)
        key = self.key(x2)
        value = self.value(x2)
        attention_weights = self.softmax(torch.matmul(query, key.transpose(-2, -1)))
        out = torch.matmul(attention_weights, value)
        return out + x1


class Fuse_model(nn.Module):
    def __init__(
        self,
        num_classes: int = 2,
    ) -> None:
        super().__init__()

        self.model_s = resnet18()
        # self.model_s = resnet18(att='sa')
        self.model_s.load_state_dict(torch.load('./weights/resnet18_v1.pth'), strict=False)

        # self.model_a = resnet18()
        # self.model_a = resnet18(att='ca')
        # self.model_a.load_state_dict(torch.load('./weights/resnet18_v1.pth'), strict=False)
        # self.model_a = MobileNetV2()
        # self.model_a.load_state_dict(torch.load('./weights/mobilenet_v2_v1.pth'), strict=False)

        # self.linear = nn.Linear(1280, 512)
        # self.att = CrossAttention(in_channels=512)
        # self.alpha = nn.Parameter(torch.tensor(0.8))
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu1 = nn.ReLU(inplace=True)
        self.maxpool1 = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.conv2 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn2 = nn.BatchNorm2d(64)
        self.relu2 = nn.ReLU(inplace=True)
        self.maxpool2 = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.fuse_conv = nn.Conv2d(128, 64, kernel_size=7, stride=2, padding=3, bias=False)

        self.fc = nn.Linear(512, num_classes)

    def forward(self, x_s: Tensor, x_a: Tensor) -> Tensor:
        # x1 = self.model_s(x_s)
        # x2 = self.model_a(x_a)
        # x2 = self.linear(x2)

        x1 = self.conv1(x_s)
        x1 = self.bn1(x1)
        x1 = self.relu1(x1)
        x1 = self.maxpool1(x1)

        x2 = self.conv2(x_a)
        x2 = self.bn2(x2)
        x2 = self.relu2(x2)
        x2 = self.maxpool2(x2)

        x = torch.cat((x1, x2), dim=1)
        # x = self.att(x1, x2)
        # x = self.alpha * x1 + (1 - self.alpha) * x2

        x = self.fuse_conv(x)

        x = self.model_s(x)

        x = self.fc(x)
        return x


if __name__ == '__main__':
    model = Fuse_model()

    print(model.features)
    total_params = sum(p.numel() for p in model.parameters())
    print("================================================================")
    print(f"Total Parameters: {total_params}")
    print("================================================================")