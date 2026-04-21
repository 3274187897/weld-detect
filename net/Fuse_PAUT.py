import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
import torchvision.models as models

import ResNet
from ResNet import resnet18, resnet50
from mobilenetv3 import MobileNetV3_Small
from MobileNetV2 import MobileNetV2

from att.CBAM import ChannelAttention, SpatialAttention


class Fuse_PAUT(nn.Module):
    def __init__(
            self,
            num_classes: int = 4,
            int_feat_dim=1
    ) -> None:
        super().__init__()

        # self.model_s = resnet50()
        # self.model_s = resnet50(att='cbam')
        # self.model_s = resnet18(att='se')
        # self.model_s = resnet18(att='sa')
        self.img_feat_dim = 512  # ResNet50输出维度

        self.model_s = resnet18()
        self.model_s.load_state_dict(torch.load('./weights/resnet18_v1.pth'), strict=False)

        # 整数特征处理
        self.int_feat_fc = nn.Sequential(
            nn.Linear(int_feat_dim, 128),  # 扩展维度
            nn.BatchNorm1d(128),  # 新增批归一化
            nn.ReLU(),
            nn.Linear(128, self.img_feat_dim)  # 对齐图像特征维度
        )

        # 特征融合与分类
        self.fusion_fc = nn.Sequential(
            nn.Linear(self.img_feat_dim * 2, 256),  # 拼接后1024->256
            nn.ReLU(),
            nn.Dropout(0.3),  # 适当降低dropout
            nn.Linear(256, num_classes)
        )

        self.fc = nn.Linear(512, num_classes)

    def forward(self, x_s: Tensor, int_feat: Tensor) -> Tensor:

        img_feat = self.model_s(x_s)

        # 处理整数特征
        int_feat = int_feat.float().view(-1, 1)  # 显式转换为(batch_size, 1)
        int_feat = self.int_feat_fc(int_feat)  # (batch_size, 512)

        # 特征拼接融合
        fused_feat = torch.cat([img_feat , int_feat], dim=1)

        # 最终分类
        return self.fusion_fc(fused_feat)


# Spatial Transformer Network (STN) 模块
class SpatialTransformer(nn.Module):
    def __init__(self):
        super(SpatialTransformer, self).__init__()

        # STN 通过一个小网络预测变换矩阵
        self.localization = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=7, stride=2, padding=3),  # 输入是RGB图像，使用2D卷积
            nn.ReLU(True),
            nn.Conv2d(32, 64, kernel_size=5, stride=2, padding=2),
            nn.ReLU(True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(True),
            nn.AdaptiveAvgPool2d(1)  # 输出为一个1x1的图像
        )

        # 变换矩阵的回归层
        self.fc_loc = nn.Sequential(
            nn.Linear(128, 50),
            nn.ReLU(True),
            nn.Linear(50, 6)  # 2D仿射变换矩阵（3x2），用6个参数来表示
        )

        # 初始化变换矩阵
        self.init_weights()

    def init_weights(self):
        # 初始化仿射变换矩阵
        self.fc_loc[2].weight.data.zero_()
        self.fc_loc[2].bias.data.copy_(torch.tensor([1, 0, 0, 0, 1, 0], dtype=torch.float))

    def forward(self, x):
        # 计算变换矩阵
        x_loc = self.localization(x)
        x_loc = x_loc.view(x_loc.size(0), -1)
        theta = self.fc_loc(x_loc)

        # 将theta转为3x2的仿射变换矩阵
        theta = theta.view(-1, 2, 3)

        # 对输入图像应用变换
        grid = F.affine_grid(theta, x.size(), align_corners=False)
        x = F.grid_sample(x, grid, align_corners=False)

        return x


class Fuse_PAUT1(nn.Module):
    def __init__(self, att=None):
        super(Fuse_PAUT, self).__init__()

        # STN 模块
        self.stn = SpatialTransformer()

        # 主网络（以 ResNet18 为例）
        # self.resnet = resnet18(att='ca')
        self.resnet = resnet18()
        # self.resnet = resnet18(att=att)
        self.resnet.load_state_dict(torch.load('./weights/resnet18_v1.pth'), strict=False)

        # self.resnet.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)  # 修改输入通道数为 1

        self.fc = nn.Linear(512, 4)

    def forward(self, x):
        # 应用 STN
        x = self.stn(x)

        # 通过 ResNet
        x = self.resnet(x)

        # 通过分类层
        x = self.fc(x)
        return x


if __name__ == '__main__':
    model = Fuse_PAUT()

    print(model.features)
    total_params = sum(p.numel() for p in model.parameters())
    print("================================================================")
    print(f"Total Parameters: {total_params}")
    print("================================================================")
