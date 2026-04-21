import torch
import torch.nn as nn
import torch.nn.functional as F


# 通道注意力模块
class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.f1 = nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False)
        self.relu = nn.ReLU()
        self.f2 = nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.f2(self.relu(self.f1(self.avg_pool(x))))
        max_out = self.f2(self.relu(self.f1(self.max_pool(x))))
        out = self.sigmoid(avg_out + max_out)
        return out


# 空间注意力模块
class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv(x)
        return self.sigmoid(x)


class MY_ATT1(nn.Module):
    # Standard convolution
    def __init__(self, c1):
        super(MY_ATT1, self).__init__()
        self.ca = ChannelAttention(c1)
        self.sa = SpatialAttention()
        self.att = Fuse_ATT()

    def forward(self, x, target_shape):
        x = self.ca(x) * x
        x = self.sa(x) * x
        return x


class MY_ATT(nn.Module):
    # Standard convolution
    def __init__(self, c1):
        super(MY_ATT, self).__init__()
        self.conv1 = nn.Conv2d(1, c1, kernel_size=7, stride=2, padding=3, bias=False)
        self.conv2 = nn.Conv2d(c1 * 2, c1, 7, padding=3, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x, conv_x):
        n, c, h, w = x.shape
        x = F.adaptive_avg_pool2d(x, (h // 4, w // 4))

        N, C, H, W = x.shape
        block_size = int(H / 16) * 2 + 1
        # Parameters for adaptive threshold
        half_block = block_size // 2
        pad = half_block
        avg_out = torch.mean(x, dim=1, keepdim=True)
        C1 = torch.mean(avg_out).float() / 10
        # Apply padding to handle border cases
        x_padded = F.pad(avg_out, (pad, pad, pad, pad), mode='reflect')
        # Prepare to compute local mean
        kernel_size = block_size
        kernel = torch.ones((1, 1, kernel_size, kernel_size), dtype=torch.float32, device=x.device) / (
                kernel_size * kernel_size)
        # 计算局部均值
        local_mean = F.conv2d(x_padded, kernel, stride=1, padding=0)
        threshold = local_mean - C1
        # Create binary mask
        mask = (avg_out < threshold).float()

        mask_feature = self.conv1(mask)
        # 自适应最大池化，调整掩膜的尺寸以匹配conv_x
        mask_feature = F.adaptive_max_pool2d(mask_feature, conv_x.shape[2:])
        out = self.conv2(torch.cat([mask_feature, conv_x], dim=1))

        return out


if __name__ == '__main__':
    x = torch.randn(2, 3, 2, 2)  # Batch size of 1, 64 channels, 128x128 image
    avg_pool = nn.AdaptiveAvgPool2d(1)
    x = avg_pool(x)
    print(x.shape)
    print(x)
    min_channel_index = torch.argmin(x, dim=1)
    print(min_channel_index)
    print(min_channel_index.shape)
    for i in range(min_channel_index.shape[0]):
        y = min_channel_index[i][0][0]
        print(y)
        print(x[i, y, :, :].shape)