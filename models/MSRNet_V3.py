import torch
import torch.nn as nn
import torch.nn.functional as F
from .layers import *


class EncoderBlockV2(nn.Module):
    """Encoder block with last ResBlock using attention mechanism"""

    def __init__(self, channels, num_res=8):
        super().__init__()
        layers = [ResBlock(channels, channels) for _ in range(num_res - 1)]
        layers.append(ResBlock(channels, channels))  # 改动点
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class DecoderBlockV2(nn.Module):
    """Decoder block with last ResBlock using attention"""

    def __init__(self, channels, num_res=8):
        super().__init__()
        layers = [ResBlock(channels, channels) for _ in range(num_res - 1)]
        layers.append(ResBlock(channels, channels))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

'''
FeatureEnhancerV2 改为加权融合而不是 concat+卷积。
'''
class FeatureEnhancerV2(nn.Module):
    """Feature Enhancer using weighted addition instead of concat"""

    def __init__(self, channels):
        super().__init__()
        self.weight1 = nn.Parameter(torch.ones(1))
        self.weight2 = nn.Parameter(torch.ones(1))
        self.conv = BasicConv(channels, channels, kernel_size=3, stride=1, relu=True)

    def forward(self, x1, x2):
        fused = self.weight1 * x1 + self.weight2 * x2
        return self.conv(fused)

'''
FeatureFusionV2 引入残差连接，先降维再升维。
'''
class FeatureFusionV2(nn.Module):
    """Feature fusion with residual connection and dimensionality reduction"""

    def __init__(self, out_channels):
        super().__init__()
        self.reduce = BasicConv(3, out_channels // 2, kernel_size=3, stride=1, relu=True)
        self.expand = BasicConv(out_channels // 2, out_channels, kernel_size=3, stride=1, relu=False)
        self.norm = nn.InstanceNorm2d(out_channels, affine=True)
        self.map_x = BasicConv(3, out_channels, kernel_size=1, stride=1, relu=False)

    def forward(self, x):
        x_mapped = self.map_x(x)
        y = self.reduce(x)
        y = self.expand(y)
        return self.norm(y + x_mapped)


class MSRNetV3(nn.Module):
    """Modified MSRNet with multi-path encoder and cross-scale enhancement"""

    def __init__(self, num_res_blocks=8):
        super().__init__()
        base_ch = 32

        # Encoder
        self.enc1 = EncoderBlockV2(base_ch, num_res_blocks)
        self.enc2 = EncoderBlockV2(base_ch * 2, num_res_blocks)
        self.enc3 = EncoderBlockV2(base_ch * 4, num_res_blocks)

        # Feature extractors
        self.feat_ex = nn.ModuleList([
            BasicConv(3, base_ch, 3, stride=1, relu=True),
            BasicConv(base_ch, base_ch * 2, 3, stride=2, relu=True),
            BasicConv(base_ch * 2, base_ch * 4, 3, stride=2, relu=True),
            BasicConv(base_ch * 4, base_ch * 2, 4, stride=2, relu=True, transpose=True),
            BasicConv(base_ch * 2, base_ch, 4, stride=2, relu=True, transpose=True),
            BasicConv(base_ch, 3, 3, stride=1, relu=False)
        ])

        # Decoder
        self.dec3 = DecoderBlockV2(base_ch * 4, num_res_blocks)
        self.dec2 = DecoderBlockV2(base_ch * 2, num_res_blocks)
        self.dec1 = DecoderBlockV2(base_ch, num_res_blocks)

        # Skip connection convs
        self.convs = nn.ModuleList([
            BasicConv(base_ch * 4, base_ch * 2, 1, stride=1, relu=True),
            BasicConv(base_ch * 2, base_ch, 1, stride=1, relu=True)
        ])
        self.convs_out = nn.ModuleList([
            BasicConv(base_ch * 4, 3, 3, stride=1, relu=False),
            BasicConv(base_ch * 2, 3, 3, stride=1, relu=False)
        ])

        # Feature enhancers and fusions
        self.feat_enh1 = FeatureEnhancerV2(base_ch * 4)
        self.feat_enh2 = FeatureEnhancerV2(base_ch * 2)

        self.feat_fuse1 = FeatureFusionV2(base_ch * 4)
        self.feat_fuse2 = FeatureFusionV2(base_ch * 2)

    def forward(self, x):
        # Multi-scale preprocessing
        x2 = F.interpolate(x, scale_factor=0.5)
        x4 = F.interpolate(x2, scale_factor=0.5)

        f2 = self.feat_fuse2(x2)
        f4 = self.feat_fuse1(x4)

        outputs = []

        # 256
        x_ = self.feat_ex[0](x)
        r1 = self.enc1(x_)
        # 128
        z = self.feat_ex[1](r1)
        z = self.feat_enh2(z, f2)
        r2 = self.enc2(z)
        # 64
        z = self.feat_ex[2](r2)
        z = self.feat_enh1(z, f4)
        z = self.enc3(z)

        z = self.dec3(z)
        out4 = self.convs_out[0](z)
        # 128
        z = self.feat_ex[3](z)
        outputs.append(out4 + x4)

        # Cross-scale fusion
        z = torch.cat([z, r2], dim=1)
        z = self.convs[0](z)
        z = self.dec2(z)
        out2 = self.convs_out[1](z)
        # 256
        z = self.feat_ex[4](z)
        outputs.append(out2 + x2)

        # Multi-path skip connection from shallow encoder
        z = torch.cat([z, r1], dim=1)
        z = self.convs[1](z)
        z = self.dec1(z)
        z = self.feat_ex[5](z)
        outputs.append(z + x)

        return outputs


'''
Ablation Module
'''

class FeatureEnhancer_base(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = BasicConv(channels * 2, channels, 3, 1, relu=True)

    def forward(self, x1, x2):
        return self.conv(torch.cat([x1, x2], dim=1))



class FeatureFusion_base(nn.Module):
    """
    Replace FeatureFusionV2:
    simple conv mapping (no residual, no bottleneck)
    """

    def __init__(self, out_channels):
        super().__init__()
        self.conv = BasicConv(3, out_channels, kernel_size=3, stride=1, relu=True)
        self.norm = nn.InstanceNorm2d(out_channels, affine=True)

    def forward(self, x):
        y = self.conv(x)
        return self.norm(y)


class SimplifiedFeatureFusion(nn.Module):
    """Simplified version of FeatureFusionV2 with minimal Conv2d operations"""

    def __init__(self, out_channels):
        super(SimplifiedFeatureFusion, self).__init__()

        # 用 1x1 卷积直接映射输入通道为 out_channels
        self.map_x = nn.Conv2d(3, out_channels, kernel_size=1, stride=1, padding=0)

        # 使用 1x1 卷积来代替 reduce 和 expand 操作
        self.reduce_expand = nn.Conv2d(3, out_channels, kernel_size=1, stride=1, padding=0)

        # 使用 InstanceNorm2d 进行归一化
        self.norm = nn.InstanceNorm2d(out_channels, affine=True)

    def forward(self, x):
        # 通过 map_x 将输入映射到 out_channels
        x_mapped = self.map_x(x)

        # 用 reduce_expand 直接处理输入，通过 1x1 卷积简化降维和扩展
        y = self.reduce_expand(x)

        # 残差连接并进行归一化
        return self.norm(y + x_mapped)

class MSRNetV3_base(nn.Module):
    """
    Ablation backbone:
    - remove multi-scale fusion
    - remove feature enhancer
    - keep encoder-decoder + skip
    """

    def __init__(self, num_res_blocks=8):
        super().__init__()
        base_ch = 32

        # Encoder
        self.enc1 = EncoderBlockV2(base_ch, num_res_blocks)
        self.enc2 = EncoderBlockV2(base_ch * 2, num_res_blocks)
        self.enc3 = EncoderBlockV2(base_ch * 4, num_res_blocks)

        # Feature extractor
        self.feat_ex = nn.ModuleList([
            BasicConv(3, base_ch, 3, stride=1, relu=True),
            BasicConv(base_ch, base_ch * 2, 3, stride=2, relu=True),
            BasicConv(base_ch * 2, base_ch * 4, 3, stride=2, relu=True),
            BasicConv(base_ch * 4, base_ch * 2, 4, stride=2, relu=True, transpose=True),
            BasicConv(base_ch * 2, base_ch, 4, stride=2, relu=True, transpose=True),
            BasicConv(base_ch, 3, 3, stride=1, relu=False)
        ])

        # Decoder
        self.dec3 = DecoderBlockV2(base_ch * 4, num_res_blocks)
        self.dec2 = DecoderBlockV2(base_ch * 2, num_res_blocks)
        self.dec1 = DecoderBlockV2(base_ch, num_res_blocks)

        # Skip convs
        self.convs = nn.ModuleList([
            BasicConv(base_ch * 4, base_ch * 2, 1, stride=1, relu=True),
            BasicConv(base_ch * 2, base_ch, 1, stride=1, relu=True)
        ])

        self.convs_out = nn.ModuleList([
            BasicConv(base_ch * 4, 3, 3, stride=1, relu=False),
            BasicConv(base_ch * 2, 3, 3, stride=1, relu=False)
        ])

        self.feat_enh1 = FeatureEnhancer_base(base_ch * 4)
        self.feat_enh2 = FeatureEnhancer_base(base_ch * 2)

        # self.feat_enh1 = FeatureEnhancerV2(base_ch * 4)
        # self.feat_enh2 = FeatureEnhancerV2(base_ch * 2)

        # self.feat_fuse1 = SimplifiedFeatureFusion(base_ch * 4)
        # self.feat_fuse2 = SimplifiedFeatureFusion(base_ch * 2)

        self.feat_fuse1 = FeatureFusionV2(base_ch * 4)
        self.feat_fuse2 = FeatureFusionV2(base_ch * 2)

    def forward(self, x):
        x2 = F.interpolate(x, scale_factor=0.5)
        x4 = F.interpolate(x2, scale_factor=0.5)

        f2 = self.feat_fuse2(x2)
        f4 = self.feat_fuse1(x4)

        outputs = []

        # 256
        x_ = self.feat_ex[0](x)
        r1 = self.enc1(x_)
        # 128
        z = self.feat_ex[1](r1)
        z = self.feat_enh2(z, f2)
        # z = self.feat_enh2(z)
        r2 = self.enc2(z)
        # 64
        z = self.feat_ex[2](r2)
        z = self.feat_enh1(z, f4)
        # z = self.feat_enh1(z)
        z = self.enc3(z)

        z = self.dec3(z)
        out4 = self.convs_out[0](z)
        # 128
        z = self.feat_ex[3](z)
        outputs.append(out4 + x4)

        # Cross-scale fusion
        z = torch.cat([z, r2], dim=1)
        z = self.convs[0](z)
        z = self.dec2(z)
        out2 = self.convs_out[1](z)
        # 256
        z = self.feat_ex[4](z)
        outputs.append(out2 + x2)

        # Multi-path skip connection from shallow encoder
        z = torch.cat([z, r1], dim=1)
        z = self.convs[1](z)
        z = self.dec1(z)
        z = self.feat_ex[5](z)
        outputs.append(z + x)

        return outputs


def build_net_v3(num_res_blocks=8):
    return MSRNetV3(num_res_blocks)
    # return MSRNetV3_base(num_res_blocks)

