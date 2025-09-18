import torch
import torch.nn.functional as F
from .local_timm.norm import LayerNorm2d

class ConvBlock(torch.nn.Module):
    def __init__(self, in_planes, out_planes, kernel_size, stride, padding):
        super(ConvBlock, self).__init__()

        self.conv1 = torch.nn.Conv2d(
            in_planes,
            out_planes,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            padding_mode="zeros",
            bias=False,
        )

        self.conv2 = torch.nn.Conv2d(
            out_planes, out_planes, kernel_size=3, stride=1, padding=1, bias=False
        )

        self.relu = torch.nn.LeakyReLU(negative_slope=0.1, inplace=False)

        self.norm1 = LayerNorm2d(out_planes)

        self.norm2 = LayerNorm2d(out_planes)

    def forward(self, x):

        x = self.relu(self.norm1(self.conv1(x)))
        x = self.relu(self.norm2(self.conv2(x)))

        return x

class FeatureBlock(torch.nn.Module):
    def __init__(self, in_planes, out_planes, kernel_size, stride, padding):
        super(FeatureBlock, self).__init__()

        self.conv1 = torch.nn.Conv2d(
            in_planes,
            out_planes,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            padding_mode="zeros",
            bias=False,
        )

        self.conv2 = torch.nn.Conv2d(
            out_planes, out_planes, kernel_size=3, stride=1, padding=1, bias=False
        )

        self.relu = torch.nn.LeakyReLU(negative_slope=0.1, inplace=False)

        self.norm1 = LayerNorm2d(out_planes)

    def forward(self, x):
        x = self.relu(self.norm1(self.conv1(x)))
        x = self.conv2(x)
        return x
    

class FirstConvBlock(torch.nn.Module):
    def __init__(self, in_planes, out_planes, kernel_size, stride, padding):
        super(FirstConvBlock, self).__init__()

        self.conv1 = torch.nn.Conv2d(
            in_planes,
            80,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            padding_mode="zeros",
            bias=False,
        )

        self.conv2 = torch.nn.Conv2d(
            80, out_planes, kernel_size=5, stride=2, padding=2, bias=False
        )

        self.relu = torch.nn.LeakyReLU(negative_slope=0.1, inplace=False)

        self.norm1 = LayerNorm2d(80)

        self.norm2 = LayerNorm2d(out_planes)

    def forward(self, x):

        x = self.relu(self.norm1(self.conv1(x)))
        x = self.relu(self.norm2(self.conv2(x)))

        return x


class Encoder(torch.nn.Module):
    def __init__(
        self
    ):
        super(Encoder, self).__init__()
        self.block_1 = FirstConvBlock(
            3, 224, kernel_size=7, stride=2, padding=3
        )
        self.upfeature_block = ConvBlock(
            64, 128, kernel_size=5, stride=2, padding=2
        )
        self.pkencoder = ConvBlock(128, 128, 3, 2, 1)
        self.feature_unit = FeatureBlock(128, 192, 3, 1, 1)
        self.layer_num = 2
        
    def forward(self, img):
        x = self.block_1(img)
        
        x, x_down_1, upsample_feature = torch.split(
               x, [128, 32, 64], dim=1
            )
        x_down_1 = F.avg_pool2d(x_down_1, kernel_size=2, stride=2)
        
        upsample_feature = self.upfeature_block(upsample_feature)
        
        feature_pyramid = []
        
        x = self.pkencoder(x)
        feature_pyramid.insert(0, self.feature_unit(x))
        x, x_down_2 = torch.split(
            x, [96, 32], dim=1
            )
        x_down_2 = F.avg_pool2d(x_down_2, kernel_size=2, stride=2)
        
        for layer in range(self.layer_num):
            if layer%2==0:
                x = self.pkencoder(torch.cat([x, x_down_1], dim=1))
                feature_pyramid.insert(0, self.feature_unit(x))
                if layer>=self.layer_num-2:
                    x = x[:,:96,...]
                else:
                    x, x_down_1 = torch.split(x, [96, 32], dim=1)
                    x_down_1 = F.avg_pool2d(x_down_1, kernel_size=2, stride=2)
            else:
                x = self.pkencoder(torch.cat([x, x_down_2], dim=1))
                feature_pyramid.insert(0, self.feature_unit(x))
                if layer>=self.layer_num-2:
                    x = x[:,:96,...]
                else:
                    x, x_down_2 = torch.split(x, [96, 32], dim=1)
                    x_down_2 = F.avg_pool2d(x_down_2, kernel_size=2, stride=2)
        return upsample_feature, feature_pyramid