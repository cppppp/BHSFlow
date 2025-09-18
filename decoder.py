import torch
import torch.nn as nn
import torch.nn.functional as F

from .local_timm.norm import LayerNorm2d
from .next1d import NeXt1DBlock


class ConvBlock(torch.nn.Module):
    def __init__(self, in_planes, out_planes, kernel_size, stride, padding):
        super(ConvBlock, self).__init__()

        self.conv = nn.Conv2d(
            in_planes,
            out_planes,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding
        )
        self.relu = torch.nn.LeakyReLU(negative_slope=0.1, inplace=False)

    def forward(self, x):
        return self.relu(self.conv(x))

class LayerNorm2d(nn.LayerNorm):
    """LayerNorm for channels of '2D' spatial NCHW tensors"""

    def __init__(self, num_channels, eps=1e-6, affine=True):
        super().__init__(num_channels, eps=eps, elementwise_affine=affine)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 3, 1)
        x = F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        x = x.permute(0, 3, 1, 2)
        return x
    
class UpdateBlock(torch.nn.Module):
    def __init__(
        self, 
        iter_context_dim = 64, 
        inter_dim = 160
    ):
        super(UpdateBlock, self).__init__()
        
        self.conv0 = ConvBlock(
            81 + 2 + iter_context_dim * 2,
            inter_dim,
            kernel_size=5,
            stride=1,
            padding=2
        )
        
        self.conv1 = ConvBlock(
            inter_dim,
            inter_dim,
            kernel_size=3,
            stride=1,
            padding=1,
        )

        self.conv2 = ConvBlock(
            inter_dim,
            inter_dim,
            kernel_size=3,
            stride=1,
            padding=1
        )

        self.conv3 = NeXt1DBlock(inter_dim, norm_layer=LayerNorm2d)

        self.conv4 = nn.Conv2d(
            inter_dim,
            iter_context_dim * 2,
            kernel_size=3,
            stride=1,
            padding=1
        )
        
        self.conv5 = nn.Conv2d(
            iter_context_dim * 2,
            2,
            kernel_size=3,
            stride=1,
            padding=1
        )

    def forward(self, net, inp, out_corr, flow):
        x = torch.cat([flow, net, inp, out_corr], dim=1)
        x = self.conv0(x)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x1 = torch.tanh(self.conv4(x))
        out_flow = self.conv5(x1)
        
        return out_flow, x1[:, :64]
