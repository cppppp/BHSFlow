import torch
import torch.nn.functional as F

class UpSample(torch.nn.Module):
    def __init__(self, upsample_factor):
        super(UpSample, self).__init__()

        self.upsample_factor = upsample_factor

        self.conv1 = torch.nn.Conv2d(194, 256, 3, 1, 1)
        self.conv2 = torch.nn.Conv2d(256, 256, 3, 1, 1)
        self.conv3 = torch.nn.Conv2d(256, upsample_factor**2 * 9, 1, 1, 0)
        self.relu = torch.nn.ReLU(inplace=True)

    def forward(self, feature, context_feature, flow):
        concat = torch.cat((flow, feature, context_feature), dim=1)

        mask = self.conv3(self.relu(self.conv2(self.relu(self.conv1(concat)))))

        b, _, h, w = flow.shape

        mask = mask.view(
            b, 1, 9, self.upsample_factor, self.upsample_factor, h, w
        )  # [B, 1, 9, K, K, H, W]
        mask = torch.softmax(mask, dim=2)

        # up_flow = F.unfold(self.upsample_factor * flow, [3, 3], padding=1)
        flow = F.unfold(flow, [3, 3], padding=1)
        flow = flow.view(b, 2, 9, 1, 1, h, w)  # [B, 2, 9, 1, 1, H, W]

        flow = torch.sum(mask * flow, dim=2)  # [B, 2, K, K, H, W]
        flow = flow.permute(0, 1, 4, 2, 5, 3)  # [B, 2, K, H, K, W]
        flow = flow.reshape(
            b, 2, self.upsample_factor * h, self.upsample_factor * w
        )  # [B, 2, K*H, K*W]

        return flow
