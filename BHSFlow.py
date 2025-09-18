import math

from loguru import logger
import torch
import torch.nn as nn
import torch.nn.functional as F

from ptlflow.utils.registry import register_model, trainable, ptlflow_trained
from ptlflow.utils.utils import forward_interpolate_batch
from .pwc_modules import rescale_flow
from .corr import get_corr_block
from .local_timm.norm import LayerNorm2d
from ..base_model.base_model import BaseModel

from .encoder import Encoder
from .next1d import NeXt1DStage
from .upsample import UpSample
from .decoder import UpdateBlock
import gc

try:
    import alt_cuda_corr
except:
    alt_cuda_corr = None


class SequenceLoss(nn.Module):
    def __init__(self, gamma: float, max_flow: float):
        super().__init__()
        self.gamma = gamma
        self.max_flow = max_flow

    def forward(self, outputs, inputs):
        """Loss function defined over sequence of flow predictions"""

        flow_preds = outputs["flow_preds"]
        flow_gt = inputs["flows"][:, 0]
        valid = inputs["valids"][:, 0]

        n_predictions = len(flow_preds)
        flow_loss = 0.0

        # exlude invalid pixels and extremely large diplacements
        mag = torch.sum(flow_gt**2, dim=1, keepdim=True).sqrt()
        valid = (valid >= 0.5) & (mag < self.max_flow)

        for i in range(n_predictions):
            i_weight = self.gamma ** (n_predictions - i - 1)
            loss_i = outputs["nf_preds"][i]
            final_mask = (
                (~torch.isnan(loss_i.detach()))
                & (~torch.isinf(loss_i.detach()))
                & valid
            )
            flow_loss += i_weight * ((final_mask * loss_i).sum() / final_mask.sum())

        return flow_loss


class BHSFlow(BaseModel):
    def __init__(
        self,
        pyramid_ranges: tuple[int, int] = (32, 8),
        iters: int = 12,
        corr_mode: str = "allpairs",
        corr_levels: int = 1,
        corr_range: int = 4,
        simple_io: bool = False,
        gamma: float = 0.8,
        max_flow: float = 400,
        separate_fnet: bool = True,
        pretrain: bool = True,
        **kwargs,
    ) -> None:
        num_recurrent_layers = int(math.log2(max(pyramid_ranges))) - 1
        super().__init__(
            output_stride=int(2 ** (num_recurrent_layers + 1)),
            loss_fn=SequenceLoss(gamma, max_flow),
            **kwargs,
        )
        
        self.pretrain = pretrain
        self.separate_fnet = separate_fnet
        self.pyramid_ranges = pyramid_ranges
        self.iters = iters
        self.corr_mode = corr_mode
        self.corr_levels = corr_levels
        self.corr_range = corr_range
        self.simple_io = simple_io

        for v in self.pyramid_ranges:
            assert (
                v > 1
            ), f"--pyramid_ranges values must be larger than 1, but found {v}"
            log_res = math.log2(v)
            assert (log_res) - int(
                log_res
            ) < 1e-3, f"--pyramid_ranges values must be powers of 2, but found {v}"
        num_recurrent_layers = int(math.log2(max(self.pyramid_ranges))) - 1

        self.pyramid_levels = [
            num_recurrent_layers + 1 - int(math.log2(v)) for v in self.pyramid_ranges
        ]

        self.fnet = Encoder()

        self.dim_corr = (self.corr_range * 2 + 1) ** 2 * self.corr_levels

        self.update_block = UpdateBlock()
        
        self.learned_state = nn.Parameter(torch.randn(1, 64, 1, 1))
        
        self.upsample_block = UpSample(8)

        self.has_trained_on_ptlflow = True

        if self.corr_mode == "local" and alt_cuda_corr is None:
            logger.warning(
                "!!! alt_cuda_corr is not compiled! The slower IterativeCorrBlock will be used instead !!!"
            )

    def coords_grid(self, batch, ht, wd, dtype, device):
        coords = torch.meshgrid(
            torch.arange(ht, dtype=dtype, device=device),
            torch.arange(wd, dtype=dtype, device=device),
            indexing="ij",
        )
        coords = torch.stack(coords[::-1], dim=0).to(dtype=dtype)
        return coords[None].repeat(batch, 1, 1, 1)

    def upsample_flow(self, flow, mask, factor):
        """Upsample flow field [H/f, W/f, 2] -> [H, W, 2] using convex combination"""
        N, _, H, W = flow.shape
        mask = mask.view(N, 1, 9, factor, factor, H, W)
        mask = torch.softmax(mask, dim=2)

        up_flow = F.unfold(flow, [3, 3], padding=1)
        up_flow = up_flow.view(N, 2, 9, 1, 1, H, W)

        up_flow = torch.sum(mask * up_flow, dim=2)
        up_flow = up_flow.permute(0, 1, 4, 2, 5, 3)
        return up_flow.reshape(N, 2, factor * H, factor * W)

    def cal_num(self, tensor_float, block_size):
        B, D, h, w = tensor_float.shape
        counts = tensor_float.float().reshape(B, D, h // block_size, block_size, w // block_size, block_size)
        counts = counts.sum(axis=(3, 5))
        return counts.long()
    
    def repeat_tensor(self, small_tensor, block_size):
        expanded = small_tensor.unsqueeze(-2).unsqueeze(-1)
        expanded = expanded.repeat(1, 1, 1, block_size, 1, block_size)
        return expanded.reshape(
            small_tensor.size(0),
            small_tensor.size(1),
            small_tensor.size(2) * block_size,
            small_tensor.size(3) * block_size
        )

    def forward(self, inputs):
        if self.simple_io:
            images = inputs
        else:
            images = inputs["images"]
        
        images, image_resizer = self.preprocess_images(
            images,
            bgr_add=-0.5,
            bgr_mult=2.0,
            bgr_to_rgb=False,
            resize_mode="pad",
            pad_mode="replicate",
            pad_two_side=True,
        )

        x1_raw = images[:, 0]
        x2_raw = images[:, 1]
        b, _, height_im, width_im = x1_raw.size()

        if self.separate_fnet:
            upfeature, x1_pyramid = self.fnet(x1_raw)
            _, x2_pyramid = self.fnet(x2_raw)
        else:
            x2_pyramid = []
            upfeature, x1_pyramid = self.fnet(torch.cat([x1_raw, x2_raw], 0))
            batch_size = x1_pyramid[0].shape[0]//2
            for idx, p in enumerate(x1_pyramid):
                x1_pyramid[idx], tmp = torch.split(
                    p, [batch_size, batch_size], dim=0
                )
                x2_pyramid.append(tmp)
            upfeature = upfeature[:upfeature.shape[0]//2,...]

        flows = []
        nf_predictions = []

        start_level, output_level = self.pyramid_levels
        pass_pyramid1 = x1_pyramid[start_level : output_level + 1]
        pass_pyramid2 = x2_pyramid[start_level : output_level + 1]

        iters_per_level = [
            int(math.ceil(float(self.iters) / (output_level - start_level + 1)))
        ] * (output_level - start_level + 1)

        # init
        (
            b_size,
            _,
            h_x1,
            w_x1,
        ) = pass_pyramid1[0].size()
        init_device = pass_pyramid1[0].device
        
        if (
            inputs.get("prev_preds") is not None
            and inputs["prev_preds"].get("small_flow") is not None
        ):
            flow_init = inputs["prev_preds"]["small_flow"]
            flow = forward_interpolate_batch(flow_init)
        else:
            flow = torch.zeros(
                b_size, 2, h_x1, w_x1, dtype=x1_raw.dtype, device=init_device
            )

        net = None
        for l, (x1_all, x2_all) in enumerate(
            zip(pass_pyramid1, pass_pyramid2)
        ):
            x1, cnet = torch.split(x1_all, [128, 64], dim=1)
            x2, _ = torch.split(x2_all, [128, 64], dim=1)
            
            coords0 = self.coords_grid(
                x1.shape[0], x1.shape[2], x1.shape[3], x1.dtype, x1.device
            )

            corr_fn = get_corr_block(
                x1,
                x2,
                self.corr_levels,
                self.corr_range,
                alternate_corr=self.corr_mode == "local",
            )
            
            inp = torch.relu(cnet)

            if net is None:
                net = torch.tanh(self.learned_state.repeat(x1.shape[0], 1, x1.shape[-2], x1.shape[-1]))
            else:
                net = F.interpolate(
                    net,
                    [x1.shape[-2], x1.shape[-1]],
                    mode="bilinear",
                    align_corners=True,
                )

            if l > 0:
                flow = rescale_flow(flow, x1.shape[-1], x1.shape[-2], to_local=False)
                flow = F.interpolate(
                    flow,
                    [x1.shape[-2], x1.shape[-1]],
                    mode="bilinear",
                    align_corners=True,
                )

            for k in range(iters_per_level[l]):
                flow = flow.detach()

                # correlation
                out_corr = corr_fn(coords0 + flow)
                
                flow_res, net = self.update_block(
                    net, inp, out_corr, flow
                )
                flow_res = flow_res[:, :2]
                flow = flow + flow_res
                
                out_flow = rescale_flow(flow, width_im, height_im, to_local=False)
                tmp_flow = out_flow[:, :2]
                
                if (self.training and l == (output_level - start_level)) or \
                    l == (output_level - start_level) and k == (iters_per_level[l] - 1):
                    out_flow = self.upsample_block(upfeature, net, out_flow)
                    out_flow = out_flow[:, :2]
                
                    out_flow = self.postprocess_predictions(
                        out_flow, image_resizer, is_flow=True
                    )
                    
                flows.append(out_flow)
                
                if self.training:
                    flow_gt = inputs["flows"][:, 0]
                    valid = inputs["valids"][:, 0]
                    sigma = 0.5
                    mag = torch.sum(flow_gt**2, dim=1, keepdim=True).sqrt()
                    valid = (valid >= 0.5) & (mag < 400)
                    
                    if l!=2:
                        if l==0:
                            block_size = 32
                        elif l==1:
                            block_size = 16
                        resized_flow = self.repeat_tensor(tmp_flow, block_size)
                        larger = valid * (resized_flow > flow_gt)
                        smaller = valid * (resized_flow < flow_gt)
                        
                        larger_num = self.cal_num(larger, block_size)
                        larger_num_repeat = self.repeat_tensor(larger_num, block_size)
                        smaller_num = self.cal_num(smaller, block_size)
                        smaller_num_repeat = self.repeat_tensor(smaller_num, block_size)
                        gap_num = (larger_num - smaller_num).abs()
                        gap_num_repeat = self.repeat_tensor(gap_num, block_size)
                    
                        neighbor = (larger_num_repeat > smaller_num_repeat) * larger * (resized_flow < flow_gt + sigma) + \
                                (larger_num_repeat < smaller_num_repeat) * smaller * (resized_flow > flow_gt - sigma)
                        neighbor_num = self.cal_num(neighbor, block_size)
                        sad_loss = (resized_flow - flow_gt).abs() - 0.25
                        mse_loss = (resized_flow - flow_gt) * (resized_flow - flow_gt)
                        
                        neighbor_larger =  neighbor_num > gap_num
                        neighbor_larger_repeat = self.repeat_tensor(neighbor_larger, block_size)
                        neighbor_num_repeat = self.repeat_tensor(neighbor_num, block_size)
                        
                        remain_part = (larger_num_repeat > smaller_num_repeat) * (~ (smaller | neighbor)) \
                                * sad_loss * (gap_num_repeat - neighbor_num_repeat) / (larger_num_repeat - neighbor_num_repeat + 0.000001) + \
                                    (smaller_num_repeat > larger_num_repeat) * (~ (larger | neighbor)) \
                                * sad_loss * (gap_num_repeat - neighbor_num_repeat) / (smaller_num_repeat - neighbor_num_repeat + 0.000001)
                                    
                        nf_loss = neighbor_larger_repeat * neighbor * mse_loss * gap_num_repeat / (neighbor_num_repeat + 0.000001) + \
                        (~neighbor_larger_repeat) * (neighbor * mse_loss + remain_part )
                        
                    elif l == 2:
                        nf_loss = (out_flow - flow_gt).abs()
                    
                    nf_predictions.append(nf_loss)

        if self.simple_io:
            return flows[-1]
        else:
            outputs = {}
            outputs["flows"] = flows[-1][:, None]
            
            if self.training:
                outputs["flow_preds"] = flows
                outputs["nf_preds"] = nf_predictions
            return outputs

@register_model
@trainable
@ptlflow_trained
class BHSFlow(BHSFlow):
    pass
