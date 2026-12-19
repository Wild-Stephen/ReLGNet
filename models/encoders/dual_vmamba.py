import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple

from timm.models.layers import trunc_normal_
from models.encoders.vmamba import Backbone_VSSM


class DualStreamBaseDetailLocalEnhancement(nn.Module):

    def __init__(self, dim, reduction=4, pool_kernel=3):
        super().__init__()
        self.dim = dim
        self.pool_kernel = pool_kernel

        hidden_dim = max(dim // reduction, 32)

        self.base_gate = nn.Sequential(
            nn.Conv2d(dim * 3, hidden_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden_dim, 2, kernel_size=1, bias=True),
        )

        self.detail_gate = nn.Sequential(
            nn.Conv2d(dim * 3, hidden_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden_dim, 2, kernel_size=1, bias=True),
        )

        self.detail_enhance = nn.Sequential(
            nn.Conv2d(
                dim, dim,
                kernel_size=3,
                padding=1,
                groups=dim,
                bias=False,
            ),
            nn.BatchNorm2d(dim),
            nn.SiLU(inplace=True),
            nn.Conv2d(dim, dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(dim),
            nn.SiLU(inplace=True),
        )

        self.gamma_base = nn.Parameter(
            torch.full((1, dim, 1, 1), 0.1)
        )
        self.gamma_detail = nn.Parameter(
            torch.full((1, dim, 1, 1), 0.1)
        )

    def forward(
        self,
        rgb: torch.Tensor,
        modal_x: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:

        if rgb.shape != modal_x.shape:
            raise ValueError(
                "DualStreamBaseDetailLocalEnhancement requires equal shapes, got "
                f"{tuple(rgb.shape)} and {tuple(modal_x.shape)}"
            )

      
        pad = self.pool_kernel // 2

        base_rgb = F.avg_pool2d(
            rgb,
            kernel_size=self.pool_kernel,
            stride=1,
            padding=pad,
        )
        base_x = F.avg_pool2d(
            modal_x,
            kernel_size=self.pool_kernel,
            stride=1,
            padding=pad,
        )

        detail_rgb = rgb - base_rgb
        detail_x = modal_x - base_x

       
        base_input = torch.cat(
            [
                base_rgb,
                base_x,
                torch.abs(base_rgb - base_x),
            ],
            dim=1,
        )
        base_weight = torch.softmax(
            self.base_gate(base_input),
            dim=1,
        )

        w_rgb_base = base_weight[:, 0:1]
        w_x_base = base_weight[:, 1:2]

        base_rgb_local = (
            base_rgb
            + self.gamma_base
            * w_x_base
            * (base_x - base_rgb)
        )
        base_x_local = (
            base_x
            + self.gamma_base
            * w_rgb_base
            * (base_rgb - base_x)
        )

       
        detail_rgb_enhanced = (
            detail_rgb + self.detail_enhance(detail_rgb)
        )
        detail_x_enhanced = (
            detail_x + self.detail_enhance(detail_x)
        )

        detail_input = torch.cat(
            [
                detail_rgb,
                detail_x,
                torch.abs(detail_rgb - detail_x),
            ],
            dim=1,
        )
        detail_weight = torch.softmax(
            self.detail_gate(detail_input),
            dim=1,
        )

        w_rgb_detail = detail_weight[:, 0:1]
        w_x_detail = detail_weight[:, 1:2]

        detail_rgb_local = (
            detail_rgb_enhanced
            + self.gamma_detail
            * w_x_detail
            * (detail_x_enhanced - detail_rgb_enhanced)
        )
        detail_x_local = (
            detail_x_enhanced
            + self.gamma_detail
            * w_rgb_detail
            * (detail_rgb_enhanced - detail_x_enhanced)
        )

        
        rgb_local = base_rgb_local + detail_rgb_local
        x_local = base_x_local + detail_x_local

        return rgb_local, x_local



class KernelLinearCrossAttention(nn.Module):

    def __init__(
        self,
        dim: int,
        num_heads: int = 1,
        qkv_bias: bool = False,
        eps: float = 1e-6,
    ):
        super().__init__()

        if dim % num_heads != 0:
            raise ValueError(
                f"dim={dim} must be divisible by num_heads={num_heads}"
            )

        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.eps = eps

        # No W_Q. Keep modality-specific K/V projections.
        self.kv_rgb = nn.Linear(
            dim, dim * 2, bias=qkv_bias
        )
        self.kv_x = nn.Linear(
            dim, dim * 2, bias=qkv_bias
        )

    @staticmethod
    def _phi(t: torch.Tensor) -> torch.Tensor:
        return F.elu(t) + 1.0

    def _reshape_q(self, t: torch.Tensor) -> torch.Tensor:
        b, n, c = t.shape
        return (
            t.reshape(
                b, n, self.num_heads, self.head_dim
            )
            .permute(0, 2, 1, 3)
            .contiguous()
        )

    def _reshape_kv(
        self,
        t: torch.Tensor,
        proj: nn.Linear,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        b, n, _ = t.shape

        k, v = (
            proj(t)
            .reshape(
                b,
                n,
                2,
                self.num_heads,
                self.head_dim,
            )
            .permute(2, 0, 3, 1, 4)
            .contiguous()
        )
        return k, v

    def _linear_attn(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> torch.Tensor:
        out_dtype = q.dtype

        # fp32 accumulation is safer under AMP.
        q = self._phi(q.float())
        k = self._phi(k.float())
        v = v.float()

        # [B, heads, d, N] @ [B, heads, N, d]
        # -> [B, heads, d, d]
        kv_context = torch.matmul(
            k.transpose(-2, -1),
            v,
        )

        k_sum = k.sum(dim=-2)

        denom = torch.sum(
            q * k_sum.unsqueeze(-2),
            dim=-1,
            keepdim=True,
        ).clamp_min(self.eps)

        out = torch.matmul(
            q,
            kv_context,
        ) / denom

        return out.to(out_dtype)

    def forward(
        self,
        rgb_tokens: torch.Tensor,
        x_tokens: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:

        if rgb_tokens.shape != x_tokens.shape:
            raise ValueError(
                "KernelLinearCrossAttention requires equal token shapes, got "
                f"{tuple(rgb_tokens.shape)} and {tuple(x_tokens.shape)}"
            )

        b, n, c = rgb_tokens.shape

        # CrossPath interactive features are used directly as Q.
        q_rgb = self._reshape_q(rgb_tokens)
        q_x = self._reshape_q(x_tokens)

        k_rgb, v_rgb = self._reshape_kv(
            rgb_tokens,
            self.kv_rgb,
        )
        k_x, v_x = self._reshape_kv(
            x_tokens,
            self.kv_x,
        )

        # X -> RGB
        out_rgb = self._linear_attn(
            q_rgb,
            k_x,
            v_x,
        )

        # RGB -> X
        out_x = self._linear_attn(
            q_x,
            k_rgb,
            v_rgb,
        )

        out_rgb = (
            out_rgb.permute(0, 2, 1, 3)
            .reshape(b, n, c)
            .contiguous()
        )
        out_x = (
            out_x.permute(0, 2, 1, 3)
            .reshape(b, n, c)
            .contiguous()
        )

        return out_rgb, out_x


class LinearCrossPath(nn.Module):

    def __init__(
        self,
        dim: int,
        reduction: int = 2,
        num_heads: int = 1,
    ):
        super().__init__()

        inner_dim = dim // reduction

        if inner_dim % num_heads != 0:
            raise ValueError(
                f"inner_dim={inner_dim} must be divisible by "
                f"num_heads={num_heads}"
            )

        self.dim = dim
        self.inner_dim = inner_dim
        self.reduction = reduction

        self.channel_proj_rgb = nn.Linear(
            dim, inner_dim * 2
        )
        self.channel_proj_x = nn.Linear(
            dim, inner_dim * 2
        )

        self.act_rgb = nn.ReLU(inplace=True)
        self.act_x = nn.ReLU(inplace=True)

        self.cross_attn = KernelLinearCrossAttention(
            dim=inner_dim,
            num_heads=num_heads,
        )

        self.end_proj_rgb = nn.Linear(
            inner_dim * 2, dim
        )
        self.end_proj_x = nn.Linear(
            inner_dim * 2, dim
        )

        self.norm_rgb = nn.LayerNorm(dim)
        self.norm_x = nn.LayerNorm(dim)

    def forward(
        self,
        rgb_tokens: torch.Tensor,
        x_tokens: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:

        rgb_res, rgb_inter = self.act_rgb(
            self.channel_proj_rgb(rgb_tokens)
        ).chunk(2, dim=-1)

        x_res, x_inter = self.act_x(
            self.channel_proj_x(x_tokens)
        ).chunk(2, dim=-1)

        rgb_cross, x_cross = self.cross_attn(
            rgb_inter,
            x_inter,
        )

        rgb_out = torch.cat(
            [rgb_res, rgb_cross],
            dim=-1,
        )
        x_out = torch.cat(
            [x_res, x_cross],
            dim=-1,
        )

        rgb_out = self.norm_rgb(
            rgb_tokens
            + self.end_proj_rgb(rgb_out)
        )
        x_out = self.norm_x(
            x_tokens
            + self.end_proj_x(x_out)
        )

        return rgb_out, x_out


class BDGFLocalToGlobalFusion(nn.Module):

    def __init__(
        self,
        dim: int,
        num_heads: int,
        local_reduction: int = 4,
        local_pool_kernel: int = 3,
        global_reduction: int = 2,
    ):
        super().__init__()

        self.dim = dim

        self.local_enhance = (
            DualStreamBaseDetailLocalEnhancement(
                dim=dim,
                reduction=local_reduction,
                pool_kernel=local_pool_kernel,
            )
        )

        self.global_cross = LinearCrossPath(
            dim=dim,
            reduction=global_reduction,
            num_heads=num_heads,
        )

    def forward(
        self,
        rgb: torch.Tensor,
        modal_x: torch.Tensor,
    ) -> torch.Tensor:

        if rgb.shape != modal_x.shape:
            raise ValueError(
                "BDGFLocalToGlobalFusion requires equal modality shapes, got "
                f"{tuple(rgb.shape)} and {tuple(modal_x.shape)}"
            )

        
        rgb_local, x_local = self.local_enhance(
            rgb,
            modal_x,
        )

        b, c, h, w = rgb_local.shape

        rgb_tokens = (
            rgb_local.flatten(2)
            .transpose(1, 2)
            .contiguous()
        )
        x_tokens = (
            x_local.flatten(2)
            .transpose(1, 2)
            .contiguous()
        )

        rgb_global_tokens, x_global_tokens = (
            self.global_cross(
                rgb_tokens,
                x_tokens,
            )
        )

        rgb_global = (
            rgb_global_tokens.transpose(1, 2)
            .reshape(b, c, h, w)
            .contiguous()
        )
        x_global = (
            x_global_tokens.transpose(1, 2)
            .reshape(b, c, h, w)
            .contiguous()
        )

        out = 0.5 * (
            rgb_global + x_global
        )

        return out


class RGBXTransformer(nn.Module):
    def __init__(
        self,
        num_classes=1000,
        norm_layer=nn.LayerNorm,
        depths=[2, 2, 27, 2],
        dims=96,
        pretrained=None,
        mlp_ratio=4.0,
        downsample_version='v1',
        ape=False,
        img_size=[480, 640],
        patch_size=4,
        drop_path_rate=0.2,
        **kwargs
    ):
        super().__init__()

        self.ape = ape

        self.vssm = Backbone_VSSM(
            pretrained=pretrained,
            norm_layer=norm_layer,
            num_classes=num_classes,
            depths=depths,
            dims=dims,
            mlp_ratio=mlp_ratio,
            downsample_version=downsample_version,
            drop_path_rate=drop_path_rate,
        )

        fusion_num_heads = [1, 2, 4, 8]

        self.fusions = nn.ModuleList([
            BDGFLocalToGlobalFusion(
                dim=dims * (2 ** i),
                num_heads=fusion_num_heads[i],
                local_reduction=4,
                local_pool_kernel=3,
                global_reduction=2,
            )
            for i in range(4)
        ])

        if self.ape:
            self.patches_resolution = [
                img_size[0] // patch_size,
                img_size[1] // patch_size,
            ]
            self.absolute_pos_embed = []
            self.absolute_pos_embed_x = []

            for i_layer in range(len(depths)):
                input_resolution = (
                    self.patches_resolution[0] // (2 ** i_layer),
                    self.patches_resolution[1] // (2 ** i_layer),
                )
                dim = int(dims * (2 ** i_layer))

                absolute_pos_embed = nn.Parameter(
                    torch.zeros(
                        1,
                        dim,
                        input_resolution[0],
                        input_resolution[1],
                    )
                )
                trunc_normal_(absolute_pos_embed, std=.02)

                absolute_pos_embed_x = nn.Parameter(
                    torch.zeros(
                        1,
                        dim,
                        input_resolution[0],
                        input_resolution[1],
                    )
                )
                trunc_normal_(absolute_pos_embed_x, std=.02)

                self.absolute_pos_embed.append(absolute_pos_embed)
                self.absolute_pos_embed_x.append(absolute_pos_embed_x)

    def forward_features(self, x_rgb, x_e):
        outs_fused = []

        # shared-weight Siamese VMamba encoder
        outs_rgb = self.vssm(x_rgb)
        outs_x = self.vssm(x_e)

        for i in range(4):
            if self.ape:
                out_rgb = (
                    self.absolute_pos_embed[i].to(outs_rgb[i].device)
                    + outs_rgb[i]
                )
                out_x = (
                    self.absolute_pos_embed_x[i].to(outs_x[i].device)
                    + outs_x[i]
                )
            else:
                out_rgb = outs_rgb[i]
                out_x = outs_x[i]

            if out_rgb.shape != out_x.shape:
                raise RuntimeError(
                    f"Stage {i + 1}: RGB/X feature shapes do not match: "
                    f"{tuple(out_rgb.shape)} vs {tuple(out_x.shape)}"
                )

            x_fuse = self.fusions[i](
                out_rgb,
                out_x,
            )

            if x_fuse.shape != out_rgb.shape:
                raise RuntimeError(
                    f"Stage {i + 1}: fusion output shape changed unexpectedly: "
                    f"input={tuple(out_rgb.shape)}, output={tuple(x_fuse.shape)}"
                )

            outs_fused.append(x_fuse)

        return outs_fused

    def forward(self, x_rgb, x_e):
        return self.forward_features(x_rgb, x_e)


class vssm_tiny(RGBXTransformer):
    def __init__(self, fuse_cfg=None, **kwargs):
        super(vssm_tiny, self).__init__(
            depths=[2, 2, 9, 2],
            dims=96,
            pretrained='pretrained/vmamba/vssmtiny_dp01_ckpt_epoch_292.pth',
            mlp_ratio=0.0,
            downsample_version='v1',
            drop_path_rate=0.2,
        )


class vssm_small(RGBXTransformer):
    def __init__(self, fuse_cfg=None, **kwargs):
        super(vssm_small, self).__init__(
            depths=[2, 2, 27, 2],
            dims=96,
            pretrained='pretrained/vmamba/vssmsmall_dp03_ckpt_epoch_238.pth',
            mlp_ratio=0.0,
            downsample_version='v1',
            drop_path_rate=0.3,
        )


class vssm_base(RGBXTransformer):
    def __init__(self, fuse_cfg=None, **kwargs):
        super(vssm_base, self).__init__(
            depths=[2, 2, 27, 2],
            dims=128,
            pretrained='pretrained/vmamba/vssmbase_dp06_ckpt_epoch_241.pth',
            mlp_ratio=0.0,
            downsample_version='v1',
            drop_path_rate=0.6,
        )
