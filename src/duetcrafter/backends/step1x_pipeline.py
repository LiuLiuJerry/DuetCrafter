# Third-party source notices
#
# Step1X-3D model and inference adaptations:
# https://github.com/stepfun-ai/Step1X-3D
# Upstream license: Apache-2.0.
#
# Diffusers-derived FluxSingleTransformerBlock and FluxTransformerBlock:
# Copyright 2024 The HuggingFace Team. All rights reserved.
# Copyright 2025 Black Forest Labs, The HuggingFace Team and The InstantX Team. All rights reserved.
# https://github.com/huggingface/diffusers
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use the Apache-licensed portions except in compliance with it.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Hunyuan3D 2.1 / FlashVDM portions:
# FourierEmbedder, VAE attention/decoder blocks, near-surface extraction,
# FlashVDMCrossAttentionProcessor and FlashVDMVolumeDecoder retain the
# corresponding upstream terms. Upstream source:
# https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1/tree/main/hy3dshape/hy3dshape/models/autoencoders
# https://github.com/Tencent-Hunyuan/FlashVDM/tree/main/flashvdm_decoder
#
# The following historical notice is retained verbatim from Hunyuan source;
# the current agreement texts and required notices are supplied in
# THIRD_PARTY_LICENSES.md and NOTICE at the repository root.
# Open Source Model Licensed under the Apache License Version 2.0
# and Other Licenses of the Third-Party Components therein:
# The below Model in this distribution may have been modified by THL A29 Limited
# ("Tencent Modifications"). All Tencent Modifications are Copyright (C) 2024 THL A29 Limited.

# Copyright (C) 2024 THL A29 Limited, a Tencent company.  All rights reserved.
# The below software and/or models in this distribution may have been
# modified by THL A29 Limited ("Tencent Modifications").
# All Tencent Modifications are Copyright (C) THL A29 Limited.

# Hunyuan 3D is licensed under the TENCENT HUNYUAN NON-COMMERCIAL LICENSE AGREEMENT
# except for the third-party components listed below.
# Hunyuan 3D does not impose any additional limitations beyond what is outlined
# in the repsective licenses of these third-party components.
# Users must comply with all terms and conditions of original licenses of these third-party
# components and must ensure that the usage of the third party components adheres to
# all relevant laws and regulations.

# For avoidance of doubts, Hunyuan 3D means the large language models and
# their software and algorithms, including trained model weights, parameters (including
# optimizer states), machine-learning model code, inference-enabling code, training-enabling code,
# fine-tuning enabling code and other elements of the foregoing made publicly available
# by Tencent in accordance with TENCENT HUNYUAN COMMUNITY LICENSE AGREEMENT.
#
# Modified by DuetCrafter contributors: consolidated local inference, multi-view
# conditioning, four-step SMD loading/sampling, approved-alpha preprocessing,
# optimized kernels and mesh extraction. The original DuetCrafter additions
# are licensed under Apache-2.0; upstream portions retain their own licenses.
#
"""In-package Step1X-3D four-step SMD inference.

Adapted from the supplied step1x3d_mv_smd_pipeline.py. All model definitions,
checkpoint loading, denoising and geometry extraction execute in this package;
only the checkpoint and installed third-party dependencies are external.
"""

import gc
import json
import os
import time
import traceback
from typing import Callable, List, Optional, Tuple, Union

import cubvh
import cumesh
import diffusers
import numpy as np
import PIL.Image
import torch
import torch._dynamo.config as dynamo_config
import torch.nn as nn
import torch.nn.functional as F
import trimesh
import triton
import triton.language as tl
from diffusers import DiffusionPipeline, FlowMatchEulerDiscreteScheduler
from diffusers.models.attention import FeedForward
from diffusers.models.attention_processor import Attention, FluxAttnProcessor2_0
from diffusers.models.embeddings import TimestepEmbedding, Timesteps
from diffusers.models.modeling_utils import ModelMixin
from diffusers.models.normalization import (
    AdaLayerNormContinuous,
    AdaLayerNormZero,
    AdaLayerNormZeroSingle,
)
from diffusers.utils import BaseOutput
from diffusers.utils.torch_utils import maybe_allow_in_graph
from einops import rearrange, repeat
from meshlib import mrmeshnumpy, mrmeshpy
from safetensors import safe_open
from skimage import measure
from tqdm import tqdm
from transformers import (
    BitImageProcessor,
    Dinov2Model,
    Dinov2WithRegistersModel,
)
from transformers.utils.logging import disable_progress_bar

from .worker_utils import prepare_approved_alpha


@triton.jit(do_not_specialize=["N"])
def _coarse_surface_mask(Q, C, KEEP, LOGIT, N, S: tl.constexpr,
                         X0: tl.constexpr, Y0: tl.constexpr, Z0: tl.constexpr,
                         DX: tl.constexpr, DY: tl.constexpr, DZ: tl.constexpr,
                         MARGIN: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < N
    x = tl.minimum(tl.maximum((tl.load(Q + i * 3, valid, 0) - X0) * DX, 0.), S - 1.0001)
    y = tl.minimum(tl.maximum((tl.load(Q + i * 3 + 1, valid, 0) - Y0) * DY, 0.), S - 1.0001)
    z = tl.minimum(tl.maximum((tl.load(Q + i * 3 + 2, valid, 0) - Z0) * DZ, 0.), S - 1.0001)
    ix, iy, iz = x.to(tl.int32), y.to(tl.int32), z.to(tl.int32)
    wx, wy, wz = x - ix, y - iy, z - iz
    acc = tl.full((BLOCK,), 0., tl.float32)
    invalid = tl.full((BLOCK,), False, tl.int1)
    pos = tl.full((BLOCK,), False, tl.int1)
    neg = tl.full((BLOCK,), False, tl.int1)
    for dx in tl.static_range(2):
        for dy in tl.static_range(2):
            for dz in tl.static_range(2):
                v = tl.load(C + ((ix + dx) * S + iy + dy) * S + iz + dz, valid, 0).to(tl.float32)
                bad = (v < -9000.) | (v != v)
                invalid |= bad
                pos |= (v > 0.) & ~bad
                neg |= (v < 0.) & ~bad
                w = (wx if dx else 1. - wx) * (wy if dy else 1. - wy) * (wz if dz else 1. - wz)
                acc += tl.where(bad, 0., v * w)
    tl.store(KEEP + i, invalid | (pos & neg) | (tl.abs(acc) <= MARGIN), valid)
    tl.store(LOGIT + i, acc, valid)


def coarse_surface_mask(queries, coarse, bounds, margin):
    """Retain uncertain/mixed coarse cells; interpolate confidently interior/exterior points.

    This is an approximation of the final field, not a conservative certificate.
    margin=None in FlashVDMVolumeDecoder selects the original exact path.
    """
    n = queries.numel() // 3
    keep = torch.empty(n, dtype=torch.bool, device=queries.device)
    logits = torch.empty(n, dtype=coarse.dtype, device=queries.device)
    s = coarse.shape[-1]
    _coarse_surface_mask[(triton.cdiv(n, 256),)](
        queries, coarse, keep, logits, n, s, *bounds[:3],
        *((s - 1) / (bounds[i + 3] - bounds[i]) for i in range(3)),
        float(margin), 256, enable_fp_fusion=False,
    )
    return keep, logits


@triton.jit(do_not_specialize=["N", "S"])
def _near_surface_kernel(X, Y, N, S, alpha, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    valid = i < N
    center = (tl.load(X + i, valid, other=-10000).to(tl.float32) + alpha).to(X.dtype.element_ty).to(tl.float32)
    same = tl.full((B,), True, tl.int1)
    for axis in tl.static_range(3):
        stride = S * S if axis == 0 else S if axis == 1 else 1
        coordinate = i // stride % S
        for direction in tl.static_range(-1, 2, 2):
            offset = tl.minimum(tl.maximum(coordinate + direction, 0), S - 1) - coordinate
            value = (tl.load(X + i + offset * stride, valid, other=-10000).to(tl.float32) + alpha).to(X.dtype.element_ty).to(tl.float32)
            value = tl.where(value > -9000, value, center)
            same = same & ((value > 0) == (center > 0)) & ((value < 0) == (center < 0))
    tl.store(Y + i, ((~same) & (center > -9000)).to(tl.int32), valid)


@triton.jit(do_not_specialize=["N", "S"])
def _positive_dilate_axis(X, Y, N, S, AXIS: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    valid = i < N
    stride = S * S if AXIS == 0 else S if AXIS == 1 else 1
    coordinate = i // stride % S
    v = tl.load(X + i, valid, other=0) > 0
    left = tl.load(X + i - stride, valid & (coordinate > 0), other=0) > 0
    right = tl.load(X + i + stride, valid & (coordinate + 1 < S), other=0) > 0
    tl.store(Y + i, v | left | right, valid)


def _positive_dilate(x):
    # Every consumer only tests positivity. Three binary passes are exactly
    # equivalent to the positive 3x3x3 convolution, without BF16 accumulators.
    side = x.shape[-1]
    for axis in range(3):
        out = torch.empty_like(x, dtype=torch.bool)
        _positive_dilate_axis[(triton.cdiv(x.numel(), 512),)](x, out, x.numel(), side, axis, 512)
        x = out
    return x


@triton.jit(do_not_specialize=["N", "S"])
def _valid_voxel_kernel(X, Y, N, S, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    valid = i < N
    m = S - 1
    x, y, z = i // (m * m), i // m % m, i % m
    base = (x * S + y) * S + z
    finite = tl.full((B,), True, tl.int1)
    for dx in tl.static_range(2):
        for dy in tl.static_range(2):
            for dz in tl.static_range(2):
                value = tl.load(X + base + dx * S * S + dy * S + dz, valid, other=0).to(tl.float32)
                finite = finite & (value == value)
    tl.store(Y + i, finite, valid)


def _valid_voxel_mask(grid):
    if (grid.is_cuda and grid.is_contiguous() and len(set(grid.shape)) == 1
            and os.environ.get("STEP1X_GRID_KERNELS", "1") != "0"):
        side = grid.shape[0]
        out = torch.empty((side - 1,) * 3, device=grid.device, dtype=torch.bool)
        _valid_voxel_kernel[(triton.cdiv(out.numel(), 256),)](grid, out, out.numel(), side, 256)
        return out
    return _voxel_valid_from_nan_mask(torch.isnan(grid))


def extract_near_surface_volume_fn(input_tensor, alpha):
    if (input_tensor.is_cuda and input_tensor.is_contiguous() and input_tensor.ndim == 3
            and len(set(input_tensor.shape)) == 1 and os.environ.get("STEP1X_GRID_KERNELS", "1") != "0"):
        out = torch.empty_like(input_tensor, dtype=torch.int32)
        _near_surface_kernel[(triton.cdiv(out.numel(), 256),)](
            input_tensor, out, out.numel(), input_tensor.shape[0], float(alpha), 256)
        return out
    return _extract_near_surface_volume_reference(input_tensor, alpha)


class FourierEmbedder(nn.Module):
    def __init__(
        self,
        num_freqs: int = 6,
        logspace: bool = True,
        input_dim: int = 3,
        include_input: bool = True,
        include_pi: bool = True,
        **kwargs,
    ):
        super().__init__()

        if logspace:
            frequencies = 2.0 ** torch.arange(num_freqs, dtype=torch.float32)
        else:
            frequencies = torch.linspace(
                1.0, 2.0 ** (num_freqs - 1), num_freqs, dtype=torch.float32
            )

        if include_pi:
            frequencies *= torch.pi

        self.register_buffer("frequencies", frequencies, persistent=False)
        self.include_input = include_input
        self.num_freqs = num_freqs

        self.out_dim = self.get_dims(input_dim)

    def get_dims(self, input_dim):
        temp = 1 if self.include_input or self.num_freqs == 0 else 0
        out_dim = input_dim * (self.num_freqs * 2 + temp)

        return out_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.num_freqs > 0:
            embed = (x[..., None].contiguous() * self.frequencies).view(
                *x.shape[:-1], -1
            )
            if self.include_input:
                return torch.cat((x, embed.sin(), embed.cos()), dim=-1)
            else:
                return torch.cat((embed.sin(), embed.cos()), dim=-1)
        else:
            return x


class CrossAttentionProcessor:
    def __call__(self, attn, q, k, v):
        return torch.nn.functional.scaled_dot_product_attention(q, k, v)





def _parse_version(version_str: str) -> Tuple[int, ...]:
    parts = []
    for token in str(version_str).split("."):
        digits = "".join(ch for ch in token if ch.isdigit())
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts)


def _ensure_attention_head_dim(module: nn.Module) -> None:
    """diffusers >= 0.40 FluxAttnProcessor reads `attn.head_dim`, which Attention does not store."""
    if _parse_version(diffusers.__version__) < (0, 40):
        return
    for child in module.modules():
        if child.__class__.__name__ != "Attention" or hasattr(child, "head_dim"):
            continue
        heads = int(child.heads)
        child.head_dim = int(child.inner_dim) // heads


_FLUX_ATTN_PROCESSOR = FluxAttnProcessor2_0()


class FluxSingleTransformerBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_attention_heads: int,
        attention_head_dim: int,
        mlp_ratio: float = 4.0,
    ):
        super().__init__()
        self.mlp_hidden_dim = int(dim * mlp_ratio)

        self.norm = AdaLayerNormZeroSingle(dim)
        self.proj_mlp = nn.Linear(dim, self.mlp_hidden_dim)
        self.act_mlp = nn.GELU(approximate="tanh")
        self.proj_out = nn.Linear(dim + self.mlp_hidden_dim, dim)

        self.attn = Attention(
            query_dim=dim,
            cross_attention_dim=None,
            dim_head=attention_head_dim,
            heads=num_attention_heads,
            out_dim=dim,
            bias=True,
            processor=_FLUX_ATTN_PROCESSOR,
            qk_norm="rms_norm",
            eps=1e-6,
            pre_only=True,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        temb: torch.Tensor,
    ) -> torch.Tensor:
        residual = hidden_states
        norm_hidden_states, gate = self.norm(hidden_states, emb=temb)
        mlp_hidden_states = self.act_mlp(self.proj_mlp(norm_hidden_states))
        attn_output = self.attn(hidden_states=norm_hidden_states)
        hidden_states = torch.cat([attn_output, mlp_hidden_states], dim=2)
        hidden_states = residual + gate.unsqueeze(1) * self.proj_out(hidden_states)
        if hidden_states.dtype == torch.float16:
            hidden_states = hidden_states.clip(-65504, 65504)
        return hidden_states


@maybe_allow_in_graph
class FluxTransformerBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_attention_heads: int,
        attention_head_dim: int,
        qk_norm: str = "rms_norm",
        eps: float = 1e-6,
    ):
        super().__init__()
        self.norm1 = AdaLayerNormZero(dim)
        self.norm1_context = AdaLayerNormZero(dim)

        self.attn = Attention(
            query_dim=dim,
            cross_attention_dim=None,
            added_kv_proj_dim=dim,
            dim_head=attention_head_dim,
            heads=num_attention_heads,
            out_dim=dim,
            context_pre_only=False,
            bias=True,
            processor=_FLUX_ATTN_PROCESSOR,
            qk_norm=qk_norm,
            eps=eps,
        )

        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.ff = FeedForward(dim=dim, dim_out=dim, activation_fn="gelu-approximate")

        self.norm2_context = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.ff_context = FeedForward(
            dim=dim, dim_out=dim, activation_fn="gelu-approximate"
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        temb: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        norm_hidden_states, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.norm1(
            hidden_states, emb=temb
        )
        norm_encoder_hidden_states, c_gate_msa, c_shift_mlp, c_scale_mlp, c_gate_mlp = (
            self.norm1_context(encoder_hidden_states, emb=temb)
        )
        attn_output, context_attn_output = self.attn(
            hidden_states=norm_hidden_states,
            encoder_hidden_states=norm_encoder_hidden_states,
        )

        hidden_states = hidden_states + gate_msa.unsqueeze(1) * attn_output
        norm_hidden_states = self.norm2(hidden_states) * (1 + scale_mlp[:, None]) + shift_mlp[:, None]
        hidden_states = hidden_states + gate_mlp.unsqueeze(1) * self.ff(norm_hidden_states)

        encoder_hidden_states = encoder_hidden_states + c_gate_msa.unsqueeze(1) * context_attn_output
        norm_encoder_hidden_states = (
            self.norm2_context(encoder_hidden_states) * (1 + c_scale_mlp[:, None])
            + c_shift_mlp[:, None]
        )
        encoder_hidden_states = (
            encoder_hidden_states + c_gate_mlp.unsqueeze(1) * self.ff_context(norm_encoder_hidden_states)
        )
        if encoder_hidden_states.dtype == torch.float16:
            encoder_hidden_states = encoder_hidden_states.clip(-65504, 65504)
        return encoder_hidden_states, hidden_states


class FluxTransformer1DModel(ModelMixin):
    """Flux backbone used by Step1X-3D. Parameter names match the exported checkpoint."""

    def __init__(
        self,
        num_attention_heads: int = 20,
        width: int = 1280,
        in_channels: int = 64,
        num_layers: int = 12,
        num_single_layers: int = 24,
        cross_attention_dim: int = 1024,
        num_train_timesteps: int = 1000,
        use_sobol_ot_pe: bool = True,
        sobol_ot_pe_kwargs: Optional[dict] = None,
        sobol_ot_xyz_shape: Tuple[int, ...] = (32768, 3),
    ):
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(in_channels)
        self.num_heads = int(num_attention_heads)
        self.inner_dim = int(width)
        self.cross_attention_dim = int(cross_attention_dim)
        self.num_layers = int(num_layers)
        self.num_single_layers = int(num_single_layers)
        self.num_train_timesteps = int(num_train_timesteps)
        self.use_sobol_ot_pe = bool(use_sobol_ot_pe)

        time_embed_dim = self.inner_dim * 4
        self.time_embed = Timesteps(
            self.inner_dim, flip_sin_to_cos=False, downscale_freq_shift=0
        )
        self.time_proj = TimestepEmbedding(
            self.inner_dim, time_embed_dim, act_fn="gelu", out_dim=self.inner_dim
        )
        self.proj_in = nn.Linear(self.in_channels, self.inner_dim, bias=True)
        self.proj_cross_attention = nn.Linear(self.cross_attention_dim, self.inner_dim, bias=True)

        if self.use_sobol_ot_pe:
            pe_kwargs = dict(
                sobol_ot_pe_kwargs
                if sobol_ot_pe_kwargs is not None
                else {"input_dim": 3, "num_freqs": 8, "include_pi": False}
            )
            self.sobol_ot_pe_embedder = FourierEmbedder(**pe_kwargs)
            self.sobol_ot_pe_projection = nn.Linear(
                self.sobol_ot_pe_embedder.out_dim, self.inner_dim
            )
            self.register_buffer(
                "sobol_ot_xyz",
                torch.empty(tuple(sobol_ot_xyz_shape), dtype=torch.float32),
            )

        head_dim = self.inner_dim // self.num_heads
        self.transformer_blocks = nn.ModuleList(
            [
                FluxTransformerBlock(
                    dim=self.inner_dim,
                    num_attention_heads=self.num_heads,
                    attention_head_dim=head_dim,
                )
                for _ in range(self.num_layers)
            ]
        )
        self.single_transformer_blocks = nn.ModuleList(
            [
                FluxSingleTransformerBlock(
                    dim=self.inner_dim,
                    num_attention_heads=self.num_heads,
                    attention_head_dim=head_dim,
                )
                for _ in range(self.num_single_layers)
            ]
        )

        self.norm_out = AdaLayerNormContinuous(
            self.inner_dim, self.inner_dim, elementwise_affine=False, eps=1e-6
        )
        self.proj_out = nn.Linear(self.inner_dim, self.out_channels, bias=True)
        _ensure_attention_head_dim(self)

    def forward(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        temb = self.time_embed(timestep.float() * float(self.num_train_timesteps)).to(
            dtype=hidden_states.dtype
        )
        temb = self.time_proj(temb)

        hidden_states = self.proj_in(hidden_states)
        if self.use_sobol_ot_pe:
            sobol_ot_xyz = self.sobol_ot_xyz[: hidden_states.shape[1]].to(
                hidden_states.dtype
            ).unsqueeze(0)
            sobol_ot_pe = self.sobol_ot_pe_projection(
                self.sobol_ot_pe_embedder(sobol_ot_xyz)
            )
            hidden_states = hidden_states + sobol_ot_pe

        encoder_hidden_states = self.proj_cross_attention(encoder_hidden_states)
        context_len = encoder_hidden_states.shape[1]

        for block in self.transformer_blocks:
            encoder_hidden_states, hidden_states = block(
                hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                temb=temb,
            )

        hidden_states = torch.cat([encoder_hidden_states, hidden_states], dim=1)

        for block in self.single_transformer_blocks:
            hidden_states = block(hidden_states, temb=temb)

        hidden_states = hidden_states[:, context_len:, ...]
        hidden_states = self.norm_out(hidden_states, temb)
        hidden_states = self.proj_out(hidden_states)
        return hidden_states


class FlashVDMCrossAttentionProcessor:
    def __init__(self, topk=None):
        self.topk = topk

    def __call__(self, attn, q, k, v):
        if k.shape[-2] == 3072:
            topk = 1024
        elif k.shape[-2] == 512:
            topk = 256
        else:
            topk = k.shape[-2] // 3

        if self.topk is True:
            q1 = q[:, :, ::100, :]
            sim = q1 @ k.transpose(-1, -2)
            sim = torch.mean(sim, -2)
            topk_ind = torch.topk(sim, dim=-1, k=topk).indices.squeeze(-2).unsqueeze(-1)
            topk_ind = topk_ind.expand(-1, -1, -1, v.shape[-1])
            v0 = torch.gather(v, dim=-2, index=topk_ind)
            k0 = torch.gather(k, dim=-2, index=topk_ind)
            out = torch.nn.functional.scaled_dot_product_attention(q, k0, v0)
        elif self.topk is False:
            out = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        else:
            idx, counts = self.topk
            start = 0
            outs = []
            for _, count in zip(idx, counts):
                end = start + count
                q_chunk = q[:, :, start:end, :]
                k0, v0 = self.select_topkv(q_chunk, k, v, topk)
                out = torch.nn.functional.scaled_dot_product_attention(q_chunk, k0, v0)
                outs.append(out)
                start += count
            out = torch.cat(outs, dim=-2)
        self.topk = False
        return out

    def select_topkv(self, q_chunk, k, v, topk):
        q1 = q_chunk[:, :, ::50, :]
        sim = q1 @ k.transpose(-1, -2)
        sim = torch.mean(sim, -2)
        topk_ind = torch.topk(sim, dim=-1, k=topk).indices.squeeze(-2).unsqueeze(-1)
        topk_ind = topk_ind.expand(-1, -1, -1, v.shape[-1])
        v0 = torch.gather(v, dim=-2, index=topk_ind)
        k0 = torch.gather(k, dim=-2, index=topk_ind)
        return k0, v0


class MLP(nn.Module):
    def __init__(
        self,
        *,
        width: int,
        expand_ratio: int = 4,
        output_width: int = None,
        drop_path_rate: float = 0.0,
    ):
        super().__init__()
        self.width = width
        self.c_fc = nn.Linear(width, width * expand_ratio)
        self.c_proj = nn.Linear(
            width * expand_ratio, output_width if output_width is not None else width
        )
        self.gelu = nn.GELU()
        self.drop_path = nn.Identity()

    def forward(self, x):
        return self.drop_path(self.c_proj(self.gelu(self.c_fc(x))))


class QKVMultiheadCrossAttention(nn.Module):
    def __init__(
        self,
        *,
        heads: int,
        n_data: Optional[int] = None,
        width=None,
        qk_norm=False,
        norm_layer=nn.LayerNorm,
    ):
        super().__init__()
        self.heads = heads
        self.n_data = n_data
        self.q_norm = (
            norm_layer(width // heads, elementwise_affine=True, eps=1e-6)
            if qk_norm
            else nn.Identity()
        )
        self.k_norm = (
            norm_layer(width // heads, elementwise_affine=True, eps=1e-6)
            if qk_norm
            else nn.Identity()
        )

        self.attn_processor = CrossAttentionProcessor()

    def forward(self, q, kv):
        _, n_ctx, _ = q.shape
        bs, n_data, width = kv.shape
        attn_ch = width // self.heads // 2
        q = q.view(bs, n_ctx, self.heads, -1)
        kv = kv.view(bs, n_data, self.heads, -1)
        k, v = torch.split(kv, attn_ch, dim=-1)

        q = self.q_norm(q)
        k = self.k_norm(k)
        q, k, v = map(
            lambda t: rearrange(t, "b n h d -> b h n d", h=self.heads), (q, k, v)
        )
        out = self.attn_processor(self, q, k, v)
        out = out.transpose(1, 2).reshape(bs, n_ctx, -1)
        return out


class MultiheadCrossAttention(nn.Module):
    def __init__(
        self,
        *,
        width: int,
        heads: int,
        qkv_bias: bool = True,
        n_data: Optional[int] = None,
        data_width: Optional[int] = None,
        norm_layer=nn.LayerNorm,
        qk_norm: bool = False,
        kv_cache: bool = False,
    ):
        super().__init__()
        self.n_data = n_data
        self.width = width
        self.heads = heads
        self.data_width = width if data_width is None else data_width
        self.c_q = nn.Linear(width, width, bias=qkv_bias)
        self.c_kv = nn.Linear(self.data_width, width * 2, bias=qkv_bias)
        self.c_proj = nn.Linear(width, width)
        self.attention = QKVMultiheadCrossAttention(
            heads=heads,
            n_data=n_data,
            width=width,
            norm_layer=norm_layer,
            qk_norm=qk_norm,
        )
        self.kv_cache = kv_cache
        self.data = None

    def forward(self, x, data):
        x = self.c_q(x)
        if self.kv_cache:
            if self.data is None:
                self.data = self.c_kv(data)
            data = self.data
        else:
            data = self.c_kv(data)
        x = self.attention(x, data)
        x = self.c_proj(x)
        return x


class ResidualCrossAttentionBlock(nn.Module):
    def __init__(
        self,
        *,
        n_data: Optional[int] = None,
        width: int,
        heads: int,
        mlp_expand_ratio: int = 4,
        data_width: Optional[int] = None,
        qkv_bias: bool = True,
        norm_layer=nn.LayerNorm,
        qk_norm: bool = False,
    ):
        super().__init__()

        if data_width is None:
            data_width = width

        self.attn = MultiheadCrossAttention(
            n_data=n_data,
            width=width,
            heads=heads,
            data_width=data_width,
            qkv_bias=qkv_bias,
            norm_layer=norm_layer,
            qk_norm=qk_norm,
        )
        self.ln_1 = norm_layer(width, elementwise_affine=True, eps=1e-6)
        self.ln_2 = norm_layer(data_width, elementwise_affine=True, eps=1e-6)
        self.ln_3 = norm_layer(width, elementwise_affine=True, eps=1e-6)
        self.mlp = MLP(width=width, expand_ratio=mlp_expand_ratio)

    def forward(self, x: torch.Tensor, data: torch.Tensor):
        x = x + self.attn(self.ln_1(x), self.ln_2(data))
        x = x + self.mlp(self.ln_3(x))
        return x


class QKVMultiheadAttention(nn.Module):
    def __init__(
        self,
        *,
        heads: int,
        n_ctx: int,
        width=None,
        qk_norm=False,
        norm_layer=nn.LayerNorm,
    ):
        super().__init__()
        self.heads = heads
        self.n_ctx = n_ctx
        self.q_norm = (
            norm_layer(width // heads, elementwise_affine=True, eps=1e-6)
            if qk_norm
            else nn.Identity()
        )
        self.k_norm = (
            norm_layer(width // heads, elementwise_affine=True, eps=1e-6)
            if qk_norm
            else nn.Identity()
        )

    def forward(self, qkv):
        bs, n_ctx, width = qkv.shape
        attn_ch = width // self.heads // 3
        qkv = qkv.view(bs, n_ctx, self.heads, -1)
        q, k, v = torch.split(qkv, attn_ch, dim=-1)

        q = self.q_norm(q)
        k = self.k_norm(k)

        q, k, v = map(
            lambda t: rearrange(t, "b n h d -> b h n d", h=self.heads), (q, k, v)
        )
        out = (
            torch.nn.functional.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(bs, n_ctx, -1)
        )
        return out


class MultiheadAttention(nn.Module):
    def __init__(
        self,
        *,
        n_ctx: int,
        width: int,
        heads: int,
        qkv_bias: bool,
        norm_layer=nn.LayerNorm,
        qk_norm: bool = False,
        drop_path_rate: float = 0.0,
    ):
        super().__init__()
        self.n_ctx = n_ctx
        self.width = width
        self.heads = heads
        self.c_qkv = nn.Linear(width, width * 3, bias=qkv_bias)
        self.c_proj = nn.Linear(width, width)
        self.attention = QKVMultiheadAttention(
            heads=heads,
            n_ctx=n_ctx,
            width=width,
            norm_layer=norm_layer,
            qk_norm=qk_norm,
        )
        self.drop_path = nn.Identity()

    def forward(self, x):
        x = self.c_qkv(x)
        x = self.attention(x)
        x = self.drop_path(self.c_proj(x))
        return x


class ResidualAttentionBlock(nn.Module):
    def __init__(
        self,
        *,
        n_ctx: int,
        width: int,
        heads: int,
        qkv_bias: bool = True,
        norm_layer=nn.LayerNorm,
        qk_norm: bool = False,
        drop_path_rate: float = 0.0,
    ):
        super().__init__()
        self.attn = MultiheadAttention(
            n_ctx=n_ctx,
            width=width,
            heads=heads,
            qkv_bias=qkv_bias,
            norm_layer=norm_layer,
            qk_norm=qk_norm,
            drop_path_rate=drop_path_rate,
        )
        self.ln_1 = norm_layer(width, elementwise_affine=True, eps=1e-6)
        self.mlp = MLP(width=width, drop_path_rate=drop_path_rate)
        self.ln_2 = norm_layer(width, elementwise_affine=True, eps=1e-6)

    def forward(self, x: torch.Tensor):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


###################### AutoEncoder
class Transformer(nn.Module):
    def __init__(
        self,
        *,
        n_ctx: int,
        width: int,
        layers: int,
        heads: int,
        qkv_bias: bool = True,
        norm_layer=nn.LayerNorm,
        qk_norm: bool = False,
        drop_path_rate: float = 0.0,
    ):
        super().__init__()
        self.n_ctx = n_ctx
        self.width = width
        self.layers = layers
        self.resblocks = nn.ModuleList(
            [
                ResidualAttentionBlock(
                    n_ctx=n_ctx,
                    width=width,
                    heads=heads,
                    qkv_bias=qkv_bias,
                    norm_layer=norm_layer,
                    qk_norm=qk_norm,
                    drop_path_rate=drop_path_rate,
                )
                for _ in range(layers)
            ]
        )

    def forward(self, x: torch.Tensor):
        for block in self.resblocks:
            x = block(x)
        return x


class _SurfaceSelection:
    """Select a level once; retain the original bucket/chunk TopK boundaries."""
    def __init__(self, queries, coarse, bounds, margin, counts, chunk_size):
        keep, self.logits = coarse_surface_mask(queries, coarse, bounds, margin)
        self.positions = keep.nonzero(as_tuple=False).flatten()
        edges = [0]
        filled = total = 0
        for count in counts:
            while count:
                take = min(count, chunk_size - filled)
                total += take
                filled += take
                count -= take
                edges.append(total)
                if filled == chunk_size:
                    filled = 0
        self.edges = edges
        self.cuts = torch.searchsorted(
            self.positions, torch.tensor(edges, device=queries.device, dtype=torch.int64)
        ).cpu().tolist()
        self.segment = self.offset = 0

    def next(self, count):
        i = self.segment
        if self.edges[i + 1] - self.edges[i] != count:
            raise RuntimeError("surface selection no longer matches the original TopK buckets")
        self.segment += 1
        return self.positions[self.cuts[i]:self.cuts[i + 1]] - self.edges[i]


class CrossAttentionDecoder(ModelMixin, nn.Module):
    def __init__(
        self,
        *,
        num_latents: int,
        out_channels: int,
        fourier_embedder: FourierEmbedder,
        width: int,
        heads: int,
        mlp_expand_ratio: int = 4,
        downsample_ratio: int = 1,
        enable_ln_post: bool = True,
        qkv_bias: bool = True,
        qk_norm: bool = False,
        label_type: str = "binary",
    ):
        super().__init__()

        self.enable_ln_post = enable_ln_post
        self.fourier_embedder = fourier_embedder
        self.downsample_ratio = downsample_ratio
        self.query_proj = nn.Linear(self.fourier_embedder.out_dim, width)
        if self.downsample_ratio != 1:
            self.latents_proj = nn.Linear(width * downsample_ratio, width)
        if self.enable_ln_post is False:
            qk_norm = False
        self.cross_attn_decoder = ResidualCrossAttentionBlock(
            n_data=num_latents,
            width=width,
            mlp_expand_ratio=mlp_expand_ratio,
            heads=heads,
            qkv_bias=qkv_bias,
            qk_norm=qk_norm,
        )

        if self.enable_ln_post:
            self.ln_post = nn.LayerNorm(width)
        self.output_proj = nn.Linear(width, out_channels)
        self.label_type = label_type
        self.count = 0

    def set_cross_attention_processor(self, processor):
        self.cross_attn_decoder.attn.attention.attn_processor = processor

    def forward(self, queries, latents, query_embeddings=None):
        if query_embeddings is None:
            query_embeddings = self.query_proj(self.fourier_embedder(queries).to(dtype=latents.dtype))
        self.count += query_embeddings.shape[1]
        if self.downsample_ratio != 1:
            latents = self.latents_proj(latents)
        x = self.cross_attn_decoder(query_embeddings, latents)
        if self.enable_ln_post:
            x = self.ln_post(x)
        return self.output_proj(x)

    def forward_surface(self, queries, latents, coarse, bounds, margin, kv, selection=None):
        """Evaluate final-level uncertain points, preserving the original bucket TopK.

        TopK uses *all original* bucket subsamples, even when their points are
        omitted from the expensive decoder. Confident points use interpolation.
        """
        processor = self.cross_attn_decoder.attn.attention.attn_processor
        _, counts = processor.topk
        if selection is None:
            keep, logits = coarse_surface_mask(queries, coarse, bounds, margin)
        else:
            logits = selection.logits[selection.offset:selection.offset + queries.shape[1]]
        block = self.cross_attn_decoder
        attn = block.attn
        inner = attn.attention
        k, v = kv
        topk = 1024 if k.shape[-2] == 3072 else 256 if k.shape[-2] == 512 else k.shape[-2] // 3
        start = 0
        for count in counts:
            end = start + count
            local = queries[:, start:end]
            selected = keep[start:end].nonzero().flatten() if selection is None else selection.next(count)
            if selected.numel():
                # Include ::50 unchanged for latent selection; the remaining
                # queries only need projections when the coarse field is unsure.
                probe = local[:, ::50]
                picked = local[:, selected]
                merged = torch.cat([probe, picked], dim=1)
                x = self.query_proj(self.fourier_embedder(merged).to(latents.dtype))
                q = attn.c_q(block.ln_1(x))
                q = inner.q_norm(q.view(1, -1, inner.heads, attn.width // inner.heads)).transpose(1, 2)
                sim = (q[:, :, :probe.shape[1]] @ k.transpose(-1, -2)).mean(-2)
                indices = sim.topk(topk, dim=-1).indices.unsqueeze(-1).expand(-1, -1, -1, v.shape[-1])
                k0, v0 = k.gather(-2, indices), v.gather(-2, indices)
                hidden = F.scaled_dot_product_attention(q[:, :, probe.shape[1]:], k0, v0)
                hidden = hidden.transpose(1, 2).reshape(1, selected.numel(), -1)
                x = x[:, probe.shape[1]:] + attn.c_proj(hidden)
                x = x + getattr(self, "surface_mlp", block.mlp)(block.ln_3(x))
                if self.enable_ln_post:
                    x = self.ln_post(x)
                logits[start + selected] = self.output_proj(x).flatten()
            start = end
        processor.topk = False
        if selection is not None:
            selection.offset += queries.shape[1]
        return logits.view(1, -1, 1)

def _extract_near_surface_volume_reference(input_tensor: torch.Tensor, alpha: float):
    # Add offset and handle invalid values
    val = input_tensor + alpha
    valid_mask = val > -9000  # Assume -9000 is the invalid value

    # Improved neighbor getting function (maintains dimension consistency)
    def get_neighbor(t, shift, axis):
        """Shift along specified axis while maintaining dimension consistency"""
        if shift == 0:
            return t.clone()

        # Determine padding axes (input is [D, D, D] corresponding to z,y,x axes)
        pad_dims = [
            0,
            0,
            0,
            0,
            0,
            0,
        ]  # Format: [x_before, x_after, y_before, y_after, z_before, z_after]

        # Set padding based on axis type
        if axis == 0:  # x-axis (last dimension)
            pad_idx = 0 if shift > 0 else 1
            pad_dims[pad_idx] = abs(shift)
        elif axis == 1:  # y-axis (middle dimension)
            pad_idx = 2 if shift > 0 else 3
            pad_dims[pad_idx] = abs(shift)
        elif axis == 2:  # z-axis (first dimension)
            pad_idx = 4 if shift > 0 else 5
            pad_dims[pad_idx] = abs(shift)

        # Execute padding (add batch and channel dimensions to adapt to F.pad)
        padded = F.pad(
            t.unsqueeze(0).unsqueeze(0), pad_dims[::-1], mode="replicate"
        )  # Reverse order to adapt to F.pad

        # Build dynamic slice index
        slice_dims = [slice(None)] * 3  # Initialize as full slices
        if axis == 0:  # x-axis (dim=2)
            if shift > 0:
                slice_dims[0] = slice(shift, None)
            else:
                slice_dims[0] = slice(None, shift)
        elif axis == 1:  # y-axis (dim=1)
            if shift > 0:
                slice_dims[1] = slice(shift, None)
            else:
                slice_dims[1] = slice(None, shift)
        elif axis == 2:  # z-axis (dim=0)
            if shift > 0:
                slice_dims[2] = slice(shift, None)
            else:
                slice_dims[2] = slice(None, shift)

        # Apply slicing and restore dimensions
        padded = padded.squeeze(0).squeeze(0)
        sliced = padded[tuple(slice_dims)]
        return sliced

    # One int8 sign at a time. Finite bf16 signs match sign(float32), so the mask stays the same.
    center_sign = torch.sign(val).to(dtype=torch.int8)
    same_sign = torch.ones(val.shape, dtype=torch.bool, device=val.device)
    for shift, axis in ((1, 0), (-1, 0), (1, 1), (-1, 1), (1, 2), (-1, 2)):
        neighbor = get_neighbor(val, shift, axis)
        neighbor = torch.where(neighbor > -9000, neighbor, val)
        neighbor_sign = torch.sign(neighbor).to(dtype=torch.int8)
        same_sign &= neighbor_sign == center_sign
        del neighbor, neighbor_sign

    mask = (~same_sign).to(dtype=torch.int32)
    return mask * valid_mask.to(dtype=torch.int32)


def generate_dense_grid_points(
    bbox_min: np.ndarray,
    bbox_max: np.ndarray,
    octree_resolution: int,
    indexing: str = "ij",
):
    length = bbox_max - bbox_min
    num_cells = octree_resolution

    x = np.linspace(bbox_min[0], bbox_max[0], int(num_cells) + 1, dtype=np.float32)
    y = np.linspace(bbox_min[1], bbox_max[1], int(num_cells) + 1, dtype=np.float32)
    z = np.linspace(bbox_min[2], bbox_max[2], int(num_cells) + 1, dtype=np.float32)
    [xs, ys, zs] = np.meshgrid(x, y, z, indexing=indexing)
    xyz = np.stack((xs, ys, zs), axis=-1)
    grid_size = [int(num_cells) + 1, int(num_cells) + 1, int(num_cells) + 1]

    return xyz, grid_size, length

class FlashVDMVolumeDecoder:
    def __init__(self):
        self.processor = FlashVDMCrossAttentionProcessor()
        # None restores the full field; this margin limits near-surface refinement.
        self.surface_margin = 0.25

    @torch.no_grad()
    def __call__(
        self,
        latents: torch.FloatTensor,
        geo_decoder: Callable,
        bounds: Union[Tuple[float], List[float], float] = 1.01,
        num_chunks: int = 65536,
        mc_level: float = 0.0,
        octree_resolution: int = None,
        min_resolution: int = 63,
        mini_grid_num: int = 4,
        enable_pbar: bool = True,
        **kwargs,
    ):
        processor = self.processor
        geo_decoder.set_cross_attention_processor(processor)

        device = latents.device
        dtype = latents.dtype

        resolutions = []
        if octree_resolution < min_resolution:
            resolutions.append(octree_resolution)
        while octree_resolution >= min_resolution:
            resolutions.append(octree_resolution)
            octree_resolution = octree_resolution // 2
        resolutions.reverse()
        resolutions[0] = round(resolutions[0] / mini_grid_num) * mini_grid_num - 1
        for i, resolution in enumerate(resolutions[1:]):
            resolutions[i + 1] = resolutions[0] * 2 ** (i + 1)

        # 1. generate query points
        if isinstance(bounds, float):
            bounds = [-bounds, -bounds, -bounds, bounds, bounds, bounds]
        bbox_min = np.array(bounds[0:3])
        bbox_max = np.array(bounds[3:6])
        bbox_size = bbox_max - bbox_min

        xyz_samples, grid_size, length = generate_dense_grid_points(
            bbox_min=bbox_min,
            bbox_max=bbox_max,
            octree_resolution=resolutions[0],
            indexing="ij"
        )

        grid_fast = os.environ.get("STEP1X_GRID_KERNELS", "1") != "0"
        if grid_fast:
            dilate = _positive_dilate
        else:
            dilate = getattr(self, "_dilate", None)
            if (
                dilate is None
                or next(dilate.parameters()).device != device
                or next(dilate.parameters()).dtype != dtype
            ):
                dilate = nn.Conv3d(1, 1, 3, padding=1, bias=False, device=device, dtype=dtype)
                with torch.no_grad():
                    dilate.weight.fill_(1)
                dilate.weight.requires_grad_(False)
                self._dilate = dilate

        grid_size = np.array(grid_size)

        # 2. latents to 3d volume
        xyz_samples = torch.from_numpy(xyz_samples).to(device, dtype=dtype)
        batch_size = latents.shape[0]
        mini_grid_size = xyz_samples.shape[0] // mini_grid_num
        xyz_samples = xyz_samples.view(
            mini_grid_num, mini_grid_size,
            mini_grid_num, mini_grid_size,
            mini_grid_num, mini_grid_size, 3
        ).permute(
            0, 2, 4, 1, 3, 5, 6
        ).reshape(
            -1, mini_grid_size * mini_grid_size * mini_grid_size, 3
        )
        batch_logits = []
        num_batchs = max(num_chunks // xyz_samples.shape[1], 1)
        for start in range(0, xyz_samples.shape[0], num_batchs):
            queries = xyz_samples[start: start + num_batchs, :]
            batch = queries.shape[0]
            batch_latents = repeat(latents.squeeze(0), "p c -> b p c", b=batch)
            processor.topk = True

            # Chunk queries along dim 1 if too large
            if queries.shape[1] > num_chunks:
                batch_logits_sub = []
                for sub_start in range(0, queries.shape[1], num_chunks):
                    sub_queries = queries[:, sub_start: sub_start + num_chunks, :]
                    logits = geo_decoder(queries=sub_queries, latents=batch_latents)
                    batch_logits_sub.append(logits)
                logits = torch.cat(batch_logits_sub, dim=1)
            else:
                logits = geo_decoder(queries=queries, latents=batch_latents)

            batch_logits.append(logits)
        grid_logits = torch.cat(batch_logits, dim=0).reshape(
            mini_grid_num, mini_grid_num, mini_grid_num,
            mini_grid_size, mini_grid_size,
            mini_grid_size
        ).permute(0, 3, 1, 4, 2, 5).contiguous().view(
            (batch_size, grid_size[0], grid_size[1], grid_size[2])
        )
        bbox_min_t = torch.tensor(bbox_min, dtype=torch.float32, device=device)
        octree_queries = 0
        for octree_depth_now in resolutions[1:]:
            coarse = grid_logits.squeeze(0)
            surface_kv = None
            surface_selection = None
            active_margin = self.surface_margin
            if octree_depth_now == resolutions[-1] and active_margin is not None and mc_level == 0.0:
                block = geo_decoder.cross_attn_decoder
                attn = block.attn
                data = latents if geo_decoder.downsample_ratio == 1 else geo_decoder.latents_proj(latents)
                kv = attn.c_kv(block.ln_2(data)).view(1, -1, attn.heads, 2 * attn.width // attn.heads)
                k, v = kv.chunk(2, dim=-1)
                surface_kv = (attn.attention.k_norm(k).transpose(1, 2), v.transpose(1, 2))

            def decode_chunk(queries, latents):
                if surface_kv is None:
                    return geo_decoder(queries=queries, latents=latents)
                return geo_decoder.forward_surface(queries, latents, coarse, bounds, active_margin, surface_kv, surface_selection)

            grid_size = np.array([octree_depth_now + 1] * 3)
            resolution_t = torch.tensor(bbox_size / octree_depth_now, dtype=torch.float32, device=device)
            next_index = torch.zeros(tuple(grid_size), dtype=torch.bool if grid_fast else dtype, device=device)
            curr_points = extract_near_surface_volume_fn(grid_logits.squeeze(0), mc_level)
            curr_points += grid_logits.squeeze(0).abs() < 0.95

            if octree_depth_now == resolutions[-1]:
                expand_num = 0
            else:
                expand_num = 1
            for i in range(expand_num):
                curr_points = dilate(curr_points.unsqueeze(0) if grid_fast else curr_points.unsqueeze(0).to(dtype)).squeeze(0)
                curr_points = dilate(curr_points.unsqueeze(0) if grid_fast else curr_points.unsqueeze(0).to(dtype)).squeeze(0)
            (cidx_x, cidx_y, cidx_z) = torch.where(curr_points > 0)

            next_index[cidx_x * 2, cidx_y * 2, cidx_z * 2] = 1
            for i in range(2 - expand_num):
                next_index = dilate(next_index.unsqueeze(0)).squeeze(0)
            nidx = torch.where(next_index > 0)
            next_index_shape = next_index.shape
            del next_index

            n_pts = int(nidx[0].shape[0])
            if n_pts == 0:
                grid_logits = torch.full(
                    (1, *next_index_shape), -10000., dtype=dtype, device=device
                )
                continue

            # Keep fine-level query coordinates in fp32 so fp16 quantization does not break the regular grid spacing.
            next_points = torch.stack(nidx, dim=1).to(dtype=torch.float32)
            next_points = next_points * resolution_t + bbox_min_t

            # Match v3: sort by spatial bucket so queries in the same bucket share a local TopK, then scatter back to the original order.
            query_grid_num = 6
            min_val = next_points.min(axis=0).values
            max_val = next_points.max(axis=0).values
            vol_queries_index = (next_points - min_val) / (max_val - min_val) * (query_grid_num - 0.001)
            index = torch.floor(vol_queries_index).long()
            index = index[..., 0] * (query_grid_num ** 2) + index[..., 1] * query_grid_num + index[..., 2]
            index = index.sort()
            next_points = next_points[index.indices].unsqueeze(0).contiguous()
            unique_values = torch.unique(index.values, return_counts=True)
            bucket_values = unique_values[0].cpu().tolist()
            bucket_counts = unique_values[1].cpu().tolist()
            if surface_kv is not None and os.environ.get("STEP1X_SURFACE_QUEUE", "1") != "0":
                surface_selection = _SurfaceSelection(next_points, coarse, bounds, active_margin, bucket_counts, num_chunks)
            grid_logits = torch.zeros((next_points.shape[1]), dtype=latents.dtype, device=latents.device)
            input_grid = [[], []]
            logits_grid_list = []
            start_num = 0
            sum_num = 0
            for grid_index, count in zip(bucket_values, bucket_counts):
                remaining_count = count
                while remaining_count > 0:
                    space_left = num_chunks - sum_num
                    # Flush the current bucket sequence when the buffer is full. processor.topk carries [bucket id, point count in the bucket].
                    if space_left <= 0:
                        processor.topk = input_grid
                        logits_grid = decode_chunk(
                            queries=next_points[:, start_num:start_num + sum_num],
                            latents=latents,
                        )
                        start_num = start_num + sum_num
                        logits_grid_list.append(logits_grid)
                        octree_queries += 1
                        input_grid = [[], []]
                        sum_num = 0
                        space_left = num_chunks

                    take = min(remaining_count, space_left)
                    input_grid[0].append(grid_index)
                    input_grid[1].append(take)
                    sum_num += take
                    remaining_count -= take
            if sum_num > 0:
                processor.topk = input_grid
                logits_grid = decode_chunk(
                    queries=next_points[:, start_num:start_num + sum_num],
                    latents=latents,
                )
                logits_grid_list.append(logits_grid)
                octree_queries += 1
            logits_grid = torch.cat(logits_grid_list, dim=1)
            # Sorting scrambles point order, so restore the nidx order with index.indices.
            grid_logits[index.indices] = logits_grid.squeeze(0).squeeze(-1)

            next_logits = torch.full(next_index_shape, -10000., dtype=dtype, device=device)
            next_logits[nidx] = grid_logits
            grid_logits = next_logits.unsqueeze(0)

        grid_logits[grid_logits == -10000.] = float('nan')

        return grid_logits, None, None, None


def _gather_voxel_corner_logits(grid_logit: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
    lx, ly, lz = coords[:, 0], coords[:, 1], coords[:, 2]
    return torch.stack(
        [
            grid_logit[lx, ly, lz],
            grid_logit[lx + 1, ly, lz],
            grid_logit[lx + 1, ly + 1, lz],
            grid_logit[lx, ly + 1, lz],
            grid_logit[lx, ly, lz + 1],
            grid_logit[lx + 1, ly, lz + 1],
            grid_logit[lx + 1, ly + 1, lz + 1],
            grid_logit[lx, ly + 1, lz + 1],
        ],
        dim=1,
    )


def _empty_sparse_voxels(grid_logit: torch.Tensor):
    device = grid_logit.device
    return (
        torch.empty((0, 3), dtype=torch.long, device=device),
        torch.empty((0, 8), dtype=grid_logit.dtype, device=device),
    )


def _voxel_valid_from_nan_mask(nan_mask: torch.Tensor) -> torch.Tensor:
    # A voxel is valid only when all 8 corners are finite.
    return ~(
        nan_mask[:-1, :-1, :-1]
        | nan_mask[1:, :-1, :-1]
        | nan_mask[:-1, 1:, :-1]
        | nan_mask[:-1, :-1, 1:]
        | nan_mask[:-1, 1:, 1:]
        | nan_mask[1:, :-1, 1:]
        | nan_mask[1:, 1:, :-1]
        | nan_mask[1:, 1:, 1:]
    )


def get_sparse_valid_voxels(grid_logit: torch.Tensor):
    """Return sparse MC voxels whose 8 corners are all finite.

    Same occupancy rule as the previous chunked scan, but vectorized. Falls
    back to x-sliced processing if the dense mask does not fit in memory.
    """
    if not isinstance(grid_logit, torch.Tensor):
        raise TypeError("Input must be a PyTorch tensor.")
    if grid_logit.dim() != 3 or grid_logit.shape[0] != grid_logit.shape[1] or grid_logit.shape[0] != grid_logit.shape[2]:
        raise ValueError("Input tensor must have shape (N, N, N)")

    try:
        voxel_valid = _valid_voxel_mask(grid_logit)
        coords = voxel_valid.nonzero(as_tuple=False)
        if coords.shape[0] == 0:
            return _empty_sparse_voxels(grid_logit)
        return coords, _gather_voxel_corner_logits(grid_logit, coords)
    except RuntimeError as exc:
        if "out of memory" not in str(exc).lower():
            raise
        if grid_logit.is_cuda:
            torch.cuda.empty_cache()

    return _get_sparse_valid_voxels_chunked(grid_logit)


def _get_sparse_valid_voxels_chunked(grid_logit: torch.Tensor, chunk_size: int = 128):
    N = grid_logit.shape[0]
    all_sparse_coords = []
    all_sparse_logits = []

    for start_x in range(0, N - 1, chunk_size):
        end_x = min(start_x + chunk_size, N - 1)
        chunk = grid_logit[start_x : end_x + 1, :, :]
        voxel_valid = _voxel_valid_from_nan_mask(torch.isnan(chunk))
        local_coords = voxel_valid.nonzero(as_tuple=False)
        if local_coords.shape[0] == 0:
            continue
        sparse_vertex_logits = _gather_voxel_corner_logits(chunk, local_coords)
        global_coords = local_coords.clone()
        global_coords[:, 0] += start_x
        all_sparse_coords.append(global_coords)
        all_sparse_logits.append(sparse_vertex_logits)

    if not all_sparse_coords:
        return _empty_sparse_voxels(grid_logit)

    return torch.cat(all_sparse_coords, dim=0), torch.cat(all_sparse_logits, dim=0)


def _is_alloc_oom(exc: BaseException) -> bool:
    if isinstance(exc, (torch.cuda.OutOfMemoryError, MemoryError)):
        return True
    msg = str(exc).lower()
    return "out of memory" in msg or "bad_alloc" in msg or "cudaerrormemoryallocation" in msg


def _empty_mc_mesh(device: torch.device):
    return (
        torch.zeros((0, 3), dtype=torch.float32, device=device),
        torch.zeros((0, 3), dtype=torch.long, device=device),
    )


def _as_mc_verts(verts, device: torch.device) -> torch.Tensor:
    if not torch.is_tensor(verts):
        verts = torch.as_tensor(verts)
    return verts.to(device=device, dtype=torch.float32)


def _as_mc_faces(faces, device: torch.device) -> torch.Tensor:
    if not torch.is_tensor(faces):
        faces = torch.as_tensor(faces)
    return faces.to(device=device, dtype=torch.long)


def _clip_faces_to_box(
    verts: torch.Tensor,
    faces: torch.Tensor,
    lo: torch.Tensor,
    hi: torch.Tensor,
):
    """Keep triangles whose centroid lies in ``[lo, hi)`` so overlapped tiles do not duplicate."""
    if verts.numel() == 0 or faces.numel() == 0:
        return verts.new_zeros((0, 3)), faces.new_zeros((0, 3))
    centroid = verts[faces].mean(dim=1)
    lo_t = lo.to(device=verts.device, dtype=verts.dtype)
    hi_t = hi.to(device=verts.device, dtype=verts.dtype)
    keep = ((centroid >= lo_t) & (centroid < hi_t)).all(dim=1)
    faces = faces[keep]
    if faces.numel() == 0:
        return verts.new_zeros((0, 3)), faces.new_zeros((0, 3))
    used, inv = torch.unique(faces, return_inverse=True)
    return verts[used], inv.view(-1, 3)


def _concat_mc_parts(parts, device: torch.device):
    verts_out = []
    faces_out = []
    offset = 0
    for verts, faces in parts:
        if verts is None or faces is None or verts.shape[0] == 0 or faces.shape[0] == 0:
            continue
        verts = _as_mc_verts(verts, device)
        faces = _as_mc_faces(faces, device)
        verts_out.append(verts)
        faces_out.append(faces + offset)
        offset += int(verts.shape[0])
    if not verts_out:
        return _empty_mc_mesh(device)
    return torch.cat(verts_out, dim=0), torch.cat(faces_out, dim=0)


def _weld_coincident_vertices(verts: torch.Tensor, faces: torch.Tensor, ndigits: int = 5):
    """Merge vertices that share a quantized position so tiled MC becomes one mesh."""
    if verts.numel() == 0 or faces.numel() == 0:
        return verts, faces
    keys = torch.round(verts * (10 ** ndigits))
    _, inv = torch.unique(keys, dim=0, return_inverse=True)
    n_unique = int(inv.max().item()) + 1
    welded = torch.zeros((n_unique, 3), dtype=verts.dtype, device=verts.device)
    counts = torch.zeros((n_unique, 1), dtype=verts.dtype, device=verts.device)
    welded.index_add_(0, inv, verts)
    counts.index_add_(
        0, inv, torch.ones((verts.shape[0], 1), dtype=verts.dtype, device=verts.device)
    )
    welded = welded / counts.clamp_min(1.0)
    faces = inv[faces]
    good = (
        (faces[:, 0] != faces[:, 1])
        & (faces[:, 1] != faces[:, 2])
        & (faces[:, 0] != faces[:, 2])
    )
    faces = faces[good]
    if faces.numel() == 0:
        return welded.new_zeros((0, 3)), faces.new_zeros((0, 3))
    used, remap = torch.unique(faces, return_inverse=True)
    return welded[used], remap.view(-1, 3)


def sparse_marching_cubes_tiled(
    sparse_coords: torch.Tensor,
    sparse_logits: torch.Tensor,
    mc_level: float,
    tile_size: int = 256,
    halo: int = 1,
):
    """Run cubvh sparse MC, splitting spatially only on OOM.

    A hard cut at tile borders leaves disconnected chunks. On OOM we keep a
    ``halo``-voxel overlap so each tile can form a continuous isosurface,
    clip faces back to ``[lo, hi)``, then weld coincident vertices. The
    returned mesh stays one piece, matching a successful non-tiled extract.
    """
    if sparse_coords is None or sparse_coords.numel() == 0:
        device = sparse_logits.device if torch.is_tensor(sparse_logits) else torch.device("cpu")
        return _empty_mc_mesh(device)

    coords = sparse_coords.contiguous()
    logits = sparse_logits.contiguous()

    def _mc(c: torch.Tensor, l: torch.Tensor):
        verts, faces = cubvh.sparse_marching_cubes(c, l.float(), mc_level)
        return _as_mc_verts(verts, c.device), _as_mc_faces(faces, c.device)

    def _extract_box(lo: torch.Tensor, hi: torch.Tensor, tile: int):
        lo = lo.to(device=coords.device)
        hi = hi.to(device=coords.device)
        mask = ((coords >= (lo - halo)) & (coords < (hi + halo))).all(dim=1)
        c = coords[mask].contiguous()
        l = logits[mask].contiguous()
        if c.shape[0] == 0:
            return _empty_mc_mesh(coords.device)
        try:
            verts, faces = _mc(c, l)
            return _clip_faces_to_box(verts, faces, lo, hi)
        except Exception as exc:
            if (not _is_alloc_oom(exc)) or tile < 32 or c.shape[0] < 4096:
                raise
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            next_tile = max(int(tile) // 2, 16)
            bins = torch.div(c, next_tile, rounding_mode="floor")
            parts = []
            for bucket in torch.unique(bins, dim=0):
                sub_lo = bucket.to(dtype=lo.dtype) * next_tile
                sub_hi = sub_lo + next_tile
                if bool((sub_hi <= lo).any() or (sub_lo >= hi).any()):
                    continue
                sub_lo = torch.maximum(sub_lo, lo)
                sub_hi = torch.minimum(sub_hi, hi)
                if bool((sub_hi <= sub_lo).any()):
                    continue
                parts.append(_extract_box(sub_lo, sub_hi, next_tile))
            return _concat_mc_parts(parts, coords.device)

    try:
        return _mc(coords, logits)
    except Exception as exc:
        if (not _is_alloc_oom(exc)) or int(tile_size) < 32 or coords.shape[0] < 4096:
            raise
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        next_tile = max(int(tile_size) // 2, 16)
        bins = torch.div(coords, next_tile, rounding_mode="floor")
        parts = []
        for bucket in torch.unique(bins, dim=0):
            lo = bucket.to(dtype=coords.dtype) * next_tile
            hi = lo + next_tile
            parts.append(_extract_box(lo, hi, next_tile))
        verts, faces = _concat_mc_parts(parts, coords.device)
        return _weld_coincident_vertices(verts, faces)


class CubvhExtractor:
    def _prepare_bounds(self, bounds: Union[Tuple[float], List[float], float]):
        if isinstance(bounds, float):
            bounds = [-bounds, -bounds, -bounds, bounds, bounds, bounds]
        bbox_min = np.array(bounds[0:3])
        bbox_max = np.array(bounds[3:6])
        return bbox_min, bbox_max - bbox_min

    def _cleanup_mesh(self, verts, faces):
        non_nan_mask = ~torch.isnan(verts).any(dim=1)
        face_valid_mask = non_nan_mask[faces].all(dim=1)
        valid_faces = faces[face_valid_mask]
        if valid_faces.shape[0] == 0:
            return torch.zeros((0, 3), device=verts.device, dtype=verts.dtype), \
                   torch.zeros((0, 3), device=faces.device, dtype=torch.long)

        # Topology Cleanup: Remove isolated/unreferenced vertices
        # Even if a vertex is not NaN, it might become isolated after step 2.
        # unique_indices: original indices of vertices actually used in valid_faces
        # inv_indices: the new mapping for faces
        used = torch.zeros(verts.shape[0], device=verts.device, dtype=torch.bool)
        used[valid_faces.reshape(-1)] = True
        unique_indices = used.nonzero(as_tuple=False).flatten()
        inverse = used.to(torch.int64).cumsum(0) - 1
        inv_indices = inverse[valid_faces]

        new_verts = verts[unique_indices]
        new_faces = inv_indices.view(valid_faces.shape)

        return new_verts, new_faces

    def _run_cubvh(self, grid_logit, mc_level=0.0, bounds=1.01, octree_resolution=256, **kwargs):
        """
        Extract surface mesh using the Marching Cubes algorithm.

        Args:
            grid_logit (torch.Tensor): 3D grid logits tensor representing the scalar field.
            mc_level (float): The level (iso-value) at which to extract the surface.
            bounds (Union[Tuple[float], List[float], float]): Bounding box coordinates or half side length.
            octree_resolution (int): Resolution of the octree grid.
            **kwargs: Additional keyword arguments (ignored).

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: Vertices (float32) and faces (long) on CUDA.
        """
        sparse_coords, sparse_logits = get_sparse_valid_voxels(grid_logit)
        verts, faces = sparse_marching_cubes_tiled(
            sparse_coords, sparse_logits.float(), mc_level
        )
        device = verts.device
        if isinstance(bounds, float):
            bounds = [-bounds, -bounds, -bounds, bounds, bounds, bounds]
        bbox_min = torch.tensor(bounds[0:3], device=device, dtype=torch.float32)
        bbox_size = torch.tensor(bounds[3:6], device=device, dtype=torch.float32) - bbox_min
        verts = (verts.to(dtype=torch.float32) / float(octree_resolution)) * bbox_size + bbox_min
        faces = faces.to(dtype=torch.long)
        return self._cleanup_mesh(verts, faces)

    def _run_marching_cubes(self, grid_logit, mc_level=0.0, bounds=1.01, octree_resolution=256, **kwargs):
        """Standard Marching Cubes with NaN handling."""
        # Copy first. float() on CUDA allocates a second full-resolution volume.
        volume = grid_logit.detach().cpu().float().numpy()
        verts, faces, _, _ = measure.marching_cubes(
            volume,
            level=mc_level,
            method="lewiner",
        )
        verts = torch.as_tensor(np.ascontiguousarray(verts), dtype=torch.float32)
        faces = torch.as_tensor(np.ascontiguousarray(faces), dtype=torch.long)
        if isinstance(bounds, float):
            bounds = [-bounds, -bounds, -bounds, bounds, bounds, bounds]
        bbox_min = torch.tensor(bounds[0:3], dtype=torch.float32)
        bbox_size = torch.tensor(bounds[3:6], dtype=torch.float32) - bbox_min
        verts = (verts / float(octree_resolution)) * bbox_size + bbox_min
        return self._cleanup_mesh(verts, faces)

    def __call__(self, grid_logits, mc_level=0.0, bounds=1.05, octree_resolution=1024):
        if grid_logits is None:
            return [None]
        if grid_logits.dim() == 3:
            grid_logits = grid_logits.unsqueeze(0)
        meshes = []
        empty = Mesh(
            torch.zeros((0, 3), dtype=torch.float32),
            torch.zeros((0, 3), dtype=torch.long),
        )
        for i in range(grid_logits.shape[0]):
            grid = grid_logits[i]
            try:
                verts, faces = self._run_cubvh(
                    grid,
                    mc_level=mc_level,
                    bounds=bounds,
                    octree_resolution=octree_resolution,
                )
            except Exception:
                traceback.print_exc()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                gc.collect()
                try:
                    verts, faces = self._run_marching_cubes(
                        grid,
                        mc_level=mc_level,
                        bounds=bounds,
                        octree_resolution=octree_resolution,
                    )
                except Exception:
                    traceback.print_exc()
                    meshes.append(empty)
                    continue
            meshes.append(Mesh(verts=verts, faces=faces))
        return meshes





class Mesh:
    def __init__(self, verts, faces, device=None):
        self.device = device if device is not None else verts.device
        self.verts = verts.to(self.device)
        self.faces = faces.to(self.device)

    def to_trimesh(self):
        return trimesh.Trimesh(
            vertices=self.verts.detach().cpu().numpy(),
            faces=self.faces.detach().cpu().numpy(),
            process=False,
        )

    @staticmethod
    def _remove_floater_mr(mesh, nbfaceratio):
        components = mrmeshpy.MeshComponents.getAllComponents(mesh)
        total_faces = int(mesh.topology.numValidFaces())
        min_faces = max(int(total_faces * nbfaceratio), 1)
        to_delete = mrmeshpy.FaceBitSet()
        to_delete.resize(mesh.topology.faceSize())
        n_small = 0
        for comp in components:
            if comp.count() < min_faces:
                to_delete |= comp
                n_small += 1
        if n_small == 0:
            return False
        if int(to_delete.count()) >= total_faces:
            largest = max(components, key=lambda c: c.count())
            to_delete = mrmeshpy.FaceBitSet()
            to_delete.resize(mesh.topology.faceSize())
            for comp in components:
                if comp is not largest:
                    to_delete |= comp
            if int(to_delete.count()) == 0:
                return False
        mesh.deleteFaces(to_delete)
        mesh.pack()
        return True

    def remove_floater(self, nbfaceratio=0.01):
        mesh = mrmeshnumpy.meshFromFacesVerts(self.faces.cpu().numpy(), self.verts.detach().cpu().numpy())
        if self._remove_floater_mr(mesh, nbfaceratio):
            self._update_mr(mesh)

    def simplify(self, target=2_000_000, smooth=False):
        if self.faces.shape[0] <= target:
            return
        vertices = self.verts.detach().cpu().numpy()
        faces = self.faces.cpu().numpy()
        mesh = mrmeshnumpy.meshFromFacesVerts(faces, vertices)
        self._simplify_mr(mesh, target, smooth)
        self._update_mr(mesh)

    @staticmethod
    def _simplify_mr(mesh, target, smooth):
        if int(mesh.topology.numValidFaces()) <= target:
            return
        settings = mrmeshpy.DecimateSettings()
        settings.strategy = mrmeshpy.DecimateStrategy.MinimizeError
        settings.maxError = np.inf
        settings.optimizeVertexPos = bool(smooth)
        settings.maxDeletedFaces = int(mesh.topology.numValidFaces()) - int(target)
        settings.packMesh = True
        n_faces = int(mesh.topology.numValidFaces())
        if n_faces >= 2_000_000:
            n_cpu = os.cpu_count() or 8
            settings.subdivideParts = max(2, min(16, n_cpu // 2))
            settings.decimateBetweenParts = True
            settings.minFacesInPart = 20_000
        mrmeshpy.decimateMesh(mesh, settings)
        if smooth:
            relax = mrmeshpy.MeshRelaxParams()
            relax.iterations = 10
            relax.force = 0.5
            mrmeshpy.relaxKeepVolume(mesh, relax)

    def _update_mr(self, mesh):
        vertices = mrmeshnumpy.getNumpyVerts(mesh)
        faces = mrmeshnumpy.getNumpyFaces(mesh.topology)
        self.verts = torch.from_numpy(np.ascontiguousarray(vertices, dtype=np.float32)).to(
            device=self.device, dtype=self.verts.dtype
        )
        self.faces = torch.from_numpy(np.ascontiguousarray(faces, dtype=np.int64)).to(
            device=self.device, dtype=self.faces.dtype
        )

    def postprocess_to_trimesh(self, target=100000, smooth=True, nbfaceratio=0.01):
        """Build CPU topology once; filter and decimate without GPU round trips."""
        if os.environ.get("STEP1X_MESH_BACKEND", "cuda") == "cuda" and self.verts.is_cuda and len(self.faces) > target:
            return postprocess(self.verts, self.faces, target, smooth, nbfaceratio)
        mesh = mrmeshnumpy.meshFromFacesVerts(self.faces.cpu().numpy(), self.verts.detach().cpu().numpy())
        self._remove_floater_mr(mesh, nbfaceratio)
        self._simplify_mr(mesh, target, smooth)
        return trimesh.Trimesh(vertices=np.array(mrmeshnumpy.getNumpyVerts(mesh), copy=True),
                               faces=np.array(mrmeshnumpy.getNumpyFaces(mesh.topology), copy=True),
                               process=False)


def postprocess(vertices, faces, target=100000, smooth=True, nbfaceratio=0.01):
    """GPU component filtering and decimation with MeshLib topology finishing."""
    mesh = cumesh.CuMesh()
    mesh.init(vertices.detach().float().contiguous(), faces.int().contiguous())
    mesh.get_connected_components()
    n, components = mesh.read_connected_components()
    counts = torch.bincount(components, minlength=n)
    keep = counts >= max(int(len(faces) * nbfaceratio), 1)
    if not bool(keep.any()):
        keep[counts.argmax()] = True
    ratio = float(os.environ.get("STEP1X_GPU_REDUCTION_RATIO", "0"))
    if ratio == 0:
        # Preserve original vertex indices and face order before MeshLib pack.
        # CuMesh compaction otherwise reorders vertices and changes QEM ties.
        kept_faces = faces[keep[components]].int().contiguous()
        native = mrmeshnumpy.meshFromFacesVerts(kept_faces.cpu().numpy(), vertices.detach().float().cpu().numpy())
        if not bool(keep.all()):
            native.pack()
        reduced = False
    else:
        # The native CuMesh API accepts a KEEP mask, despite its Python docstring.
        mesh.remove_faces(keep[components].contiguous())
        reduced = mesh.num_faces > max(target, int(target * ratio))
        if reduced:
            mesh.simplify(max(target, int(target * ratio)))
        v, f = mesh.read()
        native = mrmeshnumpy.meshFromFacesVerts(f.cpu().numpy(), v.cpu().numpy())
    if reduced:
        mrmeshpy.fixMultipleEdges(native)
    # Parallel collapses can leave tiny boundary loops. Fill only small loops;
    # larger boundaries retain their meaning.
    holes = native.topology.findHoleRepresentiveEdges() if reduced else []
    for edge in holes:
        if mrmeshpy.holePerimeter(native.topology, native.points, edge) <= 0.03:
            mrmeshpy.fillHole(native, edge)
    Mesh._simplify_mr(native, target, smooth)
    if reduced:
        mrmeshpy.fixMultipleEdges(native)
    return trimesh.Trimesh(
        vertices=mrmeshnumpy.getNumpyVerts(native).copy(),
        faces=mrmeshnumpy.getNumpyFaces(native.topology).copy(),
        process=False,
    )



class Step1X3DVAE(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        width = int(cfg.get("width", 768))
        heads = int(cfg.get("heads", 12))
        num_decoder_layers = int(cfg.get("num_decoder_layers", 16))
        embed_dim = int(cfg.get("embed_dim", 64))
        num_latents = int(cfg.get("num_latents", 32768))
        out_dim = int(cfg.get("out_dim", 1))
        num_freqs = int(cfg.get("num_freqs", 8))
        include_pi = bool(cfg.get("include_pi", False))
        qkv_bias = bool(cfg.get("qkv_bias", False))
        qk_norm = bool(cfg.get("qk_norm", True))
        use_ln_post = bool(cfg.get("use_ln_post", True))

        self.width = width
        self.z_scale_factor = float(cfg.get("z_scale_factor", 1.0))
        self.post_kl = nn.Linear(embed_dim, width)
        self.transformer = Transformer(
            n_ctx=num_latents,
            width=width,
            layers=num_decoder_layers,
            heads=heads,
            qkv_bias=qkv_bias,
            qk_norm=qk_norm,
        )
        self.geo_decoder = CrossAttentionDecoder(
            fourier_embedder=FourierEmbedder(
                num_freqs=num_freqs,
                include_pi=include_pi,
                input_dim=3,
            ),
            out_channels=out_dim,
            num_latents=num_latents,
            mlp_expand_ratio=4,
            downsample_ratio=1,
            enable_ln_post=use_ln_post,
            width=width,
            heads=heads,
            qkv_bias=qkv_bias,
            qk_norm=qk_norm,
            label_type="binary",
        )
        self.volume_decoder = FlashVDMVolumeDecoder()

    def decode(self, latents):
        return self.transformer(self.post_kl(latents))

    def extract_geometry(self, latents, bounds=1.05, mc_level=0.0, octree_resolution=1024) -> List[Mesh]:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        started = time.perf_counter()
        grid_logits, _, _, _ = self.volume_decoder(
            latents,
            self.geo_decoder,
            bounds=bounds,
            mc_level=mc_level,
            octree_resolution=octree_resolution,
            enable_pbar=True,
        )
        grid_logits.neg_()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        volume_done = time.perf_counter()
        extractor = CubvhExtractor()
        meshes = extractor(
            grid_logits,
            mc_level=mc_level,
            bounds=bounds,
            octree_resolution=octree_resolution,
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.extract_stages = {
            "volume_decoder": volume_done - started,
            "extractor": time.perf_counter() - volume_done,
        }
        return meshes


def _resolve_safetensors(model_dir):
    """Return (weight_files, weight_map_or_none) supporting single-file and sharded checkpoints."""
    index_path = os.path.join(model_dir, "diffusion_pytorch_model.safetensors.index.json")
    if os.path.isfile(index_path):
        weight_map = json.load(open(index_path))["weight_map"]
        files = [os.path.join(model_dir, name) for name in dict.fromkeys(weight_map.values())]
        return files, weight_map
    single_path = os.path.join(model_dir, "diffusion_pytorch_model.safetensors")
    if os.path.isfile(single_path):
        return [single_path], None
    raise FileNotFoundError(f"no diffusion_pytorch_model.safetensors found in {model_dir}")


def _read_tensor_shape(model_dir, key):
    files, weight_map = _resolve_safetensors(model_dir)
    if weight_map is not None:
        if key not in weight_map:
            return None
        target = os.path.join(model_dir, weight_map[key])
        with safe_open(target, framework="pt", device="cpu") as handle:
            return tuple(handle.get_slice(key).get_shape())
    for path in files:
        with safe_open(path, framework="pt", device="cpu") as handle:
            if key in handle.keys():
                return tuple(handle.get_slice(key).get_shape())
    return None


def _remap_dino_key(name):
    """Map Transformers 4.x DINOv2 attention parameter names to Transformers 5.x names."""
    replacements = (
        (".attention.attention.query.", ".attention.q_proj."),
        (".attention.attention.key.", ".attention.k_proj."),
        (".attention.attention.value.", ".attention.v_proj."),
        (".attention.output.dense.", ".attention.o_proj."),
    )
    for old, new in replacements:
        if old in name:
            return name.replace(old, new)
    return name


def _dino_key_for_target(name, expected):
    """Resolve checkpoint projection names against the installed Transformers model."""
    if name in expected:
        return name
    forward = _remap_dino_key(name)
    if forward in expected:
        return forward
    projections = {'q_proj': 'attention.query', 'k_proj': 'attention.key',
                   'v_proj': 'attention.value', 'o_proj': 'output.dense'}
    before, sep, tail = name.partition('.attention.')
    projection, dot, suffix = tail.partition('.')
    if sep and dot and projection in projections:
        reverse = before + sep + projections[projection] + dot + suffix
        if reverse in expected:
            return reverse
    return name


def _copy_dino_safetensors(dino, paths, prefix="dino_model."):
    slots = dict(dino.named_parameters())
    slots.update(dino.named_buffers())
    expected = set(dino.state_dict())
    filled = set()
    for path in paths:
        with safe_open(path, framework="pt", device="cpu") as handle:
            for key in handle.keys():
                if prefix and not key.startswith(prefix):
                    continue
                name = key[len(prefix):] if prefix else key
                name = _dino_key_for_target(name, expected)
                if name not in expected:
                    raise RuntimeError(f"Unexpected DINOv2 parameter: {key}")
                if name in filled:
                    raise RuntimeError(f"Duplicate DINOv2 parameter: {name}")
                value = handle.get_tensor(key)
                with torch.no_grad():
                    slots[name].copy_(value)
                filled.add(name)
                del value
    missing = expected - filled
    if missing:
        sample = ", ".join(sorted(missing)[:8])
        raise RuntimeError(f"missing {len(missing)} weights, for example {sample}")


def _build_dino_backbone(dino_cfg):
    model_type = dino_cfg.get("model_type")
    architectures = dino_cfg.get("architectures") or []
    if model_type == "dinov2_with_registers" or "Dinov2WithRegistersModel" in architectures:
        return Dinov2WithRegistersModel(Dinov2WithRegistersModel.config_class.from_dict(dino_cfg))
    return Dinov2Model(Dinov2Model.config_class.from_dict(dino_cfg))


def _copy_safetensors(module, paths, prefix=""):
    slots = dict(module.named_parameters())
    slots.update(module.named_buffers())
    expected = set(module.state_dict())
    filled = set()
    for path in paths:
        with safe_open(path, framework="pt", device="cpu") as handle:
            for key in handle.keys():
                if prefix and not key.startswith(prefix):
                    continue
                name = key[len(prefix):] if prefix else key
                if name not in expected:
                    continue
                value = handle.get_tensor(key)
                with torch.no_grad():
                    slots[name].copy_(value)
                filled.add(name)
                del value
    missing = expected - filled
    if missing:
        sample = ", ".join(sorted(missing)[:8])
        raise RuntimeError(f"missing {len(missing)} weights, for example {sample}")



# Match the Image2VecsetPipeline view order, with camera IDs 0000..0005.
MULTIVIEW_NAMES = (
    "image_front",
    "image_right",
    "image_back",
    "image_left",
    "image_top",
    "image_down",
)
_VIEW_STEMS = {
    "image_front": ("image_front", "front", "0"),
    "image_right": ("image_right", "right", "1"),
    "image_back": ("image_back", "back", "2"),
    "image_left": ("image_left", "left", "3"),
    "image_top": ("image_top", "top", "4"),
    "image_down": ("image_down", "down", "5"),
}
_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}


class ModLN(nn.Module):
    """Camera-conditioned affine modulation without gating.

    Used when training sets `camera_embeds_inject_strategy=modln` and `modln_with_gate=false`.
    Checkpoint keys are `modln.mlp.1.*`; the architecture must match training.
    """

    def __init__(self, inner_dim: int, mod_dim: int = 1024):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(mod_dim, inner_dim * 2),
        )
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.zeros_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor, condition: torch.Tensor):
        """Modulate each view's DINO tokens with its camera embedding.

        Args:
            x: Visual tokens with shape `[N, M, C]`.
            condition: Camera embeddings with shape `[N, C_mod]`.

        Returns:
            Modulated tokens with the same shape as `x`.
        """
        shift, scale = self.mlp(condition).unsqueeze(1).chunk(2, dim=-1)
        return x * (1 + scale) + shift


class ModLNwithGate(nn.Module):
    """Gated camera-conditioned modulation.

    The nv6 configuration uses `modln_with_gate=true`. Match the training architecture
    so view indices are added before missing views are replaced with empty conditions.
    """

    def __init__(self, inner_dim: int, mod_dim: int = 1024):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(mod_dim, inner_dim * 3),
        )
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.zeros_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor, condition: torch.Tensor):
        """Apply gated affine modulation with camera embeddings.

        Args:
            x: Visual tokens with shape `[N, M, C]`.
            condition: Camera embeddings with shape `[N, C_mod]`.

        Returns:
            Modulated tokens with the same shape as `x`.
        """
        shift, scale, gate = self.mlp(condition).unsqueeze(1).chunk(3, dim=-1)
        return x + (x * (1 + scale) + shift) * gate


def _index_sincos_camera(embed_dim, positions):
    """Encode view indices with 1D sin/cos, matching training's `get_1d_sincos_pos_embed_from_grid`."""
    if embed_dim % 2 != 0:
        raise ValueError(f"camera embed dim must be even, got {embed_dim}")
    omega = np.arange(embed_dim // 2, dtype=np.float64)
    omega /= embed_dim / 2.0
    omega = 1.0 / 10000 ** omega
    pos = np.asarray(positions, dtype=np.float64).reshape(-1)
    out = np.einsum("m,d->md", pos, omega)
    return torch.from_numpy(np.concatenate([np.sin(out), np.cos(out)], axis=1)).float()




class Dinov2Condition(nn.Module):
    """DINO visual conditioning for a single view or fixed-order multiple views.

    For multiple views, inject index_sincos camera conditions in 0000.. order and flatten
    the output to `(1, n_views * L, D)` for DiT cross-attention. Keep missing views here;
    the pipeline replaces them with `empty_visual_cond`, matching Image2VecsetPipeline.
    """

    def __init__(self, model_dir):
        super().__init__()
        cfg = json.load(open(os.path.join(model_dir, "config.json")))
        self.image_size = int(cfg["image_size"])
        self.n_views = int(cfg.get("n_views", 1))
        self.encode_camera = bool(cfg.get("encode_camera", False))
        self.camera_embeds_type = cfg.get("camera_embeds_type", "index_sincos")
        self.camera_embeds_inject_strategy = cfg.get("camera_embeds_inject_strategy", "add")
        self.camera_embeds_index_mapping = {
            str(key): int(value)
            for key, value in (cfg.get("camera_embeds_index_mapping") or {}).items()
        }
        self.encode_ccm = bool(cfg.get("encode_ccm", False))
        self.encode_normal = bool(cfg.get("encode_normal", False))
        self.require_mask = bool(cfg.get("require_mask", False))
        if not bool(cfg.get("zero_uncond_embeds", True)):
            raise NotImplementedError(
                "empty_visual_cond with zero_uncond_embeds=False is not implemented."
            )
        if self.image_size % 14 != 0:
            raise ValueError(f"image_size must be divisible by 14, got {self.image_size}")

        weight_path = os.path.join(model_dir, "diffusion_pytorch_model.safetensors")
        self.dino = _build_dino_backbone(cfg["dino_model_config"])
        self.num_register_tokens = (
            int(self.dino.config.num_register_tokens)
            if isinstance(self.dino, Dinov2WithRegistersModel)
            else 0
        )
        _copy_dino_safetensors(self.dino, [weight_path], prefix="dino_model.")
        self.processor = BitImageProcessor.from_dict(cfg["image_preprocess_dino_config"])
        hidden = int(self.dino.config.hidden_size)
        camera_cond_dim = cfg.get("camera_cond_dim")
        self.camera_cond_dim = hidden if camera_cond_dim is None else int(camera_cond_dim)
        self.modln = None
        if self.encode_camera:
            if self.camera_embeds_type != "index_sincos":
                raise NotImplementedError(
                    f"only camera_embeds_type=index_sincos is supported, got {self.camera_embeds_type}"
                )
            if self.camera_embeds_inject_strategy == "modln":
                modln_cls = ModLNwithGate if bool(cfg.get("modln_with_gate", False)) else ModLN
                self.modln = modln_cls(hidden, self.camera_cond_dim)
                _copy_safetensors(self.modln, [weight_path], prefix="modln.")
            elif self.camera_embeds_inject_strategy == "add":
                if self.camera_cond_dim != hidden:
                    raise ValueError(
                        "camera_embeds_inject_strategy=add requires camera_cond_dim == hidden_size"
                    )
            else:
                raise NotImplementedError(
                    f"unknown camera_embeds_inject_strategy: {self.camera_embeds_inject_strategy}"
                )
            positions = []
            for index in range(self.n_views):
                name = f"{index:04d}"
                if name not in self.camera_embeds_index_mapping:
                    raise KeyError(f"camera_embeds_index_mapping has no {name}")
                positions.append(self.camera_embeds_index_mapping[name])
            self.register_buffer(
                "index_sincos_camera",
                _index_sincos_camera(self.camera_cond_dim, positions),
                persistent=False,
            )
        tokens = (self.image_size // 14) ** 2 + 1
        self.register_buffer(
            "empty_visual_cond",
            torch.zeros(self.n_views, tokens, hidden),
            persistent=False,
        )
        self.dino.eval()

    def uncond_embeds(self, device, dtype):
        empty = self.empty_visual_cond.to(device=device, dtype=dtype)
        return empty.reshape(1, -1, empty.shape[-1])

    def encode_image(self, images):
        if len(images) != self.n_views:
            raise ValueError(f"expected {self.n_views} images, got {len(images)}")
        pixels = self.processor.preprocess(
            images,
            return_tensors="pt",
            do_convert_rgb=True,
            do_rescale=True,
            do_resize=True,
            size=self.image_size,
            crop_size=self.image_size,
        ).pixel_values
        weight = next(self.dino.parameters())
        pixels = pixels.to(device=weight.device, dtype=weight.dtype)
        hidden = self.dino(pixels).last_hidden_state
        if self.num_register_tokens:
            hidden = torch.cat([hidden[:, :1], hidden[:, self.num_register_tokens + 1 :]], dim=1)
        if self.n_views == 1:
            return hidden
        if not self.encode_camera:
            raise RuntimeError("multi-view encoding requires encode_camera=True")
        camera_cond = self.index_sincos_camera.to(device=hidden.device, dtype=hidden.dtype)
        if self.camera_embeds_inject_strategy == "add":
            hidden = hidden + camera_cond.unsqueeze(1)
        else:
            hidden = self.modln(hidden, camera_cond)
        return hidden.reshape(1, -1, hidden.shape[-1])


class ApprovedAlphaProcessor(nn.Module):
    """Use reviewed PNG alpha; never load checkpoint-supplied Python modules."""

    def __init__(self, image_size):
        super().__init__()
        self.image_size = image_size

    @staticmethod
    def to_tensor(image, device):
        if isinstance(image, (str, os.PathLike)):
            image = PIL.Image.open(image)
        image = image.convert("RGBA")
        tensor = torch.from_numpy(np.array(image, copy=True))
        tensor = tensor.to(device=device, dtype=torch.float32).div_(255.0)
        return tensor.permute(2, 0, 1).unsqueeze(0).contiguous()

    @staticmethod
    def to_pil(rgba):
        array = (rgba[0].permute(1, 2, 0).clamp(0, 1) * 255.0).round().to(torch.uint8).cpu().numpy()
        return PIL.Image.fromarray(array, mode="RGBA")

    @staticmethod
    def _pad(rgb, alpha, out_h, out_w):
        top = (out_h - rgb.shape[2]) // 2
        left = (out_w - rgb.shape[3]) // 2
        canvas_rgb = rgb.new_ones(1, 3, out_h, out_w)
        canvas_alpha = rgb.new_zeros(1, 1, out_h, out_w)
        canvas_rgb[:, :, top : top + rgb.shape[2], left : left + rgb.shape[3]] = rgb
        canvas_alpha[:, :, top : top + alpha.shape[2], left : left + alpha.shape[3]] = alpha
        return canvas_rgb, canvas_alpha

    @torch.inference_mode()
    def forward(self, rgba):
        return prepare_approved_alpha(self, rgba, self.image_size)


class _InitLog:
    def __init__(self, total):
        self.total = int(total)
        self.index = 0
        self.width = len(str(self.total))

    def __call__(self, name, started):
        self.index += 1
        elapsed = time.perf_counter() - started
        tqdm.write(f"[{self.index:>{self.width}}/{self.total}] {name} {elapsed:.3f}s")




def _smd_segments(num_steps, final_step_size_scale, shift, prediction_type, min_t, max_t):
    """Model-time segments from the SMD raw grid. The last knot is scaled, then clamped."""
    steps = int(num_steps)
    if steps < 1:
        raise ValueError(f"num_inference_steps must be >= 1, got {num_steps}")
    shift = float(shift)
    if shift <= 0.0:
        raise ValueError(f"time_shift must be > 0, got {shift}")
    scale = max(float(final_step_size_scale), 1e-4)
    base = 1.0 / (steps - 1 + scale)
    raw = [1.0]
    for step_id in range(steps):
        raw.append(raw[-1] - base * (scale if step_id == steps - 1 else 1.0))
    raw[-1] = 0.0

    def warp(value):
        value = min(max(float(value), 0.0), 1.0)
        return shift * value / (1.0 + (shift - 1.0) * value)

    sigma = [min(max(warp(value), float(min_t)), float(max_t)) for value in raw]
    if any(left <= right for left, right in zip(sigma, sigma[1:])):
        raise ValueError(f"clamped noise knots are not strictly decreasing: {sigma}")
    prediction_type = str(prediction_type).strip().lower()
    if prediction_type == "neg_v":
        model_t = [1.0 - value for value in sigma]
    elif prediction_type in ("v", "x"):
        model_t = list(sigma)
    else:
        raise ValueError(f"prediction_type must be v, x, or neg_v, got {prediction_type!r}")
    return list(zip(model_t[:-1], model_t[1:]))


def _smd_noise_scale(t, sigma_min, prediction_type):
    prediction_type = str(prediction_type).strip().lower()
    if prediction_type in ("v", "x"):
        return sigma_min + (1.0 - sigma_min) * t
    if prediction_type == "neg_v":
        return sigma_min + (1.0 - sigma_min) * (1.0 - t)
    raise ValueError(f"prediction_type must be v, x, or neg_v, got {prediction_type!r}")


class Step1X3DMVSMDPipelineOutput(BaseOutput):
    """Image-to-mesh inference output.

    For a single view, `image` is one preprocessed image. Multiple views follow
    front/right/back/left/top/down order, with None for missing views.
    """

    image: Union[PIL.Image.Image, List[Optional[PIL.Image.Image]]]
    mesh: trimesh.Trimesh
    timings: dict


class Step1X3DMVSMDPipeline(DiffusionPipeline):
    """Step1X-3D multi-view image-to-mesh inference with four-step SMD sampling."""
    num_tokens_list = [4096, 8192, 16384, 32768]
    sample_steps = 4
    final_step_size_scale = 1.0
    schedule_min_t = 1.0e-4
    schedule_max_t = 0.999
    sigma_min = 1.0e-5

    def __init__(self, scheduler, vae, transformer, visual_condition, visual_background_remover):
        super().__init__()
        self.register_modules(
            scheduler=scheduler,
            vae=vae,
            transformer=transformer,
            visual_condition=visual_condition,
            visual_background_remover=visual_background_remover,
        )

    @classmethod
    def from_pretrained(cls, model_path):
        disable_progress_bar()
        model_path = os.path.abspath(model_path)
        dit_dir = os.path.join(model_path, "transformer")
        dit_cfg = json.load(open(os.path.join(dit_dir, "config.json")))
        dit_files, _ = _resolve_safetensors(dit_dir)
        sobol_shape = _read_tensor_shape(dit_dir, "dit_model.sobol_ot_xyz")
        if sobol_shape is None:
            sobol_shape = tuple(dit_cfg.get("sobol_ot_xyz_shape") or (32768, 3))
        token_lengths = [
            num_tokens for num_tokens in cls.num_tokens_list if num_tokens <= int(sobol_shape[0])
        ]
        log = _InitLog(4 + 4 + 1 + 2 + len(token_lengths))

        started = time.perf_counter()
        scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
            os.path.join(model_path, "scheduler")
        )
        vae_cfg = json.load(open(os.path.join(model_path, "vae", "config.json")))
        vae_weights = os.path.join(model_path, "vae", "diffusion_pytorch_model.safetensors")
        vae = Step1X3DVAE(vae_cfg)
        _copy_safetensors(vae.post_kl, [vae_weights], prefix="post_kl.")
        _copy_safetensors(vae.transformer, [vae_weights], prefix="transformer.")
        _copy_safetensors(vae.geo_decoder, [vae_weights], prefix="decoder.")
        log("load vae", started)

        started = time.perf_counter()
        transformer = FluxTransformer1DModel(
            num_attention_heads=int(dit_cfg.get("num_heads", 20)),
            width=int(dit_cfg.get("width", 1280)),
            in_channels=int(dit_cfg.get("input_channels", 64)),
            num_layers=int(dit_cfg.get("layers", 12)),
            num_single_layers=int(dit_cfg.get("num_single_layers", 24)),
            cross_attention_dim=int(dit_cfg.get("condition_dim", 1024)),
            num_train_timesteps=int(dit_cfg.get("num_train_timesteps", 1000)),
            use_sobol_ot_pe=bool(dit_cfg.get("use_sobol_ot_pe", True)),
            sobol_ot_pe_kwargs=dit_cfg.get("sobol_ot_pe_kwargs"),
            sobol_ot_xyz_shape=sobol_shape,
        )
        _copy_safetensors(transformer, dit_files, prefix="dit_model.")
        log("load transformer", started)

        started = time.perf_counter()
        visual_condition = Dinov2Condition(os.path.join(model_path, "visual_condition"))
        log("load visual_condition", started)

        started = time.perf_counter()
        visual_background_remover = ApprovedAlphaProcessor(visual_condition.image_size)
        log("load visual_background_remover", started)

        scheduler_cfg = json.load(open(os.path.join(model_path, "scheduler", "scheduler_config.json")))
        pipe = cls(scheduler, vae, transformer, visual_condition, visual_background_remover)
        pipe.prediction_type = str(dit_cfg["prediction_type"]).strip().lower()
        pipe.z_scale_factor = float(vae.z_scale_factor)
        pipe.smd_segments = _smd_segments(
            cls.sample_steps,
            cls.final_step_size_scale,
            float(scheduler_cfg["shift"]),
            pipe.prediction_type,
            cls.schedule_min_t,
            cls.schedule_max_t,
        )
        pipe.vae.eval()
        pipe.transformer.eval()
        pipe.visual_condition.eval()
        pipe.visual_background_remover.eval()
        pipe._compile_and_warmup(log, token_lengths)
        if os.environ.get("STEP1X_GRID_KERNELS", "1") != "0":
            warm_grid = torch.zeros((17, 17, 17), device="cuda", dtype=torch.bfloat16)
            extract_near_surface_volume_fn(warm_grid, 0.0)
            _positive_dilate(warm_grid.unsqueeze(0))
            _valid_voxel_mask(warm_grid)
            torch.cuda.synchronize()
        if os.environ.get("STEP1X_MESH_BACKEND", "cuda") == "cuda":
            warm_mesh = trimesh.creation.icosphere(subdivisions=2)
            postprocess(
                torch.tensor(warm_mesh.vertices, device="cuda", dtype=torch.float32),
                torch.tensor(warm_mesh.faces, device="cuda", dtype=torch.int32),
                target=100,
            )
            torch.cuda.synchronize()
        return pipe

    @staticmethod
    def _compile_module(module, name, dynamic=False):
        try:
            return torch.compile(module, mode="default", dynamic=dynamic, fullgraph=False)
        except Exception:
            return module

    def _compile_and_warmup(self, log, token_lengths):
        device = torch.device("cuda")
        dynamo_config.cache_size_limit = max(int(getattr(dynamo_config, "cache_size_limit", 8)), 64)

        started = time.perf_counter()
        self.visual_background_remover.to(device)
        torch.cuda.synchronize()
        log("visual_background_remover to device", started)

        started = time.perf_counter()
        self.visual_condition.to(device=device, dtype=torch.bfloat16)
        torch.cuda.synchronize()
        log("visual_condition to device", started)

        started = time.perf_counter()
        nn.Module.to(self.transformer, device=device, dtype=torch.bfloat16)
        torch.cuda.synchronize()
        log("transformer to device", started)

        started = time.perf_counter()
        self.vae.to(device=device, dtype=torch.bfloat16)
        torch.cuda.synchronize()
        log("vae to device", started)

        started = time.perf_counter()
        self.visual_condition.dino = self._compile_module(
            self.visual_condition.dino, "visual_condition.dino"
        )
        for index in range(len(self.transformer.transformer_blocks)):
            self.transformer.transformer_blocks[index] = self._compile_module(
                self.transformer.transformer_blocks[index],
                f"transformer.transformer_blocks.{index}",
            )
        for index in range(len(self.transformer.single_transformer_blocks)):
            self.transformer.single_transformer_blocks[index] = self._compile_module(
                self.transformer.single_transformer_blocks[index],
                f"transformer.single_transformer_blocks.{index}",
            )
        self.vae.decode = self._compile_module(self.vae.decode, "vae.decode")
        log("compile wrappers", started)

        rgba = torch.zeros(1, 4, 800, 600, device=device, dtype=torch.float32)
        rgba[:, 0, 80:720, 60:540] = 0.75
        rgba[:, 1, 80:720, 60:540] = 0.45
        rgba[:, 2, 80:720, 60:540] = 0.25
        rgba[:, 3, 80:720, 60:540] = 1.0
        fake_views = [
            PIL.Image.new(
                "RGB",
                (self.visual_condition.image_size, self.visual_condition.image_size),
                (64, 64, 64),
            )
            for _ in range(int(self.visual_condition.n_views))
        ]
        with torch.inference_mode():
            started = time.perf_counter()
            self.visual_background_remover(rgba)
            torch.cuda.synchronize()
            log("warmup visual_background_remover", started)

            started = time.perf_counter()
            visual_cond, _ = self._encode_multiview(fake_views)
            torch.cuda.synchronize()
            log("warmup visual_condition", started)

            for num_tokens in token_lengths:
                started = time.perf_counter()
                latents = torch.randn(1, num_tokens, self.transformer.in_channels, device=device, dtype=torch.bfloat16)
                for t_start, _t_end in self.smd_segments:
                    timestep = torch.full((1,), t_start, device=device, dtype=torch.bfloat16)
                    self.transformer(latents, timestep, visual_cond)
                self.vae.decode(latents / self.z_scale_factor)
                torch.cuda.synchronize()
                log(f"warmup transformer with {num_tokens} tokens", started)

            queries = torch.zeros(256, 3, device=device, dtype=torch.float32)
            for side in (127, 253, 381, 505, 633, 761):
                coarse = torch.empty((side, side, side), device=device, dtype=torch.bfloat16)
                coarse_surface_mask(
                    queries,
                    coarse,
                    [-1.05] * 3 + [1.05] * 3,
                    self.vae.volume_decoder.surface_margin,
                )
                del coarse
            torch.cuda.synchronize()
            if hasattr(self.vae.geo_decoder, "surface_mlp"):
                self.vae.geo_decoder.surface_mlp(
                    torch.zeros(1, 4096, self.vae.width, device=device, dtype=torch.bfloat16)
                )
                torch.cuda.synchronize()

    def _collect_views(
        self,
        image_front,
        image_right,
        image_back,
        image_left,
        image_top,
        image_down,
    ):
        named = {
            "image_front": image_front,
            "image_right": image_right,
            "image_back": image_back,
            "image_left": image_left,
            "image_top": image_top,
            "image_down": image_down,
        }
        n_views = int(self.visual_condition.n_views)
        if n_views not in (1, 4, 6):
            raise NotImplementedError(f"only n_views=1, 4 or 6 is supported, got {n_views}")
        extra = [name for name in MULTIVIEW_NAMES[n_views:] if named[name] is not None]
        if extra:
            raise ValueError(f"n_views={n_views} does not accept {extra}")
        views = [named[name] for name in MULTIVIEW_NAMES[:n_views]]
        if not any(view is not None for view in views):
            raise ValueError("at least one view must be kept")
        for view in views:
            if view is not None and not isinstance(view, (str, os.PathLike, PIL.Image.Image)):
                raise TypeError(f"view must be a path, PIL.Image or None, got {type(view)}")
        if n_views > 1:
            for index, view in enumerate(views):
                if view is not None:
                    name = f"{index:04d}"
                    if name not in self.visual_condition.camera_embeds_index_mapping:
                        raise KeyError(f"camera_embeds_index_mapping has no {name}")
        return views

    def _encode_multiview(self, images):
        condition = self.visual_condition
        n_views = int(condition.n_views)
        if len(images) != n_views:
            raise ValueError(f"expected {n_views} views, got {len(images)}")
        dropped = [image is None for image in images]
        if all(dropped):
            raise ValueError("at least one view must be kept")
        images_for_encode = list(images)
        if any(dropped):
            placeholder = PIL.Image.new(
                "RGB", (condition.image_size, condition.image_size), (255, 255, 255)
            )
            images_for_encode = [
                image if image is not None else placeholder for image in images_for_encode
            ]
        visual_cond = condition.encode_image(images_for_encode)
        if any(dropped):
            visual_cond = visual_cond.unflatten(1, (n_views, -1))
            visual_cond = torch.where(
                torch.tensor(dropped, device=visual_cond.device, dtype=torch.bool).view(1, -1, 1, 1),
                condition.empty_visual_cond.to(
                    device=visual_cond.device, dtype=visual_cond.dtype
                ).unsqueeze(0),
                visual_cond,
            )
            visual_cond = visual_cond.flatten(1, 2)
        uncond_visual_cond = condition.uncond_embeds(visual_cond.device, visual_cond.dtype)
        return visual_cond, uncond_visual_cond

    @torch.inference_mode()
    def __call__(
        self,
        image_front=None,
        image_right=None,
        image_back=None,
        image_left=None,
        image_top=None,
        image_down=None,
        num_tokens=4096,
        num_faces=100000,
        mesh_resolution=1024,
        smooth=True,
        seed=666,
    ):
        """Generate a mesh from optional orthographic views with four-step SMD sampling.

        Preserve approved alpha masks and crop each view on white; replace missing views with empty visual conditions after encoding.
        Teacher CFG is distilled into the student weights; sampling follows the fixed four-segment SMD Euler schedule used in training.
        """
        device = torch.device("cuda")
        num_tokens = int(num_tokens)
        sobol_len = int(self.transformer.sobol_ot_xyz.shape[0])
        if num_tokens < 4096 or num_tokens > 32768 or num_tokens % 4096 != 0:
            raise ValueError(
                f"num_tokens must be a multiple of 4096 between 4096 and 32768, got {num_tokens}"
            )
        if num_tokens > sobol_len:
            raise ValueError(
                f"num_tokens={num_tokens} exceeds the sobol_xyz length {sobol_len} in the weights"
            )
        views = self._collect_views(
            image_front, image_right, image_back, image_left, image_top, image_down
        )
        torch.cuda.synchronize()
        started = time.perf_counter()

        image_pil = []
        for view in views:
            if view is None:
                image_pil.append(None)
                continue
            image_pil.append(
                ApprovedAlphaProcessor.to_pil(
                    self.visual_background_remover(ApprovedAlphaProcessor.to_tensor(view, device))
                )
            )
        torch.cuda.synchronize()
        preprocess_done = time.perf_counter()

        visual_cond, _ = self._encode_multiview(image_pil)
        generator = None if seed is None else torch.Generator(device=device).manual_seed(int(seed))
        noise = torch.randn(
            (1, num_tokens, self.transformer.in_channels),
            generator=generator,
            device=device,
            dtype=torch.bfloat16,
        )
        t0 = float(self.smd_segments[0][0])
        latents = noise * _smd_noise_scale(t0, self.sigma_min, self.prediction_type)
        for t_start, t_end in self.smd_segments:
            t_model = torch.full((latents.shape[0],), t_start, device=device, dtype=torch.bfloat16)
            pred = self.transformer(latents, t_model, visual_cond)
            latents = latents + pred.to(dtype=latents.dtype) * (float(t_end) - float(t_start))
        torch.cuda.synchronize()
        denoise_done = time.perf_counter()

        decoded = self.vae.decode(latents / self.z_scale_factor)
        torch.cuda.synchronize()
        decode_done = time.perf_counter()

        meshes = self.vae.extract_geometry(
            decoded,
            bounds=1.05,
            mc_level=0.0,
            octree_resolution=int(mesh_resolution),
        )
        torch.cuda.synchronize()
        extract_done = time.perf_counter()

        mesh = meshes[0].postprocess_to_trimesh(int(num_faces), smooth=smooth)
        mesh.visual = trimesh.visual.TextureVisuals(
            material=trimesh.visual.material.PBRMaterial(
                baseColorFactor=(255, 255, 255),
                main_color=(255, 255, 255),
                metallicFactor=0.05,
                roughnessFactor=1.0,
            )
        )
        torch.cuda.synchronize()
        postprocess_done = time.perf_counter()
        extract_stages = self.vae.extract_stages
        timings = {
            "preprocess": preprocess_done - started,
            "denoise": denoise_done - preprocess_done,
            "decode": decode_done - denoise_done,
            "extract": extract_done - decode_done,
            "volume_decoder": extract_stages["volume_decoder"],
            "extractor": extract_stages["extractor"],
            "postprocess": postprocess_done - extract_done,
            "__call__": postprocess_done - started,
        }
        image_out = image_pil[0] if len(image_pil) == 1 else image_pil
        return Step1X3DMVSMDPipelineOutput(image=image_out, mesh=mesh, timings=timings)
