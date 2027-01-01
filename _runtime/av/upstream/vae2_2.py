# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
# Modifications Copyright (c) 2025-2026 SandAI. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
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
# The Wan2.2 VAE, from https://github.com/Wan-Video/Wan2.2 (wan/modules/vae2_2.py). Modified by SandAI: the blocks
# are compiled with torch.compile, encode / decode take one tensor, some names are changed and the training-only
# code is removed.
# Modified for ComfyUI-MAGI2Wrapper: encoder-only Wan2.2 VAE with a 2D
# first-frame fast path (FrameEncoder) and an uncompiled causal 3D encoder
# (VideoEncoder) for multi-frame reference videos.
"""Wan 2.2 VAE encoders for MAGI-2 I2V first frames and R2V visual references."""

import torch
from torch import nn
import torch.nn.functional as F
from einops import rearrange

from .turbo_vaed import latent_stats

_CACHE_T = 2


class _RMSNorm(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.scale = channels**0.5
        self.gamma = nn.Parameter(torch.ones(channels, 1, 1))

    def forward(self, x):
        return F.normalize(x, dim=1) * self.scale * self.gamma


class _Residual(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.residual = nn.Sequential(
            _RMSNorm(cin), nn.SiLU(), nn.Conv2d(cin, cout, 3, padding=1),
            _RMSNorm(cout), nn.SiLU(), nn.Identity(), nn.Conv2d(cout, cout, 3, padding=1),
        )
        self.shortcut = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x):
        return self.residual(x) + self.shortcut(x)


class _Attention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm = _RMSNorm(channels)
        self.to_qkv = nn.Conv2d(channels, 3 * channels, 1)
        self.proj = nn.Conv2d(channels, channels, 1)

    def forward(self, x):
        q, k, v = self.to_qkv(self.norm(x)).flatten(2).transpose(1, 2).contiguous().chunk(3, -1)
        out = F.scaled_dot_product_attention(q[:, None], k[:, None], v[:, None])
        return x + self.proj(out[:, 0].transpose(1, 2).reshape_as(x))


class _Downsample(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.resample = nn.Sequential(
            nn.ZeroPad2d((0, 1, 0, 1)), nn.Conv2d(channels, channels, 3, stride=2),
        )

    def forward(self, x):
        # The temporal convolution is skipped on Wan's first frame.
        return self.resample(x)


class _DownBlock(nn.Module):
    def __init__(self, cin, cout, temporal, spatial=True):
        super().__init__()
        self.cout = cout
        self.temporal = temporal
        self.stride = 2 if spatial else 1
        self.downsamples = nn.Sequential(_Residual(cin, cout), _Residual(cout, cout))
        if spatial:
            self.downsamples.append(_Downsample(cout))

    def forward(self, x):
        # Wan AvgDown3D prepends a zero frame before temporal downsampling.
        residual = x[:, :, None]
        if self.temporal:
            residual = F.pad(residual, (0, 0, 0, 0, 1, 0))
        residual = rearrange(residual, "b c t (h j) (w k) -> b (c t j k) h w", j=self.stride, k=self.stride)
        residual = rearrange(residual, "b (o g) h w -> b o g h w", o=self.cout).mean(2)
        return self.downsamples(x) + residual


class FrameEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Module()
        self.encoder.conv1 = nn.Conv2d(12, 160, 3, padding=1)
        self.encoder.downsamples = nn.Sequential(
            _DownBlock(160, 160, False),
            _DownBlock(160, 320, True),
            _DownBlock(320, 640, True),
            _DownBlock(640, 640, False, spatial=False),
        )
        self.encoder.middle = nn.Sequential(_Residual(640, 640), _Attention(640), _Residual(640, 640))
        self.encoder.head = nn.Sequential(_RMSNorm(640), nn.SiLU(), nn.Conv2d(640, 96, 3, padding=1))
        self.conv1 = nn.Conv2d(96, 96, 1)

    def forward(self, x):
        x = rearrange(x, "b c (h q) (w r) -> b (c r q) h w", q=2, r=2)
        x = self.encoder.downsamples(self.encoder.conv1(x))
        mu = self.conv1(self.encoder.head(self.encoder.middle(x))).chunk(2, 1)[0]
        mean, inv_std = (t.view(1, 48, 1, 1).to(mu) for t in latent_stats())
        return ((mu - mean) * inv_std).unsqueeze(2)


def load_encoder(path, device):
    tensors = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    with torch.device("meta"):
        model = FrameEncoder()
    weights = {}
    for key in model.state_dict():
        w = tensors[key]
        if w.ndim == 5:
            # At t=0 every earlier input to a causal 3D convolution is padding.
            w = w[:, :, -1].contiguous()
        if key.endswith(".gamma") and w.ndim == 4:
            w = w.squeeze(1)
        weights[key] = w
    model.load_state_dict(weights, assign=True)
    return model.eval().requires_grad_(False).to(device=device, dtype=torch.float32)


# ---------------------------------------------------------------------------
# Causal 3D encoder for multi-frame reference videos (and still images)
# ---------------------------------------------------------------------------


class _CausalConv3d(nn.Conv3d):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._padding = (
            self.padding[2],
            self.padding[2],
            self.padding[1],
            self.padding[1],
            2 * self.padding[0],
            0,
        )
        self.padding = (0, 0, 0)

    def forward(self, x, cache_x=None):
        padding = list(self._padding)
        if cache_x is not None and self._padding[4] > 0:
            cache_x = cache_x.to(x.device)
            x = torch.cat([cache_x, x], dim=2)
            padding[4] -= cache_x.shape[2]
        x = F.pad(x, padding)
        return super().forward(x)


class _RMSNorm3d(nn.Module):
    def __init__(self, channels, images=False):
        super().__init__()
        self.scale = channels**0.5
        shape = (channels, 1, 1) if images else (channels, 1, 1, 1)
        self.gamma = nn.Parameter(torch.ones(shape))

    def forward(self, x):
        return F.normalize(x, dim=1) * self.scale * self.gamma


class _Resample3d(nn.Module):
    def __init__(self, channels, temporal):
        super().__init__()
        self.temporal = temporal
        self.resample = nn.Sequential(
            nn.ZeroPad2d((0, 1, 0, 1)), nn.Conv2d(channels, channels, 3, stride=(2, 2)),
        )
        if temporal:
            self.time_conv = _CausalConv3d(channels, channels, (3, 1, 1), stride=(2, 1, 1), padding=(0, 0, 0))

    def forward(self, x, feat_cache=None, feat_idx=None):
        t = x.shape[2]
        x = rearrange(x, "b c t h w -> (b t) c h w")
        x = self.resample(x)
        x = rearrange(x, "(b t) c h w -> b c t h w", t=t)
        if self.temporal and feat_cache is not None:
            idx = feat_idx[0]
            if feat_cache[idx] is None:
                feat_cache[idx] = x.clone()
                feat_idx[0] += 1
            else:
                cache_x = x[:, :, -1:, :, :].clone()
                x = self.time_conv(torch.cat([feat_cache[idx][:, :, -1:, :, :], x], dim=2))
                feat_cache[idx] = cache_x
                feat_idx[0] += 1
        return x


class _Residual3d(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.residual = nn.Sequential(
            _RMSNorm3d(cin, images=False),
            nn.SiLU(),
            _CausalConv3d(cin, cout, 3, padding=1),
            _RMSNorm3d(cout, images=False),
            nn.SiLU(),
            nn.Dropout(0.0),
            _CausalConv3d(cout, cout, 3, padding=1),
        )
        self.shortcut = _CausalConv3d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, feat_cache=None, feat_idx=None):
        h = self.shortcut(x)
        for layer in self.residual:
            if isinstance(layer, _CausalConv3d) and feat_cache is not None:
                idx = feat_idx[0]
                cache_x = x[:, :, -_CACHE_T:, :, :].clone()
                if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
                    cache_x = torch.cat([feat_cache[idx][:, :, -1:, :, :].to(cache_x.device), cache_x], dim=2)
                x = layer(x, feat_cache[idx])
                feat_cache[idx] = cache_x
                feat_idx[0] += 1
            else:
                x = layer(x)
        return x + h


class _Attention3d(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm = _RMSNorm3d(channels, images=True)
        self.to_qkv = nn.Conv2d(channels, 3 * channels, 1)
        self.proj = nn.Conv2d(channels, channels, 1)

    def forward(self, x):
        b, c, t, h, w = x.shape
        y = rearrange(x, "b c t h w -> (b t) c h w")
        q, k, v = self.to_qkv(self.norm(y)).flatten(2).transpose(1, 2).contiguous().chunk(3, -1)
        out = F.scaled_dot_product_attention(q[:, None], k[:, None], v[:, None])
        y = self.proj(out[:, 0].transpose(1, 2).reshape(b * t, c, h, w))
        return x + rearrange(y, "(b t) c h w -> b c t h w", t=t)


class _AvgDown3d(nn.Module):
    def __init__(self, in_channels, out_channels, factor_t, factor_s=1):
        super().__init__()
        self.out_channels = out_channels
        self.factor_t = factor_t
        self.factor_s = factor_s
        self.factor = factor_t * factor_s * factor_s
        self.group_size = in_channels * self.factor // out_channels

    def forward(self, x):
        pad_t = (self.factor_t - x.shape[2] % self.factor_t) % self.factor_t
        if pad_t:
            x = F.pad(x, (0, 0, 0, 0, pad_t, 0))
        b, c, t, h, w = x.shape
        x = x.view(
            b, c, t // self.factor_t, self.factor_t,
            h // self.factor_s, self.factor_s, w // self.factor_s, self.factor_s,
        )
        x = x.permute(0, 1, 3, 5, 7, 2, 4, 6).contiguous()
        x = x.view(b, self.out_channels, self.group_size, t // self.factor_t, h // self.factor_s, w // self.factor_s)
        return x.mean(dim=2)


class _DownBlock3d(nn.Module):
    def __init__(self, cin, cout, temporal, spatial=True):
        super().__init__()
        self.avg_shortcut = _AvgDown3d(cin, cout, factor_t=2 if temporal else 1, factor_s=2 if spatial else 1)
        layers = [_Residual3d(cin, cout), _Residual3d(cout, cout)]
        if spatial:
            layers.append(_Resample3d(cout, temporal))
        self.downsamples = nn.Sequential(*layers)

    def forward(self, x, feat_cache=None, feat_idx=None):
        shortcut = self.avg_shortcut(x)
        for module in self.downsamples:
            x = module(x, feat_cache, feat_idx)
        return x + shortcut


class _Encoder3d(nn.Module):
    def __init__(self, dim=160, z_dim=96):
        super().__init__()
        self.conv1 = _CausalConv3d(12, dim, 3, padding=1)
        self.downsamples = nn.Sequential(
            _DownBlock3d(dim, dim, temporal=False, spatial=True),
            _DownBlock3d(dim, dim * 2, temporal=True, spatial=True),
            _DownBlock3d(dim * 2, dim * 4, temporal=True, spatial=True),
            _DownBlock3d(dim * 4, dim * 4, temporal=False, spatial=False),
        )
        self.middle = nn.Sequential(
            _Residual3d(dim * 4, dim * 4),
            _Attention3d(dim * 4),
            _Residual3d(dim * 4, dim * 4),
        )
        self.head = nn.Sequential(
            _RMSNorm3d(dim * 4, images=False),
            nn.SiLU(),
            _CausalConv3d(dim * 4, z_dim, 3, padding=1),
        )

    def forward(self, x, feat_cache=None, feat_idx=None):
        if feat_cache is not None:
            idx = feat_idx[0]
            cache_x = x[:, :, -_CACHE_T:, :, :].clone()
            if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
                cache_x = torch.cat([feat_cache[idx][:, :, -1:, :, :].to(cache_x.device), cache_x], dim=2)
            x = self.conv1(x, feat_cache[idx])
            feat_cache[idx] = cache_x
            feat_idx[0] += 1
        else:
            x = self.conv1(x)
        for layer in self.downsamples:
            x = layer(x, feat_cache, feat_idx)
        for layer in self.middle:
            x = layer(x, feat_cache, feat_idx) if isinstance(layer, _Residual3d) else layer(x)
        for layer in self.head:
            if isinstance(layer, _CausalConv3d) and feat_cache is not None:
                idx = feat_idx[0]
                cache_x = x[:, :, -_CACHE_T:, :, :].clone()
                if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
                    cache_x = torch.cat([feat_cache[idx][:, :, -1:, :, :].to(cache_x.device), cache_x], dim=2)
                x = layer(x, feat_cache[idx])
                feat_cache[idx] = cache_x
                feat_idx[0] += 1
            else:
                x = layer(x)
        return x


class VideoEncoder(nn.Module):
    """Streaming causal 3D Wan2.2 VAE encoder matching upstream WanVAE_.encode."""

    def __init__(self, dim=160, z_dim=48):
        super().__init__()
        self.z_dim = z_dim
        self.encoder = _Encoder3d(dim=dim, z_dim=z_dim * 2)
        self.conv1 = _CausalConv3d(z_dim * 2, z_dim * 2, 1)

    def _cache_slots(self):
        return sum(1 for m in self.encoder.modules() if isinstance(m, _CausalConv3d))

    def forward(self, x, interrupt=None):
        """[B, 3, T, H, W] fp32 in [-1, 1] (T = 1 + 4k) -> [B, 48, 1 + k, H/16, W/16]."""
        if x.ndim != 5 or x.shape[1] != 3 or x.shape[2] < 1 or (x.shape[2] - 1) % 4 != 0:
            raise ValueError(f"Expected [B, 3, 1+4k, H, W] video tensor, got {tuple(x.shape)}")
        if x.shape[3] % 16 or x.shape[4] % 16:
            raise ValueError(f"Video encoder requires H and W divisible by 16, got {x.shape[3]}x{x.shape[4]}")
        device = next(self.parameters()).device
        t = x.shape[2]
        iters = 1 + (t - 1) // 4
        feat_cache = [None] * self._cache_slots()
        chunks = []
        try:
            for i in range(iters):
                if interrupt:
                    interrupt()
                sl = slice(0, 1) if i == 0 else slice(1 + 4 * (i - 1), 1 + 4 * i)
                # Patchify and transfer only the current 1- or 4-frame chunk to keep VRAM bounded.
                chunk = rearrange(x[:, :, sl].to(device=device, dtype=torch.float32),
                                  "b c f (h q) (w r) -> b (c r q) f h w", q=2, r=2)
                feat_idx = [0]
                encoded = self.encoder(chunk, feat_cache=feat_cache, feat_idx=feat_idx)
                mu = self.conv1(encoded).chunk(2, dim=1)[0]
                chunks.append(mu.cpu())
                del chunk, encoded, mu
        finally:
            feat_cache.clear()
        mu = torch.cat(chunks, dim=2)
        mean, inv_std = (t.view(1, self.z_dim, 1, 1, 1).to(mu) for t in latent_stats())
        return (mu - mean) * inv_std


def load_video_encoder(path, device):
    tensors = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    with torch.device("meta"):
        model = VideoEncoder()
    weights = {key: tensors[key] for key in model.state_dict()}
    model.load_state_dict(weights, assign=True)
    return model.eval().requires_grad_(False).to(device=device, dtype=torch.float32)
