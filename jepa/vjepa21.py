"""A self-contained port of the V-JEPA 2.1 ViT-B/16 encoder (inference only), so the weights load without Meta's code.

Re-implemented from the text of facebookresearch/vjepa2 (app/vjepa_2_1/models/vision_transformer.py, utils/modules.py,
utils/patch_embed.py, and src/hub/backbones.py::vjepa2_1_vit_base_384); none of that code is imported or run.
V-JEPA 2 is copyright Meta Platforms, Inc. and affiliates, MIT licence.

The architecture, as the hub entry builds it: ViT-B, width 768, depth 12, 12 heads, plain GELU MLP (ratio 4), qkv bias,
pre-norm blocks, LayerNorm eps 1e-6, no CLS token, no registers, no layer scale, no absolute position embedding.
Position is 3-D RoPE on queries and keys only: each 64-dim head is split [20 time | 20 height | 20 width | 4 untouched]
and the height and width positions are rescaled to the 16x16 pretraining grid (`interpolate_rope`), which is how any
resolution is handled. Two tokenisers: a Conv3d with tubelet 2 for clips and a Conv3d with tubelet 1 for single images
(input temporal size 1), each adding its own learned modality embedding. The output is the last block's tokens through
the last of four per-level LayerNorms (`norms_block[3]`); there is no separate final norm.

    ext/venv/bin/python -m jepa.vjepa21
"""
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PATH = ROOT / 'ext/cache/vjepa2/vjepa2_1_vitb_dist_vitG_384.pt'
CKPT_KEY = 'ema_encoder'              # what vjepa2_1_vit_base_384 loads (checkpoint_key="ema_encoder"), strict=True
DIM, DEPTH, HEADS, PATCH, TUBELET = 768, 12, 12, 16, 2
ROPE_GRID = 16                        # pretrained_grid_size = 256 / patch_size
HIER = (2, 5, 8, 11)                  # hierarchical_layers for depth 12; norms_block[i] belongs to block HIER[i]
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)   # ImageNet, as in their eval transforms


def rope_tables(t, h, w, device, head_dim=DIM // HEADS):
    """cos and sin [t*h*w, head_dim] for the 3-D RoPE; the tail dims that no axis claims get cos 1, sin 0."""
    d = 2 * ((head_dim // 3) // 2)                                       # 20 dims per axis for a 64-dim head
    ids = torch.arange(t * h * w, device=device)
    ft, fh, fw = ids // (h * w), (ids % (h * w)) // w, ids % w           # tokens are ordered time, then row, then column
    pos = [ft.float(), fh.float() * (ROPE_GRID - 1) / (h - 1), fw.float() * (ROPE_GRID - 1) / (w - 1)]
    omega = 1.0 / 10000 ** (torch.arange(d // 2, dtype=torch.float32, device=device) / (d / 2.0))
    freq = torch.cat([(p[:, None] * omega).repeat_interleave(2, dim=-1) for p in pos], dim=-1)   # [N, 3d]
    pad = torch.zeros(len(ids), head_dim - 3 * d, device=device)
    return torch.cat([freq.cos(), pad + 1], dim=-1), torch.cat([freq.sin(), pad], dim=-1)


def rotate(x, cos, sin):
    """Rotate each consecutive pair (x1, x2) by its angle: x*cos + (-x2, x1)*sin."""
    x1, x2 = x.unflatten(-1, (-1, 2)).unbind(dim=-1)
    return x * cos + torch.stack((-x2, x1), dim=-1).flatten(-2) * sin


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv, self.proj = nn.Linear(DIM, DIM * 3, bias=True), nn.Linear(DIM, DIM)

    def forward(self, x, cos, sin):
        B, N, C = x.shape
        q, k, v = self.qkv(x).unflatten(-1, (3, HEADS, -1)).permute(2, 0, 3, 1, 4)
        x = F.scaled_dot_product_attention(rotate(q, cos, sin), rotate(k, cos, sin), v)
        return self.proj(x.transpose(1, 2).reshape(B, N, C))


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(DIM, 4 * DIM), nn.Linear(4 * DIM, DIM)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1, self.attn = nn.LayerNorm(DIM, eps=1e-6), Attention()
        self.norm2, self.mlp = nn.LayerNorm(DIM, eps=1e-6), MLP()

    def forward(self, x, cos, sin):
        x = x + self.attn(self.norm1(x), cos, sin)
        return x + self.mlp(self.norm2(x))


class PatchEmbed3D(nn.Module):
    def __init__(self, tubelet):
        super().__init__()
        self.proj = nn.Conv3d(3, DIM, kernel_size=(tubelet, PATCH, PATCH), stride=(tubelet, PATCH, PATCH))

    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2)


class VJEPA21Encoder(nn.Module):
    """The V-JEPA 2.1 ViT-B/16 encoder; parameter names match the checkpoint's, so the state dict loads strictly."""

    def __init__(self):
        super().__init__()
        self.patch_embed, self.patch_embed_img = PatchEmbed3D(TUBELET), PatchEmbed3D(1)
        self.blocks = nn.ModuleList(Block() for _ in range(DEPTH))
        self.norms_block = nn.ModuleList(nn.LayerNorm(DIM, eps=1e-6) for _ in HIER)
        self.img_mod_embed, self.video_mod_embed = nn.Parameter(torch.zeros(1, 1, DIM)), nn.Parameter(torch.zeros(1, 1, DIM))

    def forward(self, x, hier=False):
        """Normalised pixels [B,3,T,H,W] -> tokens [B, T'*h*w, 768]; T == 1 takes the image tokeniser (T' = 1), else
        T' = T/2. With hier=True, the four levels (blocks 2, 5, 8, 11, each through its own norm) concatenated on the
        last axis [.., 3072], which is their `return_hierarchical`; the default is the last level alone."""
        B, _, T, H, W = x.shape
        assert H % PATCH == 0 and W % PATCH == 0 and (T == 1 or T % TUBELET == 0), x.shape
        img = T == 1                                                    # check_temporal_dim with img_temporal_dim_size=1
        x = self.patch_embed_img(x) + self.img_mod_embed if img else self.patch_embed(x) + self.video_mod_embed
        cos, sin = rope_tables(T if img else T // TUBELET, H // PATCH, W // PATCH, x.device)
        levels = []
        for i, blk in enumerate(self.blocks):
            x = blk(x, cos, sin)
            if hier and i in HIER:
                levels.append(self.norms_block[HIER.index(i)](x))
        return torch.cat(levels, dim=2) if hier else self.norms_block[-1](x)


def load_vjepa21(path=DEFAULT_PATH):
    """Build the encoder and load the EMA (target) encoder's weights strictly; frozen, in eval mode.

    Only `ema_encoder` (158 tensors) is read, the copy src/hub/backbones.py loads for the distilled ViT-B and ViT-L.
    Deliberately ignored, all the other top-level entries: `encoder` (the online student copy), `predictor`, `opt`,
    `scaler`, `epoch`, `loss`, `batch_size`, `world_size`, `lr`. Keys are cleaned as theirs are: 'module.' and
    'backbone.' removed.
    """
    ckpt = torch.load(path, map_location='cpu', weights_only=True)
    sd = {k.replace('module.', '').replace('backbone.', ''): v for k, v in ckpt[CKPT_KEY].items()}
    model = VJEPA21Encoder()
    missing, unexpected = sorted(set(model.state_dict()) - set(sd)), sorted(set(sd) - set(model.state_dict()))
    assert not missing and not unexpected, (missing, unexpected)
    model.load_state_dict(sd, strict=True)
    return model.eval().requires_grad_(False)


@torch.no_grad()
def encode(model, frames, hier=False):
    """uint8 frames [B,T,H,W,3] (H, W divisible by 16) -> patch tokens [B,T',h,w,D] float32, h = H/16, w = W/16.

    Pixels are scaled to 0..1 and normalised with the ImageNet mean and std, as their eval transforms do; no resizing
    or cropping happens here. T == 1 is a single image: as in their model (the hub entry sets img_temporal_dim_size=1)
    an input of temporal size 1 goes through the separate image tokeniser (tubelet 1) with the image modality
    embedding, giving T' = 1; the frame is NOT repeated. T >= 2 must be even and goes through the video tokeniser
    (tubelet 2), giving T' = T/2. To treat an image as a clip instead, as their ImageNet probe wrapper does, repeat
    the frame along T before calling. D is 768, or 3072 with hier=True.
    """
    frames = torch.as_tensor(np.ascontiguousarray(frames)) if not torch.is_tensor(frames) else frames
    B, T, H, W, _ = frames.shape
    p = next(model.parameters())
    x = frames.to(p.device).float().div(255.0)
    x = ((x - x.new_tensor(MEAN)) / x.new_tensor(STD)).permute(0, 4, 1, 2, 3)
    return model(x, hier=hier).reshape(B, -1, H // PATCH, W // PATCH, DIM * (len(HIER) if hier else 1))


if __name__ == '__main__':
    ckpt = torch.load(DEFAULT_PATH, map_location='cpu', weights_only=True)
    print('checkpoint entries:', {k: (len(v) if isinstance(v, dict) else v) for k, v in ckpt.items()})
    print('loaded:', CKPT_KEY, '| IGNORED:', [k for k in ckpt if k != CKPT_KEY])
    del ckpt
    model = load_vjepa21()
    print('parameters: %.1f M' % (sum(p.numel() for p in model.parameters()) / 1e6))
    rng = np.random.default_rng(0)
    for H, W in ((192, 256), (384, 384)):
        for T in (2, 1):
            z = encode(model, rng.integers(0, 256, (1, T, H, W, 3), dtype=np.uint8))
            print(f'T={T} {H}x{W} ->', tuple(z.shape), 'finite:', bool(torch.isfinite(z).all()), 'std %.3f' % z.std())

    # real frames: one tic apart should be far more alike than two unrelated frames
    src = np.load(ROOT / 'ext/data/frames_MAP01_replay.npy', mmap_mode='r')
    idx = (5000, 5001, 105000)
    x = torch.from_numpy(np.stack([src[i] for i in idx])).permute(0, 3, 1, 2).float()
    x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False).round().clamp(0, 255).byte()
    x = x.permute(0, 2, 3, 1)[:, None]                                   # [3, 1, 192, 256, 3]
    z = encode(model, x).flatten(1, 3)                                   # [3, 192, 768]
    cos = lambda a, b: F.cosine_similarity(z[a], z[b], dim=-1).mean().item()
    print('mean patch cosine %d vs %d: %.4f | %d vs %d: %.4f' % (idx[0], idx[1], cos(0, 1), idx[0], idx[2], cos(0, 2)))
    zc = z - z.mean(dim=(0, 1), keepdim=True)
    cc = lambda a, b: F.cosine_similarity(zc[a], zc[b], dim=-1).mean().item()
    print('  after removing the mean token of the three: %.4f | %.4f' % (cc(0, 1), cc(0, 2)))
    encode(model, x[:1])
    ts = []
    for _ in range(10):
        t0 = time.perf_counter()
        encode(model, x[:1])
        ts.append((time.perf_counter() - t0) * 1e3)
    print('CPU ms per 192x256 image, batch 1: median %.1f, p95 %.1f' % (np.median(ts), np.percentile(ts, 95)))
