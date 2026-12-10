"""The latent world model's networks: a ViT-S/14 encoder with DINOv2's shape, the action-conditioned predictor and
the rollout-to-cost graph the planner calls.

Latents are patch tokens [T, D] per frame. The predictor reads the tokens of `context` frames and one action chunk
(`chunk` tics of 8-channel actions, flattened) and returns the tokens of the frame `chunk` tics after the last one.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

ACTION_DIM = 8


class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        b, n, d = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        return self.proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, d))


class Mlp(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(dim, dim * 4), nn.Linear(dim * 4, dim)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class VitBlock(nn.Module):
    """Pre-norm block with LayerScale, as in DINOv2."""

    def __init__(self, dim, heads):
        super().__init__()
        self.norm1, self.attn, self.ls1 = nn.LayerNorm(dim, eps=1e-6), Attention(dim, heads), nn.Parameter(torch.ones(dim))
        self.norm2, self.mlp, self.ls2 = nn.LayerNorm(dim, eps=1e-6), Mlp(dim), nn.Parameter(torch.ones(dim))

    def forward(self, x):
        x = x + self.ls1 * self.attn(self.norm1(x))
        return x + self.ls2 * self.mlp(self.norm2(x))


class VitEncoder(nn.Module):
    """ViT-S/14 with DINOv2's shape (12 blocks, 384 wide, 6 heads, class token), for a fixed input size.

    Frames [B,3,H,W] in [0,1] at 128x96 are upsampled to 224x168, giving 16x12 = 192 patch tokens; `pool` averages
    them over pool x pool windows (pool 2: 8x6 = 48 tokens, pool 4: 4x3 = 12 tokens)."""

    def __init__(self, size=(168, 224), dim=384, depth=12, heads=6, patch=14, pool=1):
        super().__init__()
        self.size, self.grid, self.pool = size, (size[0] // patch, size[1] // patch), pool
        self.patch_embed = nn.Conv2d(3, dim, patch, patch)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1 + self.grid[0] * self.grid[1], dim))
        self.blocks = nn.ModuleList(VitBlock(dim, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, frames):
        x = F.interpolate(frames, size=self.size, mode='bilinear', align_corners=False)
        x = self.patch_embed((x - self.mean) / self.std).flatten(2).transpose(1, 2)
        x = torch.cat([self.cls_token.expand(len(x), -1, -1), x], 1) + self.pos_embed
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)[:, 1:]
        if self.pool > 1:
            b, _, d = x.shape
            # .contiguous(): without it torch 2.7 on MPS returns wrong tokens for a batch of more than one frame
            # (found 2026-12-11; the stored latents of 2026-11-11 were made without it, see docs/LAB_NOTEBOOK.md)
            x = F.avg_pool2d(x.transpose(1, 2).contiguous().reshape(b, d, *self.grid), self.pool).flatten(2).transpose(1, 2)
        return x


class AdaBlock(nn.Module):
    """Transformer block whose two LayerNorms take their scale and shift from the action embedding (AdaLN)."""

    def __init__(self, dim, heads, cond):
        super().__init__()
        self.norm1, self.attn = nn.LayerNorm(dim, elementwise_affine=False), Attention(dim, heads)
        self.norm2, self.mlp = nn.LayerNorm(dim, elementwise_affine=False), Mlp(dim)
        self.ada = nn.Linear(cond, dim * 4)
        nn.init.zeros_(self.ada.weight); nn.init.zeros_(self.ada.bias)

    def forward(self, x, cond):
        s1, b1, s2, b2 = self.ada(cond).unsqueeze(1).chunk(4, -1)
        x = x + self.attn(self.norm1(x) * (1 + s1) + b1)
        return x + self.mlp(self.norm2(x) * (1 + s2) + b2)


class Predictor(nn.Module):
    """z [B, context, T, latent] and one action chunk a [B, chunk*8] -> the next frame's tokens [B, T, latent]."""

    def __init__(self, tokens, latent=384, context=4, chunk=1, dim=384, depth=12, heads=6, cond=96):
        super().__init__()
        self.tokens, self.context, self.chunk = tokens, context, chunk
        self.embed = nn.Linear(latent, dim)
        self.pos = nn.Parameter(torch.randn(1, context * tokens, dim) * 0.02)
        self.action = nn.Sequential(nn.Linear(chunk * ACTION_DIM, cond), nn.SiLU(), nn.Linear(cond, cond))
        self.blocks = nn.ModuleList(AdaBlock(dim, heads, cond) for _ in range(depth))
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, latent)

    def forward(self, z, a):
        b = z.shape[0]
        x = self.embed(z.reshape(b, self.context * self.tokens, -1)) + self.pos
        cond = self.action(a)
        for block in self.blocks:
            x = block(x, cond)
        # the last frame's positions carry the prediction, as a residual on that frame
        return z[:, -1] + self.head(self.norm(x[:, -self.tokens:]))


# ---- the same predictor in the layout Apple recommends for the Neural Engine: tensors [B, C, 1, S], 1x1 convolutions
# in place of linear layers, and attention computed one head at a time with einsum (no reshape of the token axis) ----
class AneNorm(nn.Module):
    def forward(self, x):
        x = x - x.mean(1, keepdim=True)
        return x * torch.rsqrt((x * x).mean(1, keepdim=True) + 1e-5)


class AneAttention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads, self.scale = heads, (dim // heads) ** -0.5
        self.q, self.k, self.v, self.proj = (nn.Conv2d(dim, dim, 1) for _ in range(4))

    def forward(self, x):
        qs = (self.q(x) * self.scale).chunk(self.heads, 1)
        ks = self.k(x).transpose(1, 3).chunk(self.heads, 3)
        vs = self.v(x).chunk(self.heads, 1)
        out = []
        for q, k, v in zip(qs, ks, vs):
            w = torch.einsum('bchq,bkhc->bkhq', q, k).softmax(1)
            out.append(torch.einsum('bkhq,bchk->bchq', w, v))
        return self.proj(torch.cat(out, 1))


class AneBlock(nn.Module):
    def __init__(self, dim, heads, cond):
        super().__init__()
        self.norm, self.attn = AneNorm(), AneAttention(dim, heads)
        self.fc1, self.fc2 = nn.Conv2d(dim, dim * 4, 1), nn.Conv2d(dim * 4, dim, 1)
        self.ada = nn.Conv2d(cond, dim * 4, 1)

    def forward(self, x, cond):
        s1, b1, s2, b2 = self.ada(cond).chunk(4, 1)
        x = x + self.attn(self.norm(x) * (1 + s1) + b1)
        return x + self.fc2(F.gelu(self.fc1(self.norm(x) * (1 + s2) + b2)))


class AnePredictor(nn.Module):
    """Predictor with the same inputs, outputs and sizes, in the Neural Engine layout."""

    def __init__(self, tokens, latent=384, context=4, chunk=1, dim=384, depth=12, heads=6, cond=96):
        super().__init__()
        self.tokens, self.context, self.chunk = tokens, context, chunk
        self.embed = nn.Conv2d(latent, dim, 1)
        self.pos = nn.Parameter(torch.randn(1, dim, 1, context * tokens) * 0.02)
        self.action = nn.Sequential(nn.Conv2d(chunk * ACTION_DIM, cond, 1), nn.SiLU(), nn.Conv2d(cond, cond, 1))
        self.blocks = nn.ModuleList(AneBlock(dim, heads, cond) for _ in range(depth))
        self.norm = AneNorm()
        self.head = nn.Conv2d(dim, latent, 1)

    def forward(self, z, a):
        b = z.shape[0]
        x = z.reshape(b, 1, self.context * self.tokens, -1).permute(0, 3, 1, 2)
        x = self.embed(x) + self.pos
        cond = self.action(a.reshape(b, -1, 1, 1))
        for block in self.blocks:
            x = block(x, cond)
        out = self.head(self.norm(x[:, :, :, -self.tokens:]))
        return z[:, -1] + out.squeeze(2).transpose(1, 2)


class RolloutCost(nn.Module):
    """One planner evaluation as a single graph: roll `steps` chunks from a shared context and score against the goal.

    z [1, context, T, latent] (the same start for every sample), actions [B, steps, chunk*8], goal [1, T, latent]
    -> cost [B], the mean squared distance between the final predicted tokens and the goal's."""

    def __init__(self, predictor, steps):
        super().__init__()
        self.predictor, self.steps = predictor, steps

    def forward(self, z, actions, goal):
        z = z.expand(actions.shape[0], -1, -1, -1)
        for s in range(self.steps):
            nxt = self.predictor(z, actions[:, s])
            z = torch.cat([z[:, 1:], nxt.unsqueeze(1)], 1)
        return ((z[:, -1] - goal) ** 2).mean((1, 2))


def n_params(module):
    return sum(p.numel() for p in module.parameters())


DINOV2_S14 = 'ext/cache/torch/hub/checkpoints/dinov2_vits14_pretrain.pth'


def load_dinov2(path=DINOV2_S14, pool=1, size=(168, 224)):
    """VitEncoder with the pretrained DINOv2 ViT-S/14 weights, read from the state-dict file alone (no repo code).

    The position embedding is stored for a 37x37 grid and is resized to this encoder's 12x16 grid with bicubic
    interpolation, as DINOv2 does for other input sizes."""
    state = torch.load(path, map_location='cpu', weights_only=True)
    enc = VitEncoder(size=size, pool=pool)
    own = {}
    for key, value in state.items():
        if key == 'mask_token':
            continue
        key = key.replace('patch_embed.proj.', 'patch_embed.').replace('.ls1.gamma', '.ls1').replace('.ls2.gamma', '.ls2')
        own[key] = value
    side = int((own['pos_embed'].shape[1] - 1) ** 0.5)
    grid = own['pos_embed'][:, 1:].reshape(1, side, side, -1).permute(0, 3, 1, 2)
    grid = F.interpolate(grid, size=enc.grid, mode='bicubic', align_corners=False)
    own['pos_embed'] = torch.cat([own['pos_embed'][:, :1], grid.flatten(2).transpose(1, 2)], 1)
    enc.load_state_dict(own, strict=False)
    missing = set(enc.state_dict()) - set(own) - {'mean', 'std'}
    assert not missing and not set(own) - set(enc.state_dict()), (missing, set(own) - set(enc.state_dict()))
    return enc.eval().requires_grad_(False)
