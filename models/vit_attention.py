import torch
import torch.nn as nn
from einops import rearrange

class ViTBlock(nn.Module):
    def __init__(self, dim=64, patch_size=8, num_heads=8, depth=2):
        super().__init__()
        self.patch_size = patch_size
        self.num_heads = num_heads
        self.dim = dim
        self.depth = depth

        self.pos_embedding = nn.Parameter(torch.randn(1, dim // patch_size, patch_size**2, dim))
        self.layers = nn.Sequential(*[
            nn.TransformerEncoderLayer(d_model=dim, nhead=num_heads, batch_first=True)
            for _ in range(depth)
        ])

    def forward(self, x):
        B, C, H, W = x.shape
        P = self.patch_size
        x = rearrange(x, 'b c (h p1) (w p2) -> b (h w) (p1 p2 c)', p1=P, p2=P)
        x = x + self.pos_embedding[:, :, :P*P, :]
        x = self.layers(x)
        x = rearrange(x, 'b (h w) (p1 p2 c) -> b c (h p1) (w p2)', h=H//P, w=W//P, p1=P, p2=P)
        return x