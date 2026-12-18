"""Morphology-, evolution- and history-conditioned magnetic image attention.

Liu S.W.
"""

# ==================== CONFIG ====================
SIDE = 64
PATCH_SIDE = 8
DAYS = 3
WIDTH = 48
HEADS = 4
DROPOUT = 0.12
MIN_PATCH_COVERAGE = 0.25
# ================================================

import torch
from torch import nn


class MagneticAttention(nn.Module):
    def __init__(self, context_sizes):
        super().__init__()
        patches = (SIDE // PATCH_SIDE) ** 2
        self.patch = nn.Linear(2 * PATCH_SIDE ** 2 + 3, WIDTH)
        self.position = nn.Parameter(torch.randn(1, 1, patches, WIDTH) * 0.02)
        self.age = nn.Parameter(torch.randn(1, DAYS, 1, WIDTH) * 0.02)
        self.query_kind = nn.Parameter(torch.randn(1, len(context_sizes), WIDTH) * 0.02)
        self.context = nn.ModuleList(nn.Linear(count, WIDTH) for count in context_sizes)
        self.patch_norm = nn.LayerNorm(WIDTH)
        self.query_norm = nn.LayerNorm(WIDTH)
        self.cross = nn.MultiheadAttention(WIDTH, HEADS, dropout=DROPOUT, batch_first=True)
        self.exchange = nn.TransformerEncoderLayer(WIDTH, HEADS, 2 * WIDTH, dropout=DROPOUT,
                                                  activation="gelu", batch_first=True, norm_first=True)
        self.out = nn.Sequential(nn.LayerNorm(WIDTH * len(context_sizes)), nn.Dropout(DROPOUT),
                                 nn.Linear(WIDTH * len(context_sizes), WIDTH), nn.GELU(), nn.Linear(WIDTH, 1))

    def patches(self, image):
        tiled = image.unfold(-2, PATCH_SIDE, PATCH_SIDE).unfold(-2, PATCH_SIDE, PATCH_SIDE)
        return tiled.flatten(-4, -3).flatten(-2)

    def forward(self, sequence, context):
        # 前两帧的日差只使用两天同时可见的像素。观测边缘和空洞有独立标记。
        gray, owner, valid = sequence.unbind(dim=2)
        common = valid * valid[:, -1:]
        change = (gray[:, -1:] - gray) * common * 0.5
        coverage = self.patches(valid).mean(dim=-1, keepdim=True)
        features = torch.cat((self.patches(gray * valid), self.patches(change),
                              self.patches(owner).mean(dim=-1, keepdim=True), coverage,
                              self.patches(common).mean(dim=-1, keepdim=True)), dim=-1)
        tokens = self.patch(features) + self.position + self.age
        masked = coverage.squeeze(-1).flatten(1) < MIN_PATCH_COVERAGE
        # 空序列仍保留一个零观测 token，避免注意力遇到全掩蔽输入。
        masked[:, -1] = masked[:, -1] & ~masked.all(dim=1)
        queries = torch.stack([encoder(values) for encoder, values in zip(self.context, context)], dim=1)
        queries = queries + self.query_kind
        key = self.patch_norm(tokens.flatten(1, 2))
        correction, _ = self.cross(self.query_norm(queries), key, key, key_padding_mask=masked, need_weights=False)
        return self.out(self.exchange(queries + correction).flatten(1)).squeeze(-1)
