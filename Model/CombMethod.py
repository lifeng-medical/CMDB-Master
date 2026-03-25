#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import numbers

from einops import rearrange
import torch.nn as nn
import torch
import numpy as np
import torch.nn.functional as F



class Comb(nn.Module):
    def __init__(self, dim, bias=False):
        super(Comb, self).__init__()

        self.meta_to_fft = nn.Sequential(
                            nn.Conv2d(81, dim*2, 1),
                            nn.ReLU(),
                            nn.Conv2d(dim*2, dim, 1),
                            nn.Sigmoid()
                        )
        self.meta_to_spa = nn.Sequential(
                            nn.Conv2d(81, dim*2, 1),
                            nn.ReLU(),
                            nn.Conv2d(dim*2, dim, 1),
                            nn.Sigmoid()
                        )
        self.pool_spa = nn.Sequential(nn.Conv2d(dim, 16, 1),
                                  nn.ReLU(),
                                  nn.AdaptiveMaxPool2d((7, 7)),
                                  nn.BatchNorm2d(16),
                                  nn.Flatten(),
                                  nn.Linear(16*49, 32))
        self.pool_fft = nn.Sequential(nn.Conv2d(dim, 16, 1),
                                  nn.ReLU(),
                                  nn.AdaptiveMaxPool2d((7, 7)),
                                  nn.BatchNorm2d(16),
                                  nn.Flatten(),
                                  nn.Linear(16*49, 32))
        self.pool_out = nn.Sequential(nn.Conv2d(dim, 16, 1),
                                  nn.ReLU(),
                                  nn.AdaptiveMaxPool2d((7, 7)),
                                  nn.BatchNorm2d(16),
                                  nn.Flatten(),
                                  nn.Linear(16*49, 32))
    def forward(self, x, meta):
        B, C, H, W = x.size()


        meta_fft = self.meta_to_fft(meta.unsqueeze(-1).unsqueeze(-1))
        meta_fft = torch.fft.rfft2(meta_fft.float())
        x_fft = torch.fft.rfft2(x.float())
        out_fft = x_fft * meta_fft
        out_fft = torch.fft.irfft2(out_fft, s=(H, W))


        meta_spa = self.meta_to_spa(meta.unsqueeze(-1).unsqueeze(-1))
        out_spa = meta_spa * x

        cross_loss = self.cross_loss(self.pool_spa(out_spa), self.pool_fft(out_fft))

        output = out_spa + out_fft
        self_loss = self.self_loss(self.pool_out(output))

        con_loss = cross_loss + self_loss
        return output, self_loss
    # 定义余弦相似性矩阵
    def cosine_similarity_matrix(self, x, y):
        """
        计算两个张量之间的余弦相似性矩阵
        """
        x = F.normalize(x, dim=1)
        y = F.normalize(y, dim=1)
        return torch.matmul(x, y.T)

    def cross_loss(self, x, y):
        S_cross = self.cosine_similarity_matrix(x, y)
        loss_pos = -torch.diag(S_cross).mean()
        batch_size = S_cross.size(0)
        neg_mask = 1 - torch.eye(batch_size, device=S_cross.device)
        loss_neg = (S_cross * neg_mask).sum() / (batch_size * (batch_size - 1))
        return  loss_neg + loss_pos
    def self_loss(self, fusion):
        S_self = self.cosine_similarity_matrix(fusion, fusion)
        loss_self = S_self.sum() - torch.trace(S_self)
        return  loss_self
def to_3d(x):
    return rearrange(x, 'b c h w -> b (h w) c')


def to_4d(x, h, w):
    return rearrange(x, 'b (h w) c -> b c h w', h=h, w=w)


class BiasFree_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(BiasFree_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return x / torch.sqrt(sigma + 1e-5) * self.weight


class WithBias_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(WithBias_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(sigma + 1e-5) * self.weight + self.bias


class LayerNorm(nn.Module):
    def __init__(self, dim, LayerNorm_type):
        super(LayerNorm, self).__init__()
        if LayerNorm_type == 'BiasFree':
            self.body = BiasFree_LayerNorm(dim)
        else:
            self.body = WithBias_LayerNorm(dim)

    def forward(self, x):
        h, w = x.shape[-2:]
        return to_4d(self.body(to_3d(x)), h, w)
# metadata = torch.rand([32, 81]).cuda()
# feat = torch.rand([32, 32, 112, 112]).cuda()
# feat1 = torch.rand([32, 32, 112, 112]).cuda()
# net = Comb(32).cuda()
# out = net(feat, metadata)
# print(out.size())