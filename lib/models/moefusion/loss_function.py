"""
Basic CiteTracker model with M3-JEPA Integration (Strict Loss Version).
"""
import os
import sys
import logging
import numpy as np
import torch
from torch import nn
from torch.nn.modules.transformer import _get_clones
from torch.nn import functional as F

# 配置日志
# logging.basicConfig(stream=sys.stdout, level=logging.INFO)
# logger = logging.getLogger(__name__)


# =========================================================================
# 1. 补充缺失的 AllReduce 类 (为了支持您代码中的 AllReduce.apply)
# =========================================================================
class AllReduce(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input):
        # 如果是分布式环境，这里应该调用 torch.distributed.all_reduce
        if torch.distributed.is_initialized():
            torch.distributed.all_reduce(input)
            input = input / torch.distributed.get_world_size()
        return input

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output

def contrastive_loss(pred: torch.Tensor, target: torch.Tensor, temperature: float = 0.03) -> torch.Tensor:
    """Compute contrastive loss between predicted and target embeddings."""
    if pred.shape != target.shape:
        raise ValueError(f"Shape mismatch: pred {pred.shape} vs target {target.shape}")
    if pred.device != target.device:
        raise ValueError("Pred and target must be on the same device")

    pred = F.normalize(pred, dim=1)
    target = F.normalize(target, dim=1)
    logits = torch.matmul(pred, target.t()) / temperature
    labels = torch.arange(pred.size(0), device=logits.device)
    loss = F.cross_entropy(logits, labels)

    # logger.debug(f"Contrastive loss: {loss.item():.4f}")
    return loss


def symmetric_contrastive_loss(image_embed: torch.Tensor, text_embed: torch.Tensor,
                               temperature: float = 0.03) -> torch.Tensor:
    """Compute symmetric contrastive loss for image and text embeddings."""
    image_to_text_loss = contrastive_loss(image_embed, text_embed, temperature)
    text_to_image_loss = contrastive_loss(text_embed, image_embed, temperature)
    loss = (image_to_text_loss + text_to_image_loss) / 2

    # logger.debug(f"Symmetric contrastive loss: {loss.item():.4f}")
    return loss


def loss_fn_1(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Compute smooth L1 loss (Regularization Loss) with AllReduce."""
    if pred.shape != target.shape:
        raise ValueError(f"Shape mismatch: pred {pred.shape} vs target {target.shape}")
    if pred.device != target.device:
        raise ValueError("Pred and target must be on the same device")

    loss = F.smooth_l1_loss(pred, target)
    loss = AllReduce.apply(loss)

    # logger.debug(f"Smooth L1 loss: {loss.item():.4f}")
    return loss


class JepaLoss(nn.Module):
    """
    专门用于计算带可学习温度系数的对比损失。
    """

    def __init__(self, init_temp=0.07, learnable_temp=True):
        super().__init__()
        self.learnable_temp = learnable_temp
        if learnable_temp:
            # log(1/0.07) ≈ 2.65
            self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / init_temp))
        else:
            self.register_buffer('logit_scale', torch.ones([]) * np.log(1 / init_temp))

    def forward(self, pred, target):
        # 限制最大缩放倍数，防止梯度爆炸
        logit_scale = self.logit_scale.exp().clamp(max=100)

        pred = F.normalize(pred, dim=1)
        target = F.normalize(target, dim=1)

        # 动态温度的核心：logits * scale
        logits = torch.matmul(pred, target.t()) * logit_scale
        labels = torch.arange(pred.size(0), device=logits.device)

        loss = F.cross_entropy(logits, labels)
        return loss
