import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple, Union
from lib.models.moefusion.MMoE import MoE_predictor


class MoEFusion(nn.Module):
    def __init__(self, channel_dim=768, text_dim=768, num_experts=4, k=2, dropout=0.1):
        super().__init__()

        self.text_dim = text_dim

        if MoE_predictor is None:
            raise ImportError("MoE_predictor class is missing!")

        # M3-JEPA 核心预测器
        self.m3jepa_predictor = MoE_predictor(
            num_experts=num_experts,
            image_dim=channel_dim,
            text_dim=text_dim,
            hidden_size=channel_dim * 2,
            k=k,
            dropout=dropout
        )

        # 投影层：用于 CL loss 计算
        self.cl_visual_proj = nn.Linear(channel_dim, channel_dim * 2)

        # 融合层
        self.cross_attn = nn.MultiheadAttention(embed_dim=channel_dim, num_heads=8, batch_first=True)
        self.norm = nn.LayerNorm(channel_dim)
        self.dropout = nn.Dropout(dropout)

        # 门控初始化 (Zero Init)
        self.fusion_gate = nn.Parameter(torch.zeros(1))

    @staticmethod
    def _masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        mask = mask.to(dtype=x.dtype).unsqueeze(-1)
        return (x * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)

    def _prepare_text_inputs(
        self,
        text_feature: Union[torch.Tensor, Dict[str, torch.Tensor]],
        batch_size: int,
        device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if isinstance(text_feature, dict):
            text_seq = text_feature["sequence"]
            text_mask = text_feature["mask"]
        elif text_feature.dim() == 2:
            text_seq = text_feature.unsqueeze(1)
            text_mask = torch.ones(text_seq.shape[:2], device=text_seq.device, dtype=torch.bool)
        else:
            text_seq = text_feature
            text_mask = torch.ones(text_seq.shape[:2], device=text_seq.device, dtype=torch.bool)

        if text_seq.shape[-1] != self.text_dim:
            raise ValueError(f"Invalid text feature dim {text_seq.shape[-1]}, expected {self.text_dim}")

        if text_seq.shape[0] == 1 and batch_size > 1:
            text_seq = text_seq.expand(batch_size, -1, -1)
            text_mask = text_mask.expand(batch_size, -1)
        elif text_seq.shape[0] != batch_size:
            raise ValueError(
                f"Text batch size {text_seq.shape[0]} does not match visual batch size {batch_size}"
            )

        return text_seq.to(device), text_mask.to(device=device, dtype=torch.bool)

    def _pool_visual_target(
        self,
        visual_flat: torch.Tensor,
        predicted_text: torch.Tensor,
        text_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        visual_norm = F.normalize(visual_flat, dim=-1)
        text_norm = F.normalize(predicted_text, dim=-1)
        sim_map = torch.matmul(visual_norm, text_norm.transpose(1, 2))
        sim_map = sim_map.masked_fill(~text_mask.unsqueeze(1), float("-inf"))

        patch_logits = sim_map.max(dim=-1).values
        invalid_patch_logits = torch.isinf(patch_logits).all(dim=-1, keepdim=True)
        patch_logits = torch.where(invalid_patch_logits, torch.zeros_like(patch_logits), patch_logits)
        patch_weights = torch.softmax(patch_logits, dim=-1)
        pooled_visual = torch.sum(visual_flat * patch_weights.unsqueeze(-1), dim=1)
        return pooled_visual, patch_weights

    def forward(self, x_visual, text_feature, return_loss_feats=False):
        """
        x_visual: (B, C, H, W) -> (8, 768, 24, 24)
        des inputs: (B, 1, C, 1, 1) or (B, C) -> (8, 1, 768, 1, 1)
        """
        B, C, H, W = x_visual.shape
        text_seq, text_mask = self._prepare_text_inputs(text_feature, B, x_visual.device)

        # 2. M3-JEPA Forward
        l2_result, cl_result, aux_loss = self.m3jepa_predictor(text_seq, task='text2image', mask=text_mask)

        # 3. 融合 (使用 l2_result)
        visual_flat = x_visual.flatten(2).transpose(1, 2)  # (B, HW, C)

        # Cross Attn: Query(Visual), Key/Value(Text L2 Prediction)
        attn_out, _ = self.cross_attn(
            query=visual_flat,
            key=l2_result,
            value=l2_result,
            key_padding_mask=~text_mask,
            need_weights=False
        )

        fused_visual = self.norm(visual_flat + self.fusion_gate * self.dropout(attn_out))
        out = fused_visual.transpose(1, 2).reshape(B, C, H, W)

        # 4. 构建训练 Target
        loss_dict = None
        if return_loss_feats:
            pooled_visual, patch_weights = self._pool_visual_target(visual_flat, l2_result, text_mask)
            pred_l2 = self._masked_mean(l2_result, text_mask)
            pred_cl = self._masked_mean(cl_result, text_mask)
            target_cl = self.cl_visual_proj(pooled_visual).detach()

            loss_dict = {
                'pred_l2': pred_l2,
                'target_l2': pooled_visual.detach(),
                'pred_cl': pred_cl,
                'target_cl': target_cl,
                'aux_loss': aux_loss,
                'patch_weights': patch_weights.detach()
            }

            # [修改点 3] 返回逻辑调整
            # 如果 return_loss_feats=True (JEPA模式)，返回 dict (包含 aux_loss)
            # 如果 return_loss_feats=False (Tracking模式)，直接返回 aux_loss 供外部叠加
        if return_loss_feats:
            return out, loss_dict
        else:
            return out, aux_loss
