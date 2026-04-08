import torch
import math
import torch.nn as nn
from timm.layers import trunc_normal_

from .merge import _tmoe_merge, _tmoe_unmerge


class TMoELayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, r: int, alpha: float, dropout: float,
                 rs_expert: bool = False, init_method: str = 'bert',
                 expert_nums: int = 4, blc_alpha: float = 0.0, blc_weight: float = 0.0,
                 shared_expert: bool = False, route_compression: bool = False):
        super().__init__()

        self.route_compression = route_compression
        if self.route_compression:
            self.compress_expert = nn.ParameterList([nn.Parameter(torch.empty(r, in_dim)) for _ in range(expert_nums)])
        else:
            self.compress_expert = nn.Parameter(torch.empty(r, in_dim))
            
        self.enable_shared_expert = shared_expert
        assert not (self.route_compression and self.enable_shared_expert)
        
        if shared_expert:
            self.shared_expert = nn.Parameter(torch.empty(out_dim, r))
            
        self.routed_experts = nn.ParameterList([nn.Parameter(torch.empty(out_dim, r)) for _ in range(expert_nums)])
        
        self.r = r
        self.alpha = alpha
        self.rs_expert = rs_expert
        self.expert_num = expert_nums
        
        # 原有的视觉路由
        self.expert_route = nn.Linear(in_dim, self.expert_num, bias=False)

        # --- [新增: Text-driven Routing] 文本路由门控网络 ---
        self.text_gate_net = nn.Sequential(
            nn.Linear(1024, expert_nums),
            nn.GELU(),
            nn.Linear(expert_nums, expert_nums) 
            # 结尾去掉了 Sigmoid，输出 logits 留给 forward 统一做 Softmax
        )
        # 将 lambda 设置为可学习的参数，初始值对应 sigmoid(0) = 0.5
        self.text_route_lambda = nn.Parameter(torch.tensor(0.0))

        self.blc_alpha = blc_alpha
        self.blc_weight = blc_weight

        if rs_expert:
            self.scaling = alpha / math.sqrt(r)
        else:
            self.scaling = alpha / r

        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        if init_method == 'lora':
            if self.route_compression:
                for compress_expert in self.compress_expert:
                    nn.init.kaiming_uniform_(compress_expert, a=math.sqrt(5))
            else:
                nn.init.kaiming_uniform_(self.compress_expert, a=math.sqrt(5))
            if self.enable_shared_expert:
                nn.init.zeros_(self.shared_expert)
            for routed_expert in self.routed_experts:
                nn.init.zeros_(routed_expert)
        elif init_method == 'gaussian':
            if self.route_compression:
                for compress_expert in self.compress_expert:
                    nn.init.normal_(compress_expert, std=1. / self.r)
            else:
                nn.init.normal_(self.compress_expert, std=1. / self.r)
            if self.enable_shared_expert:
                nn.init.zeros_(self.shared_expert)
            for routed_expert in self.routed_experts:
                nn.init.zeros_(routed_expert)
        elif init_method == 'bert':
            if self.route_compression:
                for compress_expert in self.compress_expert:
                    trunc_normal_(compress_expert, std=.02)
            else:
                trunc_normal_(self.compress_expert, std=.02)
            if self.enable_shared_expert:
                trunc_normal_(self.shared_expert, std=.02)
            for routed_expert in self.routed_experts:
                trunc_normal_(routed_expert, std=.02)
        else:
            raise ValueError(f'Unknown init method: {init_method}')

        #nn.init.kaiming_uniform_(self.expert_route.weight, a=math.sqrt(5))

    def forward(self, x: torch.Tensor, text_cond: torch.Tensor = None):

        # ---- [视觉空间路由 logits] ----
        vis_logits = self.expert_route(x)  # (B, L, num_experts)

        # ---- [文本条件路由融合] ----
        if text_cond is not None:
            # text_cond: (B, D) 或 (B, 1, D)
            if text_cond.dim() == 3:
                text_cond = text_cond.squeeze(1)

            # 文本 -> 各专家的全局 logit 偏置
            text_logits = self.text_gate_net(text_cond)   # (B, num_experts)
            text_logits = text_logits.unsqueeze(1)         # (B, 1, num_experts)

            # 可学习的插值系数（0 附近初始化，训练初期以视觉为主）
            lam = torch.sigmoid(self.text_route_lambda)

            # Logits 层面加权融合（Late Fusion）
            fused_logits = (1.0 - lam) * vis_logits + lam * text_logits
            route_weight = fused_logits.softmax(dim=-1)
        else:
            route_weight = vis_logits.softmax(dim=-1)

        if self.route_compression:
            results = []
            for i in range(self.expert_num):
                compress_expert_out = self.dropout(x) @ self.compress_expert[i].transpose(0, 1)
                results.append(torch.unsqueeze(route_weight[:,:,i], -1) * (compress_expert_out @ self.routed_experts[i].transpose(0, 1)) * self.scaling)
        else:
            results = []
            compress_expert_out = self.dropout(x) @ self.compress_expert.transpose(0, 1)
            if self.enable_shared_expert:
                results.append((compress_expert_out @ self.shared_expert.transpose(0, 1)) * self.scaling)
            for i in range(self.expert_num):
                results.append(torch.unsqueeze(route_weight[:,:,i], -1) * (compress_expert_out @ self.routed_experts[i].transpose(0, 1)) * self.scaling)
        return sum(results)


class LinearWithTMoE(nn.Module):
    def __init__(self, linear: nn.Linear, r: int, alpha: float, dropout: float, rs_expert: bool=False, init_method: str='bert',
                 merge_on_eval: bool = False, expert_nums: int = 4, shared_expert: bool = False, route_compression: bool = False):
        super().__init__()
        self.linear = linear
        self.tmoe = TMoELayer(linear.in_features, linear.out_features, r, alpha, dropout, rs_expert, init_method, expert_nums=expert_nums, shared_expert=shared_expert, route_compression=route_compression)
        self.merge_on_eval = merge_on_eval
        self.merged = False

    def forward(self, x: torch.Tensor, text_cond: torch.Tensor = None):
        return self.linear(x) + self.tmoe(x, text_cond)

class LinearWithTMoE_TimmQKV(nn.Module):
    def __init__(self, linear: nn.Linear, r: int, alpha: float, dropout: float, rs_expert: bool = False,
                 init_method: str = 'bert',
                 target_q: bool = True, target_k: bool = True, target_v: bool = True,
                 expert_nums: int = 4, shared_expert: bool = False, route_compression: bool = False):
        super().__init__()
        dim = linear.in_features
        bias = linear.bias is not None
        q = nn.Linear(dim, dim, bias, device=linear.weight.device, dtype=linear.weight.dtype)
        k = nn.Linear(dim, dim, bias, device=linear.weight.device, dtype=linear.weight.dtype)
        v = nn.Linear(dim, dim, bias, device=linear.weight.device, dtype=linear.weight.dtype)
        q.weight.data.copy_(linear.weight.data[:dim])
        k.weight.data.copy_(linear.weight.data[dim:2*dim])
        v.weight.data.copy_(linear.weight.data[2*dim:])
        q.weight.requires_grad = k.weight.requires_grad = v.weight.requires_grad = linear.weight.requires_grad
        if bias:
            q.bias.data.copy_(linear.bias.data[:dim])
            k.bias.data.copy_(linear.bias.data[dim:2*dim])
            v.bias.data.copy_(linear.bias.data[2*dim:])
            q.bias.requires_grad = k.bias.requires_grad = v.bias.requires_grad = linear.bias.requires_grad

        if target_q:
            self.q = LinearWithTMoE(q, r, alpha, dropout, rs_expert, init_method, expert_nums=expert_nums, shared_expert=shared_expert, route_compression=route_compression)
        else:
            self.q = q
        if target_k:
            self.k = LinearWithTMoE(k, r, alpha, dropout, rs_expert, init_method, expert_nums=expert_nums, shared_expert=shared_expert, route_compression=route_compression)
        else:
            self.k = k
        if target_v:
            self.v = LinearWithTMoE(v, r, alpha, dropout, rs_expert, init_method, expert_nums=expert_nums, shared_expert=shared_expert, route_compression=route_compression)
        else:
            self.v = v

    def forward(self, x: torch.Tensor, text_cond: torch.Tensor = None):
        q = self.q(x, text_cond)
        k = self.k(x, text_cond)
        v = self.v(x, text_cond)
        return torch.cat((q, k, v), dim=-1)
