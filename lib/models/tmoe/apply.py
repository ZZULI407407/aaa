from typing import List

from torch import nn
from . import LinearWithTMoE, LinearWithTMoE_TimmQKV


def find_all_nn_linear_names(model):
    """查找 backbone 中所有 nn.Linear 层（不考虑 requires_grad，训练模式下所有层均为 True）"""
    cls = nn.Linear
    tmoe_module_names = []
    for name, module in model.named_modules():
        if isinstance(module, cls):
            tmoe_module_names.append(name)
    return tmoe_module_names


def apply_tmoe(model: nn.Module, tmoe_module_names: List[str],
               expert_r: int, expert_alpha: float,
               expert_dropout: float = 0.0, use_rsexpert: bool = False,
               expert_nums: int = 4, init_method: str = 'bert', shared_expert: bool = False,
               route_compression: bool = False,
               start_layer: int = 0):
    """
    将指定层索引之后的 Linear 替换为 TMoE 包装。

    Args:
        start_layer: 从第 start_layer 层开始替换（0-indexed）。
                     例如 start_layer=5 表示仅替换 blocks.5 及之后的层。
    """
    replaced = []
    skipped = []
    failed = []

    for tmoe_module_name in tmoe_module_names:
        # 从模块路径中提取 block 索引，如 "blocks.7.attn.qkv" -> 7
        block_idx = None
        tokens = tmoe_module_name.split('.')
        for i, tok in enumerate(tokens):
            if tok == 'blocks' and i + 1 < len(tokens):
                try:
                    block_idx = int(tokens[i + 1])
                except ValueError:
                    pass

        # 如果无法解析 block 索引或索引 < start_layer，跳过
        if block_idx is not None and block_idx < start_layer:
            skipped.append(tmoe_module_name)
            continue

        try:
            parent_module_name = '.'.join(tokens[:-1])
            module_name = tokens[-1]
            parent_module = model.get_submodule(parent_module_name)

            if module_name == 'qkv':
                layer_cls = LinearWithTMoE_TimmQKV
            else:
                layer_cls = LinearWithTMoE
            setattr(parent_module, module_name,
                    layer_cls(getattr(parent_module, module_name), expert_r, expert_alpha,
                               expert_dropout, use_rsexpert, expert_nums=expert_nums,
                               init_method=init_method, shared_expert=shared_expert,
                               route_compression=route_compression))
            replaced.append(tmoe_module_name)
        except Exception as e:
            failed.append((tmoe_module_name, str(e)))

    print(f"[TMoE Diagnostic] Skipped (layer < {start_layer}): {len(skipped)} - {skipped[:5]}{'...' if len(skipped)>5 else ''}")
    print(f"[TMoE Diagnostic] Replaced (layer >= {start_layer}): {len(replaced)} - {replaced[:10]}{'...' if len(replaced)>10 else ''}")
    if failed:
        print(f"[TMoE Diagnostic] Failed: {failed}")
    else:
        print(f"[TMoE Diagnostic] All replacements succeeded.")
