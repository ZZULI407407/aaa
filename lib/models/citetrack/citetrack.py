"""
Basic CiteTracker model.
"""
import os

import torch
from torch import nn
from torch.nn.modules.transformer import _get_clones
from lib.models.layers.head import build_box_head
from lib.models.citetrack.vit import vit_base_patch16_224
from lib.models.citetrack.vit_ce import vit_large_patch16_224_ce, vit_base_patch16_224_ce
from lib.utils.box_ops import box_xyxy_to_cxcywh
from lib.models.citetrack.itpn import fast_itpn_base_3324_patch16_224
from ..tmoe.apply import find_all_nn_linear_names, apply_tmoe
from transformers import RobertaConfig, RobertaModel, RobertaTokenizerFast
from lib.models.citetrack.mlp import MlpAnchorFreeHead


class CiteTracker(nn.Module):
    """ This is the base class for CiteTracker """

    def __init__(self, transformer, box_head,
                 aux_loss=False, head_type="CORNER", token_len=1, window_size=20,
                 use_rsexpert: bool = False,
                 expert_nums: int = 4, init_method: str = 'bert', shared_expert: bool = False,
                 route_compression: bool = False,
                 backbone_tune_depth: int = 2,
                 text_embed_dim: int = 768,
                 ):
        """ Initializes the model. """
        super().__init__()
        self.backbone = transformer
        self.box_head = box_head

        if hasattr(self.backbone, 'set_grad_checkpointing'):
            self.backbone.set_grad_checkpointing(True)

        self.aux_loss = aux_loss
        self.head_type = head_type
        if head_type == "CORNER" or head_type == "CENTER":
            self.feat_sz_s = int(box_head.feat_sz)
            self.feat_len_s = int(box_head.feat_sz ** 2)

        if self.aux_loss:
            self.box_head = _get_clones(self.box_head, 6)

        self.track_query = None
        self.token_len = token_len
        self.threshold = None
        self.threshold_history = []
        self.window_size = window_size

        self.blocks = transformer.blocks
        self.backbone_tune_depth = min(max(backbone_tune_depth, 0), len(self.blocks)) if hasattr(self, "blocks") else 0

        # TMoE 参数
        self.use_rsexpert = use_rsexpert
        self.expert_nums = expert_nums
        self.init_method = init_method
        self.shared_expert = shared_expert
        self.route_compression = route_compression

        self._configure_trainable_parameters()

        # Text projector: 将 RoBERTa 文本特征 (text_embed_dim) 投影到视觉维度
        vision_dim = transformer.embed_dim
        self.text_embed_dim = text_embed_dim
        self.text_projector = nn.Sequential(
            nn.Linear(text_embed_dim, vision_dim),
            nn.GELU(),
            nn.Linear(vision_dim, vision_dim),
        )
        self._init_text_projector()

        self.update = True

        # RoBERTa 文本编码器（延迟初始化，仅在有语言描述时加载）
        self._roberta_tokenizer = None
        self._roberta_model = None
        self._roberta_path = '/data/ysk/PycharmProjects/CiteTracker-main/pretrained_models/roberta-base'

    def _get_roberta(self, device):
        """ 延迟初始化 RoBERTa 编码器 """
        if self._roberta_tokenizer is None:
            self._roberta_tokenizer = RobertaTokenizerFast.from_pretrained(self._roberta_path)
            self._roberta_model = RobertaModel.from_pretrained(self._roberta_path)
            self._roberta_model.to(device)
            self._roberta_model.eval()
        return self._roberta_tokenizer, self._roberta_model

    def initialize_tmoe(self, expert_r, expert_alpha, expert_dropout):
        """ 手动初始化 TMoE 模块：所有层均替换为 TMoE，forward 时通过 TEXT_INJECT_START 控制语言注入 """
        for i_layer, block in enumerate(self.blocks):
            linear_names = find_all_nn_linear_names(block)
            apply_tmoe(block, linear_names, expert_r, expert_alpha, expert_dropout,
                       self.use_rsexpert, self.expert_nums, self.init_method, self.shared_expert,
                       self.route_compression, start_layer=0)
        print("TMoE initialized.")

    def _init_text_projector(self):
        """ 初始化 Text Projector，MLP 部分用零初始化使训练初期 text_cond 为零 """
        for m in self.text_projector.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def _configure_trainable_parameters(self):
        for param in self.parameters():
            param.requires_grad = True

        for param in self.backbone.parameters():
            param.requires_grad = False

        if self.backbone_tune_depth > 0:
            for block in self.blocks[-self.backbone_tune_depth:]:
                for param in block.parameters():
                    param.requires_grad = True

        if hasattr(self.backbone, "norm"):
            for param in self.backbone.norm.parameters():
                param.requires_grad = True
    
    def forward(self, template: torch.Tensor,
                search: torch.Tensor,
                descript: list = None,
                ce_template_mask=None,
                ce_keep_rate=None,
                return_last_attn=False,
                text_features=None,
                ):
        assert isinstance(search, list), "The type of search is not List"

        if isinstance(template, list):
            device = template[0].device
        else:
            device = template.device

        out_dict = []
        # 用于文本特征去重：记录上一帧的清洗后文本及对应的 text_cond
        prev_l = None
        prev_text_cond = None
        # 遍历视频序列的每一帧
        for i in range(len(search)):
            text_cond = None  # 每次循环初始化，防止 UnboundLocalError

            # 如果外部已经处理好特征传进来（例如测试阶段传参）
            if text_features is not None:
                # 判断传入的是否是列表，如果是则取第 i 帧特征，否则复用
                current_tf = text_features[i] if isinstance(text_features, list) else text_features
                text_cond = self.text_projector(current_tf)

            # 针对当前帧提取文本特征（动态文本情况）
            elif descript is not None:
                # 提取第 i 帧的描述，它应该包含该 Batch 内所有样本在当前帧的文本
                current_desc = descript[i]

                # 防御性编程：确保喂给 tokenizer 的是一个一维 list
                if not isinstance(current_desc, list):
                    current_desc = [current_desc]

                # 清洗当前帧的文本
                l = [str(d) if d is not None else "" for d in current_desc]

                # 去重：若与上一帧文本完全相同则复用已有特征，避免重复过编码器
                if l == prev_l and prev_text_cond is not None:
                    text_cond = prev_text_cond
                else:
                    tokenizer, model = self._get_roberta(device)
                    with torch.no_grad():
                        encoded = tokenizer(
                            l,
                            return_tensors="pt",
                            padding=True,
                            truncation=True,
                            max_length=64,
                        )
                        encoded = {k: v.to(device) for k, v in encoded.items()}
                        roberta_out = model(**encoded)
                        text_features_from_descript = roberta_out.last_hidden_state[:, 0, :]  # (B, 768)

                    # 投影到视觉维度
                    text_cond = self.text_projector(text_features_from_descript)  # (B, vision_dim)
                    # 更新缓存
                    prev_l = l
                    prev_text_cond = text_cond

            # ==========================================
            # 执行 Backbone 视觉+文本融合以及时序特征传递
            # ==========================================
            x, aux_dict = self.backbone(z=template.copy(), x=search[i],
                                        ce_template_mask=ce_template_mask, ce_keep_rate=ce_keep_rate,
                                        return_last_attn=return_last_attn, track_query=self.track_query,
                                        token_len=self.token_len,
                                        text_cond=text_cond)

            feat_last = x
            if isinstance(x, list):
                feat_last = x[-1]
                
            enc_opt = feat_last[:, -self.feat_len_s:]  # (B, HW, C)
            
            # 核心机制：提取包含当前帧最新状态的 Token 传给下一帧
            if self.backbone.add_cls_token:
                self.track_query = (x[:, :self.token_len].clone()).detach() # stop grad  (B, N, C)
                
            att = torch.matmul(enc_opt, x[:, :1].transpose(1, 2))  # (B, HW, N)
            opt = (enc_opt.unsqueeze(-1) * att.unsqueeze(-2)).permute((0, 3, 2, 1)).contiguous() 
            
            # Forward head 预测当前帧目标框
            out = self.forward_head(opt, None)

            out.update(aux_dict)
            out['backbone_feat'] = x
            
            out_dict.append(out)
            
        return out_dict


    def forward_head(self, opt, gt_score_map=None):
        """
        enc_opt: output embeddings of the backbone, it can be (HW1+HW2, B, C) or (HW2, B, C)
        """
        # opt = (enc_opt.unsqueeze(-1)).permute((0, 3, 2, 1)).contiguous()
        bs, Nq, C, HW = opt.size()
        opt_feat = opt.view(-1, C, self.feat_sz_s, self.feat_sz_s)

        if self.head_type == "CORNER":
            # run the corner head
            pred_box, score_map = self.box_head(opt_feat, True)
            outputs_coord = box_xyxy_to_cxcywh(pred_box)
            outputs_coord_new = outputs_coord.view(bs, Nq, 4)
            out = {'pred_boxes': outputs_coord_new,
                   'score_map': score_map,
                   }
            out = MlpAnchorFreeHead(opt)
            return out

        elif self.head_type == "CENTER":
            # run the center head
            score_map_ctr, bbox, size_map, offset_map = self.box_head(opt_feat, gt_score_map)
            
            # outputs_coord = box_xyxy_to_cxcywh(bbox)
            outputs_coord = bbox
            outputs_coord_new = outputs_coord.view(bs, Nq, 4)
            
            out = {'pred_boxes': outputs_coord_new,
                    'score_map': score_map_ctr,
                    'size_map': size_map,
                    'offset_map': offset_map}
            
            return out
        else:
            raise NotImplementedError

    def _calculate_threshold(self, score_map):
        current_threshold = torch.max(score_map).item()
        self.threshold_history.append(current_threshold)
        if len(self.threshold_history) > self.window_size:
            self.threshold_history.pop(0)
        return sum(self.threshold_history) / len(self.threshold_history)

    def _is_threshold_good(self):
        return self.threshold > 0.7 if self.threshold is not None else True


def _get_clones(module, N):
    import copy
    return nn.ModuleList([copy.deepcopy(module) for i in range(N)])


def build_citetrack(cfg, training=True):
    current_dir = os.path.dirname(os.path.abspath(__file__))
    pretrained_path = os.path.join(current_dir, '../../../pretrained_models')

    if cfg.MODEL.PRETRAIN_FILE and ('CiteTracker' not in cfg.MODEL.PRETRAIN_FILE) and training:
        pretrained = os.path.join(pretrained_path, cfg.MODEL.PRETRAIN_FILE)
    else:
        pretrained = ''

    # Backbone 构建逻辑
    if cfg.MODEL.BACKBONE.TYPE == 'vit_base_patch16_224':
        backbone = vit_base_patch16_224(pretrained, drop_path_rate=cfg.TRAIN.DROP_PATH_RATE,
                                        add_cls_token=cfg.MODEL.BACKBONE.ADD_CLS_TOKEN,
                                        attn_type=cfg.MODEL.BACKBONE.ATTN_TYPE)
    elif cfg.MODEL.BACKBONE.TYPE == 'vit_base_patch16_224_ce':
        backbone = vit_base_patch16_224_ce(pretrained, drop_path_rate=cfg.TRAIN.DROP_PATH_RATE,
                                           ce_loc=cfg.MODEL.BACKBONE.CE_LOC,
                                           ce_keep_ratio=cfg.MODEL.BACKBONE.CE_KEEP_RATIO,
                                           add_cls_token=cfg.MODEL.BACKBONE.ADD_CLS_TOKEN)
    elif cfg.MODEL.BACKBONE.TYPE == 'vit_large_patch16_224_ce':
        backbone = vit_large_patch16_224_ce(pretrained, drop_path_rate=cfg.TRAIN.DROP_PATH_RATE,
                                            ce_loc=cfg.MODEL.BACKBONE.CE_LOC,
                                            ce_keep_ratio=cfg.MODEL.BACKBONE.CE_KEEP_RATIO,
                                            add_cls_token=cfg.MODEL.BACKBONE.ADD_CLS_TOKEN)
    elif cfg.MODEL.BACKBONE.TYPE == 'itpn_base':
        backbone = fast_itpn_base_3324_patch16_224(
            pretrained, drop_path_rate=cfg.TRAIN.DROP_PATH_RATE,
            cls_token=cfg.MODEL.BACKBONE.ADD_CLS_TOKEN,
        )
    else:
        raise NotImplementedError

    hidden_dim = backbone.embed_dim
    backbone.finetune_track(cfg=cfg, patch_start_index=1)  # itpn_base 的 finetune_track 忽略 patch_start_index

    box_head = build_box_head(cfg, hidden_dim)

    model = CiteTracker(
        backbone,
        box_head,
        aux_loss=False,
        head_type=cfg.MODEL.HEAD.TYPE,
        use_rsexpert=cfg.MODEL.TMOE.get('use_rsexpert', False),
        expert_nums=cfg.MODEL.TMOE.get('expert_nums', 4),
        init_method=cfg.MODEL.TMOE.get('init_method', 'bert'),
        shared_expert=cfg.MODEL.TMOE.get('shared_expert', False),
        route_compression=cfg.MODEL.TMOE.get('route_compression', False),
        backbone_tune_depth=cfg.TRAIN.get('BACKBONE_TUNE_DEPTH', 2),
        text_embed_dim=cfg.MODEL.TMOE.get('text_embed_dim', 768),
    )

    if 'ODTrack' in cfg.MODEL.PRETRAIN_FILE and training:
        model_path = os.path.join(pretrained_path, cfg.MODEL.PRETRAIN_FILE)
        try:
            checkpoint = torch.load(model_path, map_location="cpu")
            missing_keys, unexpected_keys = model.load_state_dict(checkpoint["net"], strict=False)
            print("Load OdTrack model from: " + model_path)
        except Exception as e:
            print(f"Warning: Model weights not loaded! Error: {e}")

    # 插入 TMoE 结构
    model.initialize_tmoe(
        expert_r=cfg.MODEL.TMOE.r,
        expert_alpha=cfg.MODEL.TMOE.alpha,
        expert_dropout=cfg.MODEL.TMOE.dropout,
    )

    return model
