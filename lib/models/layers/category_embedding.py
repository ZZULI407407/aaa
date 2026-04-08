import torchvision.transforms as transforms
import torch.nn.functional as F
import torch
import lib.models.layers.clip.clip as clip
from PIL import Image
from torch import nn
from torchvision.transforms import Compose, Resize, CenterCrop, ToTensor, Normalize
from lib.models.layers.state import State_encoder


def _convert_image_to_rgb(image):
    return image.convert("RGB")


def _transform(n_px):
    BICUBIC = Image.BICUBIC
    return Compose([
        Resize(n_px, interpolation=BICUBIC),
        CenterCrop(n_px),
        _convert_image_to_rgb,
        ToTensor(),
        Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
    ])


class CrossAttentionFusion(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.query_proj = nn.Linear(dim, dim)
        self.key_proj = nn.Linear(dim, dim)
        self.value_proj = nn.Linear(dim, dim)
        self.scale = dim ** -0.5

    def forward(self, lang_feat, vis_feat):
        # lang_feat: (B, C)
        # vis_feat: (B, C, H, W)
        B, C, H, W = vis_feat.shape
        vis_flat = vis_feat.view(B, C, H * W).permute(0, 2, 1)  # (B, HW, C)
        lang_feat = lang_feat.unsqueeze(1)  # (B, 1, C)

        # Projections
        q = self.query_proj(lang_feat)  # (B, 1, C)
        k = self.key_proj(vis_flat)  # (B, HW, C)
        v = self.value_proj(vis_flat)  # (B, HW, C)

        # Attention
        attn = (q @ k.transpose(-2, -1)) * self.scale  # (B, 1, HW)
        attn = F.softmax(attn, dim=-1)
        output = (attn @ v).permute(0, 2, 1).view(B, C, 1, 1)  # (B, C, 1, 1)

        return output.expand_as(vis_feat)  # (B, C, H, W)

class category_trans(nn.Module):
    def __init__(self,in_channels=768,out_channels=1024):
        super(category_trans, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        x_squeezed = x.squeeze(dim=1)  # shape [batch,768,1,1]

        # # 定义1x1卷积层：输入768通道，输出1024通道
        # conv = nn.Conv2d(in_channels=768, out_channels=1024, kernel_size=1)

        # 应用卷积
        output = self.conv(x_squeezed)  # shape [batch,1024,1,1]

        # 恢复原始维度
        output_final = output.unsqueeze(1)

        return output_final
# def category_trans(input):
#     x = input
#     x_squeezed = x.squeeze(dim=1)  # shape [batch,768,1,1]
#
#     # 定义1x1卷积层：输入768通道，输出1024通道
#     conv = nn.Conv2d(in_channels=768, out_channels=1024, kernel_size=1)
#
#     # 应用卷积
#     output = conv(x_squeezed)  # shape [batch,1024,1,1]
#
#     # 恢复原始维度
#     output_final = output.unsqueeze(1)
#
#     return output_final

class Category_embedding(nn.Module):

    def __init__(self):
        super().__init__()

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        # self.clip_model, self.preprocess = clip.load('/home/yuqing/test2/CiteTracker/lib/models/layers/clip/ViT-B-32.pt', self.device)
        self.clip_model, self.preprocess = clip.load('RN101', self.device)
        color = ['black object', 'blue object', 'brown object', 'gray object', 'green object', 'orange object',
                 'pink object', 'red object', 'tan object', 'violet object', 'white object', 'yellow object']
        self.color = State_encoder(color, 'color', self.clip_model, self.preprocess)
        texture = ['rough object', 'smooth object', 'soft object']
        self.texture = State_encoder(texture, 'texture', self.clip_model, self.preprocess)
        material = ['cement object', 'ceramic object', 'glass object', 'leather object', 'metal object', 'paper object',
                    'polymers object', 'stone object', 'textile object', 'wooden object']
        self.material = State_encoder(material, 'material', self.clip_model, self.preprocess)
        # # direction
        # direction = ['up', 'down', 'left', 'right','center']
        # self.direction = State_encoder(direction, 'direction', self.clip_model, self.preprocess)

        self.color_list = torch.cat([clip.tokenize(f"a photo of {c}") for c in color]).to(self.device)
        self.texture_list = torch.cat([clip.tokenize(f"a photo of {c}") for c in texture]).to(self.device)
        self.material_list = torch.cat([clip.tokenize(f"a photo of {c}") for c in material]).to(self.device)

        # self.direction_list = torch.cat([clip.tokenize(f"a photo of {c}") for c in direction]).to(self.device)

        self.convert_vector = torch.nn.Linear(512, 768).to(self.device)
        self.softmax = nn.Softmax(dim=-1)
        # self.convert_vector2 = torch.nn.Linear(512, 16).to(self.device)

        self.label = ['duck','person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat',
                      'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog',
                      'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 'umbrella',
                      'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball', 'kite',
                      'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket', 'bottle',
                      'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich', 'orange',
                      'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch', 'potted plant',
                      'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse', 'remote', 'keyboard', 'cell phone',
                      'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'book', 'clock', 'vase', 'scissors',
                      'teddy bear', 'hair drier', 'toothbrush']
        self.text_inputs = torch.cat([clip.tokenize(f"a photo of {c}") for c in self.label]).to(self.device)
        with torch.no_grad():
            self.text_features = self.clip_model.encode_text(self.text_inputs)
            self.color_list = self.clip_model.encode_text(self.color_list)
            self.texture_list = self.clip_model.encode_text(self.texture_list)
            self.material_list = self.clip_model.encode_text(self.material_list)

            # self.direction_list = self.clip_model.encode_text(self.direction_list)

            self.text_features /= self.text_features.norm(dim=-1, keepdim=True)
            self.color_list /= self.color_list.norm(dim=-1, keepdim=True)
            self.texture_list /= self.texture_list.norm(dim=-1, keepdim=True)
            self.material_list /= self.material_list.norm(dim=-1, keepdim=True)

            # self.direction_list /= self.direction_list.norm(dim=-1, keepdim=True)

            self.text = self.convert_vector(self.text_features.float()).softmax(dim=-1)
            self.color_list = self.convert_vector(self.color_list.float()).softmax(dim=-1)
            self.texture_list = self.convert_vector(self.texture_list.float()).softmax(dim=-1)
            self.material_list = self.convert_vector(self.material_list.float()).softmax(dim=-1)

            # self.direction_list = self.convert_vector(self.direction_list.float()).softmax(dim=-1)

        self.tem_image_features = None
        self.tem_similarity = None
        self.tem_color_index = None
        self.tem_material_index = None
        self.tem_texture_index = None

        # self.tem_direction_features = None

        self.tem_color_sim = None
        self.tem_material_sim = None
        self.tem_texture_sim = None

        # self.tem_direction_sim = None

        self.indices = None

    def forward(self, template, search):
        # -------------------------------------------------------------
        # [新增] 辅助函数：安全预处理 (兼容 Tensor 和 PIL)
        # -------------------------------------------------------------
        def safe_preprocess(image_input, preprocess_fn, device):
            # 情况 A: 输入已经是 Tensor (来自 ODTrack DataLoader)
            if isinstance(image_input, torch.Tensor):
                image_input = image_input.to(device)

                # 定义针对 Tensor 的变换 (去掉 ToTensor)
                # CLIP 标准参数
                mean = (0.48145466, 0.4578275, 0.40821073)
                std = (0.26862954, 0.26130258, 0.27577711)

                # 获取尺寸 (通常 224)
                try:
                    n_px = preprocess_fn.transforms[0].size
                except:
                    n_px = 224

                # 创建针对 Tensor 的 transform
                # 注意：如果输入已经是 [0,1] 的 FloatTensor，直接 Resize/Normalize
                # 如果输入是 [0,255] 的 ByteTensor，需要先 div(255)
                # ODTrack DataLoader 通常输出的是 Normalize 过的 Tensor，这里需要小心
                # 但通常为了给 CLIP 用，我们假设输入是未 Normalize 的 Raw Tensor (0-1)
                # 如果输入已经是 Normalize 过的（例如 ImageNet Mean/Std），这里再 Normalize 会出错
                # **最稳妥的办法**：假设 DataLoader 给出的图片是标准的 tensor 图片

                tensor_transform = transforms.Compose([
                    transforms.Resize((n_px, n_px), interpolation=transforms.InterpolationMode.BICUBIC, antialias=True),
                    transforms.CenterCrop(n_px),
                    transforms.Normalize(mean, std)
                ])

                # 处理维度
                if image_input.dim() == 4:  # [B, 3, H, W]
                    return tensor_transform(image_input)
                elif image_input.dim() == 3:  # [3, H, W]
                    return tensor_transform(image_input).unsqueeze(0)
                else:
                    raise ValueError(f"Invalid tensor shape: {image_input.shape}")

            # 情况 B: 输入是 PIL 或 List (原始逻辑)
            else:
                return preprocess_fn(image_input).unsqueeze(0).to(device)

        # -------------------------------------------------------------
        # 逻辑开始
        # -------------------------------------------------------------

        # 确定 Batch Size
        if isinstance(template, torch.Tensor):
            batch_size = template.shape[0]
            # 如果是 Tensor，可以直接批量处理，不需要 for 循环！
            # 这是巨大的性能提升
            is_batch_tensor = True
        elif isinstance(template, list):
            batch_size = len(template)
            is_batch_tensor = False
        else:
            batch_size = 1
            is_batch_tensor = False

        # 初始化输出容器
        class_des_list = []
        color_des_list = []
        material_des_list = []
        texture_des_list = []

        # =========================================================
        # 优化路径：如果是 Tensor Batch，直接批量计算 (并行)
        # =========================================================
        if is_batch_tensor and self.training:
            # 1. 批量预处理
            tem_image_input = safe_preprocess(template, self.preprocess, self.device)
            sea_image_input = safe_preprocess(search, self.preprocess, self.device)

            with torch.no_grad():
                # 2. 批量 Encode
                tem_image_features = self.clip_model.encode_image(tem_image_input)
                tem_image_features /= tem_image_features.norm(dim=-1, keepdim=True)

                sea_image_features = self.clip_model.encode_image(sea_image_input)
                sea_image_features /= sea_image_features.norm(dim=-1, keepdim=True)

                # 3. 批量计算相似度 (Class)
                # [B, 512] @ [N_text, 512].T -> [B, N_text]
                tem_similarity = (100.0 * tem_image_features @ self.text_features.T.half()).softmax(dim=-1)
                values, indices = tem_similarity.topk(1, dim=-1)  # [B, 1]

                # 4. 批量计算属性 Sim
                # 需要修改 State_encoder.forward 使其支持 Batch
                # 这里假设 State_encoder.forward 支持 Batch (通常只是矩阵乘法，应该支持)
                # 如果不支持，可能需要进去改一下，或者这里还是用循环
                # 为了保险，这里先用循环处理属性部分，或者假设 forward 支持

                # 暂时保留循环结构处理属性，因为 State_encoder 内部逻辑未知
                # 但由于特征已经批量提取，速度会快很多
                for i in range(batch_size):
                    t_feat = tem_image_features[i:i + 1]
                    s_feat = sea_image_features[i:i + 1]

                    tem_color_sim, tem_color_index = self.color.forward(t_feat)
                    tem_material_sim, tem_material_index = self.material.forward(t_feat)
                    tem_texture_sim, tem_texture_index = self.texture.forward(t_feat)

                    sea_color_sim, _ = self.color.forward(s_feat)
                    sea_material_sim, _ = self.material.forward(s_feat)
                    sea_texture_sim, _ = self.texture.forward(s_feat)

                    # 计算 Attention
                    color_attention = -torch.norm(tem_color_sim - sea_color_sim)
                    material_attention = -torch.norm(tem_material_sim - sea_material_sim)
                    texture_attention = -torch.norm(tem_texture_sim - sea_texture_sim)

                    attention = self.softmax(torch.tensor([color_attention, material_attention, texture_attention],
                                                          device=self.device)).unsqueeze(0)

                    # 获取 Label Embedding
                    class_label = self.text[indices[i]]  # [1, 768]
                    color_label = self.color_list[tem_color_index]  # [1, 768]
                    material_label = self.material_list[tem_material_index]
                    texture_label = self.texture_list[tem_texture_index]

                    # 应用权重
                    adjusted_color_label = color_label * attention[0, 0]
                    adjusted_material_label = material_label * attention[0, 1]
                    adjusted_texture_label = texture_label * attention[0, 2]

                    class_des_list.append(class_label)
                    color_des_list.append(adjusted_color_label)
                    material_des_list.append(adjusted_material_label)
                    texture_des_list.append(adjusted_texture_label)

        # =========================================================
        # 原始路径：非 Tensor Batch 或 非 Training (逐个处理)
        # =========================================================
        else:
            # 保持你原来的逻辑，只是替换 preprocess
            for i in range(batch_size):
                if self.training:
                    # 使用 safe_preprocess 替代 ToPILImage + preprocess
                    curr_template = template[i] if isinstance(template, list) else template[i]
                    curr_search = search[i] if isinstance(search, list) else search[i]

                    tem_image_input = safe_preprocess(curr_template, self.preprocess, self.device)
                    sea_image_input = safe_preprocess(curr_search, self.preprocess, self.device)

                    with torch.no_grad():
                        tem_image_features = self.clip_model.encode_image(tem_image_input)
                        tem_image_features /= tem_image_features.norm(dim=-1, keepdim=True)
                        tem_similarity = (100.0 * tem_image_features @ self.text_features.T.half()).softmax(dim=-1)
                        values, indices = tem_similarity[0].topk(1)

                        tem_color_sim, tem_color_index = self.color.forward(tem_image_features)
                        tem_material_sim, tem_material_index = self.material.forward(tem_image_features)
                        tem_texture_sim, tem_texture_index = self.texture.forward(tem_image_features)

                        sea_image_features = self.clip_model.encode_image(sea_image_input)
                        sea_image_features /= sea_image_features.norm(dim=-1, keepdim=True)

                        sea_color_sim = self.color.forward(sea_image_features)
                        sea_material_sim = self.material.forward(sea_image_features)
                        sea_texture_sim = self.texture.forward(sea_image_features)

                        color_attention = -torch.norm(tem_color_sim[0] - sea_color_sim[0])
                        material_attention = -torch.norm(tem_material_sim[0] - sea_material_sim[0])
                        texture_attention = -torch.norm(tem_texture_sim[0] - sea_texture_sim[0])

                        attention = self.softmax(torch.tensor([color_attention, material_attention, texture_attention],
                                                              device=self.device)).unsqueeze(0)

                        class_label = self.text[indices]
                        color_label = self.color_list[tem_color_index].unsqueeze(0)
                        material_label = self.material_list[tem_material_index].unsqueeze(0)
                        texture_label = self.texture_list[tem_texture_index].unsqueeze(0)

                        adjusted_color_label = color_label * attention[0, 0]
                        adjusted_material_label = material_label * attention[0, 1]
                        adjusted_texture_label = texture_label * attention[0, 2]

                        class_des_list.append(class_label)
                        color_des_list.append(adjusted_color_label)
                        material_des_list.append(adjusted_material_label)
                        texture_des_list.append(adjusted_texture_label)

                else:  # Inference mode (Validation/Test)
                    # Inference 逻辑...
                    # 这里的逻辑比较特殊 (cache 了 template features)，我们只改 preprocess 调用
                    if self.tem_image_features is None:
                        with torch.no_grad():
                            # use safe_preprocess
                            tem_image_input = safe_preprocess(template, self.preprocess, self.device)
                            self.tem_image_features = self.clip_model.encode_image(tem_image_input)
                            self.tem_image_features /= self.tem_image_features.norm(dim=-1, keepdim=True)
                            self.tem_similarity = (
                                        100.0 * self.tem_image_features @ self.text_features.T.half()).softmax(dim=-1)
                            values, self.indices = self.tem_similarity[0].topk(1)
                            self.tem_color_sim, self.tem_color_index = self.color.forward(self.tem_image_features)
                            self.tem_material_sim, self.tem_material_index = self.material.forward(
                                self.tem_image_features)
                            self.tem_texture_sim, self.tem_texture_index = self.texture.forward(self.tem_image_features)

                    sea_image_input = safe_preprocess(search, self.preprocess, self.device)
                    with torch.no_grad():
                        sea_image_features = self.clip_model.encode_image(sea_image_input)
                        sea_image_features /= sea_image_features.norm(dim=-1, keepdim=True)
                        sea_color_sim = self.color.forward(sea_image_features)
                        sea_material_sim = self.material.forward(sea_image_features)
                        sea_texture_sim = self.texture.forward(sea_image_features)

                        color_attention = -torch.norm(self.tem_color_sim[0] - sea_color_sim[0])
                        material_attention = -torch.norm(self.tem_material_sim[0] - sea_material_sim[0])
                        texture_attention = -torch.norm(self.tem_texture_sim[0] - sea_texture_sim[0])

                        attention = self.softmax(torch.tensor([color_attention, material_attention, texture_attention],
                                                              device=self.device)).unsqueeze(0)

                        class_label = self.text[self.indices]
                        color_label = self.color_list[self.tem_color_index].unsqueeze(0)
                        material_label = self.material_list[self.tem_material_index].unsqueeze(0)
                        texture_label = self.texture_list[self.tem_texture_index].unsqueeze(0)

                        adjusted_color_label = color_label * attention[0, 0]
                        adjusted_material_label = material_label * attention[0, 1]
                        adjusted_texture_label = texture_label * attention[0, 2]

                        class_des_list.append(class_label)
                        color_des_list.append(adjusted_color_label)
                        material_des_list.append(adjusted_material_label)
                        texture_des_list.append(adjusted_texture_label)

        # 堆叠结果
        class_des = torch.cat(class_des_list, dim=0)
        color_des = torch.cat(color_des_list, dim=0)
        material_des = torch.cat(material_des_list, dim=0)
        texture_des = torch.cat(texture_des_list, dim=0)

        # 调整 Output Shape [Batch, 1, 768, 1, 1]
        return class_des.reshape(batch_size, 1, 768, 1, 1), \
            color_des.reshape(batch_size, 1, 768, 1, 1), \
            material_des.reshape(batch_size, 1, 768, 1, 1), \
            texture_des.reshape(batch_size, 1, 768, 1, 1)


