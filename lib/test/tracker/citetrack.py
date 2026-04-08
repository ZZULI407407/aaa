from lib.models.citetrack import build_citetrack
from lib.test.tracker.basetracker import BaseTracker
import torch
import numpy as np
from lib.test.tracker.vis_utils import gen_visualization
from lib.test.utils.hann import hann2d
from lib.train.data.processing_utils import sample_target
# for debug
from lib.test.tracker.data_utils import Preprocessor
from lib.utils.box_ops import clip_box
from lib.utils.ce_utils import generate_mask_cond
import cv2
import math
import matplotlib

matplotlib.use('Agg')
import os

# [Added] 引入 Transformers 用于 BLIP
from transformers import BlipProcessor, BlipForConditionalGeneration


class CiteTracker(BaseTracker):
    def __init__(self, params, dataset_name, preloaded_models=None):
        super(CiteTracker, self).__init__(params)
        self.cfg = params.cfg
        self.dataset_name = dataset_name
        self.params = params  # 确保保存 params

        if preloaded_models is not None:
            print("[CiteTracker] Using pre-loaded models (Fast Mode).")
            # 1. 获取 VideoModel (VM)
            if preloaded_models.get('vm') is not None:
                self.network = preloaded_models['vm']
            else:
                # 兜底：如果没有预加载 VM，自己加载
                self.network = build_citetrack(params.cfg, training=False)
                self.network.load_state_dict(torch.load(self.params.checkpoint, map_location='cpu')['net'], strict=True)
                self.network.cuda().eval()

            # 2. 获取 BLIP
            # 注意：你原代码中 BLIP 是按需加载的，这里我们也尝试从 preloaded 中获取
            if preloaded_models.get('blip_model') is not None:
                self.blip_model = preloaded_models['blip_model']
                if 'blip_processor' in preloaded_models:
                    self.blip_processor = preloaded_models['blip_processor']
            else:
                # 兜底：自己加载 (慢)
                pass  # 下面会处理

        else:
            print("[CiteTracker] No pre-loaded models found. Loading manually (Slow Mode)...")
            # 原有的加载逻辑
            self.network = build_citetrack(params.cfg, training=False)
            self.network.load_state_dict(torch.load(self.params.checkpoint, map_location='cpu')['net'], strict=True)
            self.network.cuda().eval()

            # 确保 network 存在
        if not hasattr(self, 'network'):
            self.network = build_citetrack(params.cfg, training=False)
            self.network.load_state_dict(torch.load(self.params.checkpoint, map_location='cpu')['net'], strict=True)
            self.network.cuda().eval()

            # -----------------------------------------------------------
            # BLIP 加载逻辑 (兼容预加载和手动加载)
            # -----------------------------------------------------------
            # 只有当还没加载 BLIP 时才执行
        if not hasattr(self, 'blip_model') or self.blip_model is None:
            print("Loading BLIP for language update...")
            blip_path = "/data/ysk/PycharmProjects/CiteTracker-main/pretrained_models/blip-image-captioning-base"
            if not os.path.exists(blip_path):
                blip_path = "Salesforce/blip-image-captioning-base"

            self.blip_processor = BlipProcessor.from_pretrained(blip_path)
            self.blip_model = BlipForConditionalGeneration.from_pretrained(blip_path).cuda()
            self.blip_model.eval()

        self.preprocessor = Preprocessor()
        self.state = None
        self.feat_sz = self.cfg.TEST.SEARCH_SIZE // self.cfg.MODEL.BACKBONE.STRIDE

        # motion constrain
        self.output_window = hann2d(torch.tensor([self.feat_sz, self.feat_sz]).long(), centered=True).cuda()

        # debug settings
        self.debug = params.debug
        self.use_visdom = params.debug
        self.frame_id = 0
        if self.debug:
            if not self.use_visdom:
                self.save_dir = "debug"
                if not os.path.exists(self.save_dir):
                    os.makedirs(self.save_dir)
            else:
                self._init_visdom(None, 1)

        self.save_all_boxes = params.save_all_boxes
        self.z_dict1 = {}
        # [State] 语言描述状态
        self.current_caption = "an object"

        # [State] DUTrack 逻辑需要的状态变量
        self.his_state = None  # 上一次更新文本时的 BBox 状态
        self.updata_key = False  # 是否需要更新的开关
        self.object_class = None  # 保存物体类别信息

    def initialize(self, image, info: dict):
        print("DEBUG: Entered initialize function")

        # forward the template once
        z_patch_arr, resize_factor, z_amask_arr = sample_target(image, info['init_bbox'], self.params.template_factor,
                                                                output_sz=self.params.template_size)

        # 保存类别信息
        self.object_class = info.get('init_class_info', {}).get('object_class_name', None)

        # 这个 if 只负责补全类别信息
        if not self.object_class and 'class' in info:
            self.object_class = info['class']

        # =================================================================
        # [Fix] 下面的代码必须取消缩进，不能放在上面的 if 里面！
        # =================================================================

        # [Modified] 初始帧描述逻辑：优先读取 info，读取不到则生成
        provided_caption = info.get('language_description', None) or info.get('nlp', None)

        if provided_caption:
            # 1. 如果有初始语言，直接使用
            if isinstance(provided_caption, list):
                self.current_caption = provided_caption[0]
            else:
                self.current_caption = str(provided_caption)
            print(f"Loaded Initial Caption from Dataset: {self.current_caption}")
        else:
            # 2. 如果没有，使用 BLIP 生成
            x, y, w, h = info['init_bbox']
            self.current_caption = self.generate_caption(image, [x, y, w, h])
            print(f"Generated Initial Caption with BLIP: {self.current_caption}")

        # [DUTrack Logic] 初始化历史状态 (这一步绝对不能跳过)
        self.his_state = info['init_bbox']
        self.updata_key = False
        # =================================================================

        self.result = info['init_bbox']
        self.z_patch_arr = z_patch_arr
        template = self.preprocessor.process(z_patch_arr, z_amask_arr)

        with torch.no_grad():
            self.memory_frames = [template.tensors]

        self.memory_masks = []
        if self.cfg.MODEL.BACKBONE.CE_LOC:
            template_bbox = self.transform_bbox_to_crop(info['init_bbox'], resize_factor,
                                                        template.tensors.device).squeeze(1)
            self.memory_masks.append(generate_mask_cond(self.cfg, 1, template.tensors.device, template_bbox))

        self.state = info['init_bbox']
        self.frame_id = 0

        if self.save_all_boxes:
            all_boxes_save = info['init_bbox'] * self.cfg.MODEL.NUM_OBJECT_QUERIES
            return {"all_boxes": all_boxes_save}

    # =================================================================
    # [Step 3] 移植 DUTrack 的更新判断逻辑 (ifupdata)
    # =================================================================
    def ifupdata(self, his, cur, h, w):
        """
        判断是否需要更新文本描述。
        基于面积比 (IoU近似) 和 移动距离。
        """
        x1, y1, w1, h1 = his
        x2, y2, w2, h2 = cur
        stride = 1 / 32  # DUTrack 原代码中的参数

        s1, s2 = w1 * h1, w2 * h2
        distance = math.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)

        # 计算面积变化比
        if s1 > s2:
            i = s2 / s1 if s1 > 0 else 0
        else:
            i = s1 / s2 if s2 > 0 else 0

        # [DUTrack Logic] 阈值判断
        # 原代码注释掉了，这里我们启用它，否则效率太低
        # 1. 如果面积变化超过 5% (i < 0.95)，认为形态变了 -> 更新
        if i < 0.95:
            return True

        # 2. 如果移动距离过大 -> 更新
        # 这里阈值设为图像尺寸的 stride 倍，或者你可以设为固定的像素值
        if distance > stride * h or distance > stride * w:
            return True

        # 默认不更新
        return False

    def track(self, image, info: dict = None):
        H, W, _ = image.shape
        self.frame_id += 1

        # 提取 Search Region
        x_patch_arr, resize_factor, x_amask_arr = sample_target(image, self.state, self.params.search_factor,
                                                                output_sz=self.params.search_size)
        search = self.preprocessor.process(x_patch_arr, x_amask_arr)

        # =================================================================
        # [Step 4] 跟踪前的更新检查 (Pre-Inference Update)
        # =================================================================
        # 逻辑：如果上一帧计算出的 updata_key 为 True，则在推理前更新文本
        if self.updata_key:
            # 重新生成描述 (相当于调用 descriptgenRefiner)
            # 使用当前的 self.state (即上一帧预测的位置) 进行裁剪
            try:
                # 注意：这里我们传入 image 和 box，内部会 crop
                new_caption = self.generate_caption(image, self.state)
                # 简单的过滤：太短的描述不要
                if len(new_caption) > 3:
                    self.current_caption = new_caption
                    # print(f"Frame {self.frame_id}: Language Updated -> {self.current_caption}")
            except Exception as e:
                print(f"BLIP Update Error: {e}")

            # [Important] 更新历史状态为当前状态 (Keyframe Update)
            self.his_state = self.state

        # --------- select memory frames ---------
        box_mask_z = None
        if self.frame_id <= self.cfg.TEST.TEMPLATE_NUMBER:
            template_list = self.memory_frames.copy()
            if self.cfg.MODEL.BACKBONE.CE_LOC:
                box_mask_z = torch.cat(self.memory_masks, dim=1)
        else:
            template_list, box_mask_z = self.select_memory_frames()
        # --------- select memory frames ---------

        # 前向传播：传入当前的文本描述
        with torch.no_grad():
            out_dict = self.network.forward(
                template=template_list,
                search=[search.tensors],
                ce_template_mask=box_mask_z,
                descript=[self.current_caption],  # 传入最新的描述
            )

        if isinstance(out_dict, list):
            out_dict = out_dict[-1]

        # add hann windows & predict boxes
        pred_score_map = out_dict['score_map']
        response = self.output_window * pred_score_map
        pred_boxes = self.network.box_head.cal_bbox(response, out_dict['size_map'], out_dict['offset_map'])
        pred_boxes = pred_boxes.view(-1, 4)

        # Baseline: Take the mean of all pred boxes
        pred_box = (pred_boxes.mean(dim=0) * self.params.search_size / resize_factor).tolist()

        # Get final box result
        new_state = clip_box(self.map_box_back(pred_box, resize_factor), H, W, margin=10)
        self.state = new_state

        # =================================================================
        # [Step 5] 计算下一帧是否需要更新 (Post-Inference Check)
        # =================================================================
        # 比较 "上次更新时的状态(his_state)" 和 "当前最新状态(state)"
        # 如果变化够大，下一帧开头就会执行更新
        self.updata_key = self.ifupdata(self.his_state, self.state, H, W)

        # -----------------------------------------------------------------

        # --------- save memory frames (Visual Memory) ---------
        # ... (原有视觉记忆更新逻辑保持不变) ...
        z_patch_arr, z_resize_factor, z_amask_arr = sample_target(image, self.state, self.params.template_factor,
                                                                  output_sz=self.params.template_size)
        cur_frame = self.preprocessor.process(z_patch_arr, z_amask_arr)
        frame = cur_frame.tensors
        if self.frame_id > self.cfg.TEST.MEMORY_THRESHOLD:
            frame = frame.detach().cpu()
        self.memory_frames.append(frame)
        if self.cfg.MODEL.BACKBONE.CE_LOC:
            template_bbox = self.transform_bbox_to_crop(self.state, z_resize_factor, frame.device).squeeze(1)
            self.memory_masks.append(generate_mask_cond(self.cfg, 1, frame.device, template_bbox))
        if 'pred_iou' in out_dict.keys():
            pred_iou = out_dict['pred_iou'].squeeze(-1)
            self.memory_ious.append(pred_iou)

        if self.save_all_boxes:
            all_boxes = self.map_box_back_batch(pred_boxes * self.params.search_size / resize_factor, resize_factor)
            all_boxes_save = all_boxes.view(-1).tolist()
            return {"target_bbox": self.state, "all_boxes": all_boxes_save}
        else:
            return {"target_bbox": self.state}

    # =================================================================
    # [Step 6] BLIP 生成函数 (模拟 descriptgenRefiner)
    # =================================================================
    def generate_caption(self, image, bbox):
        """
        根据 bbox 裁剪图像并生成描述。
        如果 info 里有 object_class，可以考虑加上 "a photo of a {class}" 的 prompt 引导。
        """
        H, W, _ = image.shape
        x, y, w, h = map(int, bbox)

        # 边界保护
        x = max(0, x)
        y = max(0, y)
        w = min(w, W - x)
        h = min(h, H - y)

        if w <= 1 or h <= 1:
            return self.current_caption

        crop_img = image[y:y + h, x:x + w]

        # OpenCV (BGR) -> RGB
        crop_img = cv2.cvtColor(crop_img, cv2.COLOR_BGR2RGB)

        with torch.no_grad():
            # 基础用法：让 BLIP 自由发挥
            # inputs = self.blip_processor(images=crop_img, return_tensors="pt").to(self.blip_model.device)

            # 进阶用法 (模拟 DUTrack 的 cls 参数)：如果有类别名，可以加 Prompt
            if self.object_class:
                text_prompt = f"a photo of a {self.object_class}, "
                inputs = self.blip_processor(images=crop_img, text=text_prompt, return_tensors="pt").to(
                    self.blip_model.device)
            else:
                inputs = self.blip_processor(images=crop_img, return_tensors="pt").to(self.blip_model.device)

            generated_ids = self.blip_model.generate(**inputs, max_new_tokens=20)
            caption = self.blip_processor.batch_decode(generated_ids, skip_special_tokens=True)[0]

        return caption

    # ... (其他辅助函数 select_memory_frames, map_box_back 等保持不变) ...
    def select_memory_frames(self):
        # 保持不变
        num_segments = self.cfg.TEST.TEMPLATE_NUMBER
        cur_frame_idx = self.frame_id
        if num_segments != 1:
            assert cur_frame_idx > num_segments
            dur = cur_frame_idx // num_segments
            indexes = np.concatenate([
                np.array([0]),
                np.array(list(range(num_segments))) * dur + dur // 2
            ])
        else:
            indexes = np.array([0])
        indexes = np.unique(indexes)
        select_frames, select_masks = [], []
        for idx in indexes:
            frames = self.memory_frames[idx]
            if not frames.is_cuda: frames = frames.cuda()
            select_frames.append(frames)
            if self.cfg.MODEL.BACKBONE.CE_LOC:
                box_mask_z = self.memory_masks[idx]
                select_masks.append(box_mask_z.cuda())
        if self.cfg.MODEL.BACKBONE.CE_LOC:
            return select_frames, torch.cat(select_masks, dim=1)
        else:
            return select_frames, None

    def map_box_back(self, pred_box: list, resize_factor: float):
        cx_prev, cy_prev = self.state[0] + 0.5 * self.state[2], self.state[1] + 0.5 * self.state[3]
        cx, cy, w, h = pred_box
        half_side = 0.5 * self.params.search_size / resize_factor
        cx_real = cx + (cx_prev - half_side)
        cy_real = cy + (cy_prev - half_side)
        return [cx_real - 0.5 * w, cy_real - 0.5 * h, w, h]

    def map_box_back_batch(self, pred_box: torch.Tensor, resize_factor: float):
        cx_prev, cy_prev = self.state[0] + 0.5 * self.state[2], self.state[1] + 0.5 * self.state[3]
        cx, cy, w, h = pred_box.unbind(-1)
        half_side = 0.5 * self.params.search_size / resize_factor
        cx_real = cx + (cx_prev - half_side)
        cy_real = cy + (cy_prev - half_side)
        return torch.stack([cx_real - 0.5 * w, cy_real - 0.5 * h, w, h], dim=-1)


def get_tracker_class():
    return CiteTracker
