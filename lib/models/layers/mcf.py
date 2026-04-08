import torch
import torch.nn.functional as F


def make_cyclic_matrix(vector):
    # vector: 输入的一维数组
    n = len(vector)  # 数组的长度，也是循环矩阵的行数和列数

    # 创建索引网格
    rows, cols = torch.meshgrid(torch.arange(n), torch.arange(n))

    # 计算索引偏移，这里是将列索引作为行索引的偏移量
    offset = cols - rows

    # 应用模运算以实现循环效果
    indices = (offset + n) % n

    # 使用索引来从原始数组中选取元素
    cyclic_matrix = vector[indices]

    return cyclic_matrix.view(n, n)  # 调整为 n×n 矩阵形状
def recurent_matrix(text_f, visual_f):
    shape = text_f.shape
    text_set = []
    text0 = text_f.unsqueeze(2)
    text_set.append(text0)

    visual_set = []
    visual0 = visual_f.unsqueeze(2)
    visual_set.append(visual0)

    for i in range(1, shape[1]):
        pre_text = text0[:, (shape[1] - i):, :]
        host_text = text0[:, :(shape[1] - i), :]
        text1 = torch.cat([pre_text, host_text], dim=1)
        text_set.append(text1)

        pre_visual = visual0[:, (shape[1] - i):, :]
        host_visual = visual0[:, :(shape[1] - i), :]
        visual1 = torch.cat([pre_visual, host_visual], dim=1)
        visual_set.append(visual1)

    text_vector = torch.cat(text_set, dim=2)
    visual_vector = torch.cat(visual_set, dim=2)

    text_vector = text_vector.permute(0, 2, 1)
    visual_vector = visual_vector.permute(0, 2, 1)

    return visual_vector, text_vector

def fusion_element_product(text_f, visual_f):
    visual_vector, text_vector = recurent_matrix(text_f, visual_f)

    text_f = text_f.unsqueeze(1)
    visual_f = visual_f.unsqueeze(1)

    fusion_visual = (visual_vector * visual_f).mean(dim=1)
    fusion_text = (text_vector * text_f).mean(dim=1)

    return fusion_visual, fusion_text

def fusion_matrix_multiplication(text_f, visual_f):
    visual_vector, text_vector = recurent_matrix(text_f, visual_f)

    text_f = text_f.unsqueeze(2)
    visual_f = visual_f.unsqueeze(2)

    fusion_text = torch.matmul(visual_vector, text_f)
    fusion_visual = torch.matmul(text_vector, text_f)

    fusion_text = F.relu(fusion_text)
    fusion_visual = F.relu(fusion_visual)

    fusion_text = fusion_text.squeeze(2)
    fusion_visual = fusion_visual.squeeze(2)

    return fusion_visual, fusion_text