# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
"""
Backbone modules.
"""
from collections import OrderedDict

import torch
import torch.nn.functional as F
import torchvision
from torch import nn
from torchvision.models._utils import IntermediateLayerGetter
from typing import Dict, List

from util.misc import NestedTensor, is_main_process

from .position_encoding import build_position_encoding

import IPython
#导入 IPython 的嵌入式调试工具
e = IPython.embed

#DETR，（Detection Transformer）用于图像特征提取
#实现冻结的2D批归一化,冻结的“标准化工人”,负责对图片数据进行“标准化”处理
#正常情况下，批归一化（BatchNorm）会在训练时不断调整数据的均值和方差（就像工人根据工作量调整工具）
#但这里它被“冻结”了——用预训练好的固定值，不再变化。这能让模型更稳定，尤其在用别人训练好的 ResNet 模型时。
#比如，当加载预训练的 ResNet 时，它确保统计量不变，防止模型“忘掉”学到的东西。
class FrozenBatchNorm2d(torch.nn.Module):
    """
    BatchNorm2d where the batch statistics and the affine parameters are fixed.

    Copy-paste from torchvision.misc.ops with added eps before rqsrt,
    without which any other policy_models than torchvision.policy_models.resnet[18,34,50,101]
    produce nans.
    这是从 torchvision.misc.ops 复制的，并添加了 eps（小常数）
    以避免某些 ResNet 模型产生 NaN（Not a Number）值
    """

    def __init__(self, n):
        #调用父类 torch.nn.Module 的初始化
        super(FrozenBatchNorm2d, self).__init__()
        #注册缓冲区，weight 是可学习的仿射参数（缩放因子），bias 是可学习的仿射参数（偏移）
        #running_mean 是批统计的运行均值，running_var 是批统计的运行方差
        self.register_buffer("weight", torch.ones(n))
        self.register_buffer("bias", torch.zeros(n))
        self.register_buffer("running_mean", torch.zeros(n))
        self.register_buffer("running_var", torch.ones(n))

    #重写方法：当加载模型状态字典时调用，用于处理状态字典的兼容性
    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        #构造键名
        num_batches_tracked_key = prefix + 'num_batches_tracked'
        #检查状态字典中是否存在该键，删除该键
        if num_batches_tracked_key in state_dict:
            del state_dict[num_batches_tracked_key]

        # 调用父类方法，完成状态加载
        super(FrozenBatchNorm2d, self)._load_from_state_dict(
            state_dict, prefix, local_metadata, strict,
            missing_keys, unexpected_keys, error_msgs)

    #前向传播方法，定义输入 x（张量）的处理逻辑
    def forward(self, x):
        # move reshapes to the beginning
        # to make it fuser-friendly
        # 重塑weight为广播形状，重塑bias为广播形状
        w = self.weight.reshape(1, -1, 1, 1)
        b = self.bias.reshape(1, -1, 1, 1)
        rv = self.running_var.reshape(1, -1, 1, 1)
        rm = self.running_mean.reshape(1, -1, 1, 1)
        #小常数：防止除零错误
        eps = 1e-5
        #计算缩放因子，rsqrt 是平方根的倒数，公式为 weight / sqrt(running_var + eps)
        scale = w * (rv + eps).rsqrt()
        #计算偏移量
        bias = b - rm * scale
        return x * scale + bias

#骨干网络的“基础框架”,这是一个基础类，负责搭建骨干网络的核心
#它接收一个骨干模型（比如 ResNet），决定是否训练它、输出多少通道（特征的“宽度”），以及是否返回中间层的特征。
class BackboneBase(nn.Module):

    def __init__(self, backbone: nn.Module, train_backbone: bool, num_channels: int, return_interm_layers: bool):
        super().__init__()
        # for name, parameter in backbone.named_parameters(): # only train later layers # TODO do we want this?
        #     if not train_backbone or 'layer2' not in name and 'layer3' not in name and 'layer4' not in name:
        #         parameter.requires_grad_(False)
        if return_interm_layers:
            return_layers = {"layer1": "0", "layer2": "1", "layer3": "2", "layer4": "3"}
        else:
            return_layers = {'layer4': "0"}
        self.body = IntermediateLayerGetter(backbone, return_layers=return_layers)
        self.num_channels = num_channels

    def forward(self, tensor):
        xs = self.body(tensor)
        return xs
        # out: Dict[str, NestedTensor] = {}
        # for name, x in xs.items():
        #     m = tensor_list.mask
        #     assert m is not None
        #     mask = F.interpolate(m[None].float(), size=x.shape[-2:]).to(torch.bool)[0]
        #     out[name] = NestedTensor(x, mask)
        # return out

# ResNet 骨干的“具体实现”
# 这是 BackboneBase 的具体版本，用 ResNet（一种经典的图像分类网络）作为骨干。
# 它加载预训练的 ResNet 模型，应用冻结批归一化，并根据参数决定输出通道数（ResNet18/34 是 512，别的如 ResNet50 是 2048）。
class Backbone(BackboneBase):
    """ResNet backbone with frozen BatchNorm."""
    def __init__(self, name: str,
                 train_backbone: bool,
                 return_interm_layers: bool,
                 dilation: bool):
        backbone = getattr(torchvision.models, name)(
            replace_stride_with_dilation=[False, False, dilation],
            pretrained=is_main_process(), norm_layer=FrozenBatchNorm2d) # pretrained # TODO do we want frozen batch_norm??
        num_channels = 512 if name in ('resnet18', 'resnet34') else 2048
        super().__init__(backbone, train_backbone, num_channels, return_interm_layers)

# 骨干和位置编码的“组合大师”
# 这是一个“组合器”，把骨干网络和位置编码（position_embedding）绑在一起
# 位置编码就像给每个特征像素加一个“坐标标签”，告诉 Transformer“这个点在图片的哪里”（因为 Transformer 不懂空间位置）。
# 骨干网络是“摄影师”，拍出特征照片；位置编码是“地图标注员”，在每张照片上标出经纬度。Joiner 把它们合体：
class Joiner(nn.Sequential):
    def __init__(self, backbone, position_embedding):
        super().__init__(backbone, position_embedding)

    def forward(self, tensor_list: NestedTensor):
        xs = self[0](tensor_list)
        out: List[NestedTensor] = []
        pos = []
        for name, x in xs.items():
            out.append(x)
            # position encoding
            pos.append(self[1](x).to(x.dtype))

        return out, pos

# 骨干网络的“建造工厂”
# build_backbone(args) → 创建 Backbone（用 ResNet） → 用 Joiner 组合位置编码 → 输出模型。
# 在 DETR 中，骨干是“看”的第一步。没有它，Transformer 就没法“理解”图片。这代码让模型能从简单图片学到复杂检测，比如自动标注一个物体的位置。
def build_backbone(args):
    position_embedding = build_position_encoding(args)
    train_backbone = args.lr_backbone > 0
    return_interm_layers = args.masks
    backbone = Backbone(args.backbone, train_backbone, return_interm_layers, args.dilation)
    model = Joiner(backbone, position_embedding)
    model.num_channels = backbone.num_channels
    return model
