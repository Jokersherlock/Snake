# models/policy_interface.py

import torch.nn as nn

class BasePolicyNetwork(nn.Module):
    """
    所有神经网络 Backbones 必须继承的抽象基类。
    """
    def __init__(self, input_shape, feature_size, action_size):
        # ★★★ 核心修正：移除 raise NotImplementedError ★★★
        # BasePolicyNetwork 必须调用 nn.Module 的构造函数，
        # 否则子类如 CNN 在其 __init__ 中调用 super() 时就会报错。
        super(BasePolicyNetwork, self).__init__() 
        
        # NOTE: 这里不定义任何层，只负责调用 nn.Module.__init__
        # 参数用于约束子类的签名。

    def forward(self, state_image, state_features):
        """
        统一的前向传播接口：接收图像和特征，返回 Logits/Q-Values。
        """
        raise NotImplementedError("BasePolicyNetwork 的子类必须实现 forward 方法")