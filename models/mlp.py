# models/mlp.py

import torch
import torch.nn as nn
import torch.nn.functional as F
from .policy_interface import BasePolicyNetwork # 从同一目录导入基类

class MLP(BasePolicyNetwork):
    """ 继承 Policy 接口 """
    def __init__(self, input_shape, feature_size, action_size):
        super(MLP, self).__init__(input_shape, feature_size, action_size)
        
        c, h, w = input_shape
        self.img_flat_size = c * h * w 
        input_dim = self.img_flat_size + feature_size
        
        # 极简两层全连接
        self.fc1 = nn.Linear(input_dim, 128)
        self.fc2 = nn.Linear(128, 64)
        
        # Dueling Heads (作为 Logits/Q-Values 输出层)
        self.value = nn.Linear(64, 1)
        self.advantage = nn.Linear(64, action_size)

    def forward(self, state_image, state_features):
        # 1. 暴力拉平图像
        x = state_image.view(state_image.size(0), -1)
        
        # 2. 拼接
        combined = torch.cat((x, state_features), dim=1)
        
        # 3. MLP 推理
        x = F.relu(self.fc1(combined))
        x = F.relu(self.fc2(x))
        
        # 4. Dueling 输出
        val = self.value(x)
        adv = self.advantage(x)
        
        return val + adv - adv.mean(dim=1, keepdim=True)