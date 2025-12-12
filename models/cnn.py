# models/cnn.py

import torch
import torch.nn as nn
import torch.nn.functional as F
from .policy_interface import BasePolicyNetwork # 导入基类

class CNN(BasePolicyNetwork):
    """ 继承 Policy 接口 """
    def __init__(self, input_shape, feature_size, action_size):
        super(CNN, self).__init__(input_shape, feature_size, action_size)
        
        c, h, w = input_shape
        
        # --- CNN 编码器 (原始结构保留) ---
        self.conv1 = nn.Conv2d(c, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        # ... (其它卷积层和 BN 层定义，与您提供的代码一致) ...
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(64)
        
        self.conv_out_size = 64 * h * w
        
        # 特征层
        self.feature_fc = nn.Linear(feature_size, 128)
        combined_size = self.conv_out_size + 128
        
        # --- Dueling Head (512 节点，保留原样) ---
        self.value_fc = nn.Linear(combined_size, 512)
        self.value = nn.Linear(512, 1)
        
        self.advantage_fc = nn.Linear(combined_size, 512)
        self.advantage = nn.Linear(512, action_size)

    def forward(self, state_image, state_features):
        # ... (前向传播代码与您提供的 CNN 代码一致) ...
        x = F.relu(self.bn1(self.conv1(state_image)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = x.view(x.size(0), -1)
        
        f = F.relu(self.feature_fc(state_features))
        
        combined = torch.cat((x, f), dim=1)
        
        val = F.relu(self.value_fc(combined))
        val = self.value(val)
        
        adv = F.relu(self.advantage_fc(combined))
        adv = self.advantage(adv)
        
        return val + adv - adv.mean(dim=1, keepdim=True)