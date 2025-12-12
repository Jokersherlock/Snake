# agents/base_agent.py

import torch.nn as nn
import numpy as np

class BaseAgent(object):
    """
    所有训练 Agent 的抽象基类。
    定义了外部模块 (如测试脚本) 调用的统一接口。
    """
    def __init__(self, PolicyModel, env_params):
        # 必须实现模型、设备等初始化
        raise NotImplementedError

    def act(self, state_image: np.ndarray, state_features: np.ndarray, training=False) -> int:
        """
        根据当前状态，返回一个动作 (0, 1, 2)。
        """
        raise NotImplementedError

    def load_policy(self, path: str):
        """
        从文件加载已训练好的策略权重。
        """
        raise NotImplementedError

    def save_policy(self, path: str):
        """
        保存当前策略权重到文件。
        """
        raise NotImplementedError
    
    # 训练相关的逻辑 (如 step/learn/run_evolution) 不在 BaseAgent 接口中，由各自的实现类完成