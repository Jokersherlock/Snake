# utils/torch_utils.py

import torch
import numpy as np
from config import Config # 引入配置，确保 tensor 在正确设备上操作

# --- 基因转换工具 ---

def get_model_params(model):
    """
    将 PyTorch 模型的参数提取为 1D Numpy 向量 (基因)。
    """
    return torch.nn.utils.parameters_to_vector(model.parameters()).detach().cpu().numpy()

def set_model_params(model, params_vector):
    """
    将 1D Numpy 向量 (基因) 注入 PyTorch 模型的参数。
    """
    # 确保使用 GA 的 CPU 设备
    device = torch.device(Config.DEVICE_GA) if Config.DEVICE_GA == "cpu" else next(model.parameters()).device
    
    # 强制 float32
    params_tensor = torch.from_numpy(params_vector).float().to(device)
    torch.nn.utils.vector_to_parameters(params_tensor, model.parameters())