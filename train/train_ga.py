# train/train_ga.py

import os
import sys
import multiprocessing as mp

# --- 导入所有必要的模块 ---
from config import Config
from agents.ga import GAAgent # 导入 GA Agent


# --- 环境和 Agent 配置 ---
GRID_W, GRID_H = Config.GRID_W, Config.GRID_H
FEATURE_DIM = Config.FEATURE_DIM
ACTION_SIZE = 3 

IMAGE_SHAPE = (3, GRID_H, GRID_W)

def train_ga():
    
    # 1. 设置多进程启动方式 (推荐在 if __name__ == "__main__": 块中设置)
    # 确保在 Windows/Linux 上多进程环境能够正确启动
    try:
        if sys.platform != 'win32':
            mp.set_start_method('spawn', force=True) 
    except RuntimeError:
        pass # 启动方式已设置

    # 2. 创建 Checkpoint 目录
    CHECKPOINT_DIR = os.path.join("checkpoints", "ga")
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    
    # 3. 实例化 Agent
    # GAAgent 会自动根据 config.py 中的 GA_BACKBONE 选择 Policy Backbone
    agent = GAAgent(
        image_shape=IMAGE_SHAPE, 
        feature_size=FEATURE_DIM, 
        action_size=ACTION_SIZE
    )

    # 4. 启动进化循环
    print(f"=====================================================")
    print(f"🧬 Starting GA Evolution (Backbone: {Config.GA_BACKBONE})")
    print(f"Population Size: {Config.GA_POP_SIZE}, Generations: {Config.GA_N_GENERATIONS}")
    print(f"=====================================================")
    
    # 调用 Agent 内部的方法来执行 GA 训练
    agent.run_evolution()
    
    print("\n✅ GA Evolution Finished.")

if __name__ == "__main__":
    train_ga()