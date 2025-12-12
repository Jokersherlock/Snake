# pretrain.py

import time
import os
import numpy as np
import torch
import random
import sys # 用于捕获错误时的退出

# --- 导入配置和模块 ---
from config import Config
from envs.snake_env import SnakeEnv
from agents.dqn import DuelingDQNAgent # 导入 DQN Agent (同时兼容离线学习)

# ==========================================
# 配置
# ==========================================
DATA_PATH = os.path.join("data", "expert_data.pkl")      # 专家数据路径
SAVE_PATH = os.path.join("data", "pretrained_model.pth") # 预训练模型保存路径

# 从 Config 中获取参数
EPOCHS = 5000 
BATCH_SIZE = Config.DQN_BATCH_SIZE 

# 设置随机种子
SEED = 0
np.random.seed(SEED)
random.seed(SEED)
torch.manual_seed(SEED)

def pretrain():
    # 1. 初始化环境 (仅为了获取维度信息)
    GRID_W, GRID_H = Config.GRID_W, Config.GRID_H
    
    # 使用 Config 中的尺寸初始化环境
    env = SnakeEnv(render=False, w=GRID_W, h=GRID_H)
    
    # 从环境中获取正确的特征维度
    _, temp_feat = env.reset(random_init=False)
    FEATURE_DIM = temp_feat.shape[0]
    
    print(f"🔧 初始化 Agent...")
    print(f"   Policy Backbone: {Config.POLICY_BACKBONE}")
    print(f"   Image Shape: (3, {GRID_H}, {GRID_W})")
    print(f"   Feature Size: {FEATURE_DIM}")
    
    # 2. 初始化 Agent
    # Agent 内部会根据 Config.POLICY_BACKBONE 自动选择 Policy Backbone
    agent = DuelingDQNAgent(
        image_shape=(3, GRID_H, GRID_W),
        feature_size=FEATURE_DIM,
        action_size=3,
        seed=SEED
    )

    # 3. 加载数据
    if not os.path.exists(DATA_PATH):
        print(f"❌ 错误：未找到 {DATA_PATH}")
        print("   请先运行 'generate_dataset.py' 生成数据！")
        return

    print(f"📥 加载专家数据...")
    # DuelingDQNAgent 内部的 load_memory_from_file 会处理 pickle 加载
    agent.load_memory_from_file(DATA_PATH) 
    
    if len(agent.memory) < BATCH_SIZE:
        print(f"❌ 数据量不足 Batch Size ({len(agent.memory)} < {BATCH_SIZE})，无法训练。")
        return

    # 4. 开始离线训练
    print(f"🚀 开始离线预训练 (Offline Pre-training)... 目标: {EPOCHS} Steps")
    
    # 打印 Device
    try:
        device_info = next(agent.q_local.parameters()).device
    except Exception:
        device_info = "Unknown (Model parameters not found)"

    print(f"  Device: {device_info}")
    
    start_time = time.time()
    losses = []

    for i in range(1, EPOCHS + 1):
        # 采样 + 学习
        # 注意：agent.learn(batch) 内部已经使用了 Config.DQN_BATCH_SIZE
        batch = agent.memory.sample() 
        
        # DuelingDQNAgent.learn(batch) 返回 loss
        loss = agent.learn(batch) 
        
        if loss is not None:
            # 必须将 loss 转换为 Python float 或 NumPy 才能存储
            if isinstance(loss, torch.Tensor):
                 losses.append(loss.item())
            else:
                 losses.append(loss)


        # 打印进度
        if i % 100 == 0:
            avg_loss = np.mean(losses[-100:]) if losses else 0
            print(f"\rStep: {i}/{EPOCHS} | Loss: {avg_loss:.4f} | Time: {time.time()-start_time:.1f}s", end="")

    print(f"\n✅ 预训练完成！总耗时: {time.time() - start_time:.2f}s")

    # 5. 验证效果
    print("\n🧐 正在验证预训练效果 (Test Run, Eps=0)...")
    
    test_scores = []
    agent.eps = 0.0 # 关闭随机探索
    
    for i in range(5): 
        state_img, state_feat = env.reset(random_init=True)
        score = 0
        steps = 0
        while True:
            # 使用 agent.act 进行 greedy policy 决策
            action = agent.act(state_img, state_feat, training=False)
            
            next_img, next_feat, reward, done = env.step(action)
            state_img, state_feat = next_img, next_feat
            score = env.score
            steps += 1
            
            # 限制最大步数，防止死循环
            if done or steps > 1000: 
                break
        
        test_scores.append(score)
        print(f"   Game {i+1}: Food Eaten = {score}, Steps = {steps}")

    avg_score = np.mean(test_scores)
    print(f"📊 平均得分: {avg_score:.1f}")
    
    if avg_score < 1.0:
        print("⚠️ 警告：分数过低，可能是数据质量差或训练次数不足。")
    else:
        print("🎉 效果不错！Agent 已经具备基础能力。")

    # 6. 保存模型
    # 在保存前，我们可以把 eps 设为一个较低的值（如 0.1），方便 load 之后直接微调
    agent.eps = 0.1 
    
    # DuelingDQNAgent.save_policy() 实现了保存功能
    os.makedirs(os.path.dirname(SAVE_PATH), exist_ok=True)
    agent.save_policy(SAVE_PATH) 
    print(f"💾 模型已保存至: {SAVE_PATH}")
    print("💡 接下来：在 train/train_dqn.py 中设置 load_path='pretrained_model.pth' 即可继续微调。")

if __name__ == "__main__":
    pretrain()