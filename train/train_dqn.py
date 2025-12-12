# train/train_dqn.py

import os
import random
import time
from collections import deque
import numpy as np
import matplotlib.pyplot as plt
import torch 

# --- 导入所有必要的模块 (新架构路径) ---
from config import Config
from envs.snake_env import SnakeEnv
from agents.dqn import DuelingDQNAgent # DQN 算法逻辑


# ==========================================
# 配置部分
# ==========================================
CHECKPOINT_DIR = os.path.join("checkpoints", "dqn")
PRETRAINED_PATH = os.path.join(CHECKPOINT_DIR, "pretrained_model.pth")

FINAL_PATH = os.path.join(CHECKPOINT_DIR, "final_checkpoint.pth")
LOG_FILE = os.path.join(CHECKPOINT_DIR, "dqn_log.txt") # ★ 新增日志文件路径 ★

MIGRATE_PATH = os.path.join("demo_pth", "dqn_best_6_6.pth")
#MIGRATE_PATH = None

os.makedirs(CHECKPOINT_DIR, exist_ok=True)

# 设置随机种子
SEED = 0
np.random.seed(SEED)
random.seed(SEED)
torch.manual_seed(SEED)

# 从 Config 中获取保存间隔
SAVE_INTERVAL = Config.DQN_SAVE_INTERVAL


def train_dqn(n_episodes=5000, max_t=None, load_path=None):
    
    # 1. 环境初始化
    GRID_W, GRID_H = Config.GRID_W, Config.GRID_H
    
    env = SnakeEnv(render=False, w=GRID_W, h=GRID_H)
    _, temp_feat = env.reset(random_init=False)
    FEATURE_DIM = temp_feat.shape[0] 
    
    ACTION_SIZE = 3 
    IMAGE_SHAPE = (3, GRID_H, GRID_W)
    
    print(f"🌍 环境初始化: {env.w}x{env.h} Grid (Configured)")
    print(f"👀 Policy Backbone: {Config.POLICY_BACKBONE}")
    
    if max_t is None:
        max_t = env.w * env.h * 8 

    # 2. 创建 Agent
    agent = DuelingDQNAgent(
        image_shape=IMAGE_SHAPE, 
        feature_size=FEATURE_DIM,
        action_size=ACTION_SIZE,
        seed=SEED
    )
    
    # 3. 加载逻辑 & Epsilon 策略
    eps_start = Config.DQN_EPS_START
    eps_end = Config.DQN_EPS_END
    eps_decay = Config.DQN_EPS_DECAY
    model_loaded = False

    if load_path and os.path.exists(load_path):
        agent.load_policy(load_path)
        model_loaded = True
        
    elif os.path.exists(PRETRAINED_PATH):
        agent.load_policy(PRETRAINED_PATH)
        model_loaded = True
    elif os.path.exists(MIGRATE_PATH): # 检查是否存在 6x6 模型
        agent.load_and_migrate_policy(MIGRATE_PATH) 
        model_loaded = True




    if model_loaded:
        eps_start = Config.DQN_FT_EPS_START
        eps_decay = Config.DQN_FT_EPS_DECAY 

    eps = eps_start
    agent.eps = eps 
    
    # 4. 记录训练数据
    scores = []
    scores_window = deque(maxlen=100)
    food_scores = []
    food_window = deque(maxlen=100)

    start_time = time.time()

    # ★ 写入文件头信息 ★
    log_header = "Ep | Avg Rwd | Avg Food | Eps | Time(s) | LR\n"
    with open(LOG_FILE, "w") as f:
        f.write(log_header)

    # =====================================================
    #                 MAIN TRAINING LOOP
    # =====================================================
    try:
        if Config.POLICY_BACKBONE == "CNN":
            device_info = agent.q_local.conv1.weight.device
        else:
            device_info = agent.q_local.fc1.weight.device
    except AttributeError:
        device_info = "CPU" 
        
    print(f"\nStarting training on {device_info}...")
    print(f"Target Episodes: {n_episodes}")
    
    for i_episode in range(1, n_episodes + 1):
        
        state_img, state_features = env.reset(random_init=True) 
        
        episode_reward = 0
        agent.eps = eps

        for t in range(max_t):
            action = agent.act(state_img, state_features, training=True)
            next_image, next_features, reward, done = env.step(action)

            scaled_reward = reward / 10.0

            agent.step(state_img, state_features, action, scaled_reward, next_image, next_features, done)

            state_img, state_features = next_image, next_features
            episode_reward += reward

            if done:
                break
        
        # 记录本局数据
        food_count = env.score
        scores_window.append(episode_reward)
        scores.append(episode_reward)
        food_window.append(food_count)
        food_scores.append(food_count)

        # 更新 Epsilon
        eps = max(eps_end, eps * eps_decay)

        # -------- 打印日志 (控制台实时输出) --------
        avg_rwd = np.mean(scores_window)
        avg_food = np.mean(food_window)
        current_lr = agent.optimizer.param_groups[0]['lr']
        
        print(
            f"\rEp {i_episode} | "
            f"Rwd: {avg_rwd:.2f} | "
            f"Food: {avg_food:.1f} | "
            f"Eps: {agent.eps:.3f} | "
            f"Last: {food_count} | "
            f"Len: {len(env.snake)}" + " " * 8, 
            end=""
        )

        # -------- 永久日志 (每100局写入文件和控制台) --------
        if i_episode % 100 == 0:
            log_message_console = (
                f"\rEp {i_episode} | "
                f"Avg Rwd: {avg_rwd:.2f} | "
                f"Avg Food: {avg_food:.2f} | "
                f"Time: {int(time.time()-start_time)}s | "
                f"LR: {current_lr:.2e}" + " " * 8
            )
            print(log_message_console)
            
            # ★ 写入文件 ★
            log_message_file = (
                f"{i_episode:<4} | {avg_rwd:7.2f} | {avg_food:8.2f} | "
                f"{agent.eps:.3f} | {int(time.time()-start_time):7d} | {current_lr:.2e}\n"
            )
            with open(LOG_FILE, "a") as f:
                f.write(log_message_file)


        # 保存 Checkpoint
        if i_episode % SAVE_INTERVAL == 0:
            cp_path = os.path.join(CHECKPOINT_DIR, f"checkpoint_ep_{i_episode}.pth")
            agent.save_policy(cp_path)
            agent.save_policy(os.path.join(CHECKPOINT_DIR, "dqn_best.pth"))

    # =====================================================
    #                 TRAINING FINISHED
    # =====================================================
    print(f"\nTraining completed in {time.time()-start_time:.2f} seconds.")
    
    agent.save_policy(FINAL_PATH)
    print(f"Final model saved to {FINAL_PATH}")

    # -------- 绘图 (保持不变) --------
    fig, ax = plt.subplots(2, 1, figsize=(10, 8))
    
    # Reward
    ax[0].plot(scores, label='Total Reward', alpha=0.3)
    if len(scores) >= 100:
        ax[0].plot(np.convolve(scores, np.ones(100)/100, mode='valid'), label='Moving Avg (100)', color='red', linewidth=2)
    ax[0].set_ylabel("Total Reward")
    ax[0].set_title(f"DQN Training Result ({GRID_W}x{GRID_H} Map) - Backbone: {Config.POLICY_BACKBONE}")
    ax[0].grid(True)
    ax[0].legend()

    # Food
    ax[1].plot(food_scores, color='orange', label='Food Eaten', alpha=0.3)
    if len(food_scores) >= 100:
        ax[1].plot(np.convolve(food_scores, np.ones(100)/100, mode='valid'), label='Moving Avg (100)', color='blue', linewidth=2)
    ax[1].set_xlabel("Episode")
    ax[1].set_ylabel("Food Count")
    ax[1].grid(True)
    ax[1].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(CHECKPOINT_DIR, f"training_result_{GRID_W}x{GRID_H}_{Config.POLICY_BACKBONE}.png"))
    # plt.show() 

if __name__ == "__main__":
    train_dqn(n_episodes=5000)