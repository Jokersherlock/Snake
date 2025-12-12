# test/test.py

import numpy as np
import pygame
import os
import time
import sys

# --- 导入配置和模块 ---
from config import Config
from envs.snake_env import SnakeEnv
# 导入所有可用的 Agent 实现类
from agents.dqn import DuelingDQNAgent 
from agents.ga import GAAgent 


def test(n_games=10, render=True, load_path=None, fps=10):
    
    # 1. 根据配置选择 Agent 类并实例化
    GRID_W, GRID_H = Config.GRID_W, Config.GRID_H
    
    env = SnakeEnv(render=render, w=GRID_W, h=GRID_H)
    
    # 获取特征维度 (确保 Agent 初始化正确)
    _, temp_feat = env.reset(random_init=False)
    FEATURE_DIM = temp_feat.shape[0]
    ACTION_SIZE = 3 
    IMAGE_SHAPE = (3, GRID_W, GRID_H)
    
    # --- 核心修正：使用 if/else 直接实例化 ---
    if Config.TEST_AGENT == "DQN":
        # DQN Agent: 不接收 initial_genome_path
        agent = DuelingDQNAgent(
            image_shape=IMAGE_SHAPE,
            feature_size=FEATURE_DIM,
            action_size=ACTION_SIZE,
        )
    elif Config.TEST_AGENT == "GA":
        # GA Agent: 接收 initial_genome_path 作为 Warm Start 参数
        agent = GAAgent(
            image_shape=IMAGE_SHAPE,
            feature_size=FEATURE_DIM,
            action_size=ACTION_SIZE,
            initial_genome_path=load_path # 直接将 load_path 传入，用于加载 .npy 基因
        )
    else:
        print(f"❌ 配置错误：Config.TEST_AGENT 必须是 'DQN' 或 'GA'。")
        env.close()
        return

    print(f"🤖 正在测试 Agent: {Config.TEST_AGENT} (Policy: {Config.POLICY_BACKBONE or Config.GA_BACKBONE})")
    print(f"加载路径: {load_path}")
    
    # 2. 加载模型
    if load_path:
        try:
            # 统一调用 load_policy
            agent.load_policy(load_path)
        except Exception as e:
            print(f"❌ 错误：加载模型失败! {e}")
            print(f"   请检查路径或 Agent/Policy 是否匹配。")
            return
            
    # 3. 测试模式：无探索 (强制设置为 0)
    # 确保 DQN 和 GA 的 act 方法都处于纯利用状态
    if hasattr(agent, 'eps'):
        agent.eps = 0.0
    
    scores = []
    
    # 4. 测试循环
    for i_game in range(1, n_games + 1):
        state_img, state_feat = env.reset(random_init=False) 
        total_reward = 0
        steps = 0

        while True:
            # ---- 事件处理（避免黑屏） ----
            if render:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        env.close()
                        return

            # ---- 核心：Agent 决策 ----
            action = agent.act(state_img, state_feat, training=False)

            # ---- 环境交互 ----
            next_img, next_feat, reward, done = env.step(action)

            state_img, state_feat = next_img, next_feat
            total_reward += reward
            steps += 1

            if done:
                break

        scores.append(env.score)

        print(
            f"Game {i_game}/{n_games} | "
            f"Food Eaten: {env.score:2d} | "
            f"Steps: {steps:3d} | "
            f"Return: {total_reward:6.2f} | "
            f"Length: {len(env.snake)}"
        )

    env.close()

    print("\n===== TEST RESULTS =====")
    print(f"Average food eaten: {np.mean(scores):.2f}")
    print(f"Max food eaten:     {np.max(scores)}")
    print(f"Min food eaten:     {np.min(scores)}")


if __name__ == "__main__":
    
    DQN_PATH = os.path.join("demo_pth","dqn_best_6_6.pth")
    GA_PATH = os.path.join("checkpoints", "best", "ga_best_genome.npy")

    # 根据 config.py 中的 Config.TEST_AGENT 值自动加载路径
    if Config.TEST_AGENT == "DQN":
        test(n_games=10, render=True, load_path=DQN_PATH)
    elif Config.TEST_AGENT == "GA":
        test(n_games=10, render=True, load_path=GA_PATH)
    else:
        # 如果配置项设置错误，只运行一次测试以显示错误信息
        test(n_games=1, render=True, load_path=None)