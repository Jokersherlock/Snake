# generate_dataset.py

import numpy as np
import pickle
import os
import random
from collections import deque, namedtuple
import sys

# --- 导入配置和模块 ---
from config import Config
from envs.snake_env import SnakeEnv, DIRECTIONS # 保持 DIRECTIONS 导入，方便 BFS 使用


# ==========================================
# 1. BFS 寻路算法
# ==========================================
def bfs_shortest_path(env, start, target):
    """
    使用 BFS 寻找从 start 到 target 的最短路径。
    返回: 下一步的坐标 (x, y)，如果无路可走则返回 None
    """
    queue = deque([[start]])
    visited = set([start])
    
    # 障碍物包括：蛇身（把整个蛇身都视为障碍，防止追尾）
    obstacles = set(env.snake) 
    
    while queue:
        path = queue.popleft()
        x, y = path[-1]
        
        if (x, y) == target:
            return path[1] if len(path) > 1 else target 
        
        # 搜索上下左右
        for dx, dy in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
            nx, ny = x + dx, y + dy
            
            # 检查边界和障碍物
            if 0 <= nx < env.w and 0 <= ny < env.h:
                if (nx, ny) not in obstacles and (nx, ny) not in visited:
                    visited.add((nx, ny))
                    new_path = list(path)
                    new_path.append((nx, ny))
                    queue.append(new_path)
    
    return None 

# ==========================================
# 2. 坐标转相对动作
# ==========================================
def get_action_from_coord(env, next_pos):
    """
    将绝对坐标 (next_pos) 转换为相对动作 (0, 1, 2)
    """
    if next_pos is None:
        return None 

    head_x, head_y = env.snake[-1]
    nx, ny = next_pos
    
    dx = nx - head_x
    dy = ny - head_y
    
    # 确定目标绝对方向
    target_dir = None
    if dx == 1: target_dir = DIRECTIONS.RIGHT
    elif dx == -1: target_dir = DIRECTIONS.LEFT
    elif dy == 1: target_dir = DIRECTIONS.DOWN
    elif dy == -1: target_dir = DIRECTIONS.UP
    
    if target_dir is None: return 0 
    
    # 转换为相对动作
    # cw = [RIGHT, DOWN, LEFT, UP]
    cw = [DIRECTIONS.RIGHT, DIRECTIONS.DOWN, DIRECTIONS.LEFT, DIRECTIONS.UP]
    curr_idx = cw.index(env.direction)
    target_idx = cw.index(target_dir)
    
    diff = (target_idx - curr_idx) % 4
    
    if diff == 0: return 0  # 直行
    elif diff == 1: return 1 # 右转
    elif diff == 3: return 2 # 左转
    else: return 0 # 掉头

# ==========================================
# 3. BFS 策略主函数 (带噪音)
# ==========================================
def noisy_bfs_policy(env, epsilon=0.2):
    """
    带噪音的 BFS 策略，用于生成多样性数据。
    """
    head = env.snake[-1]
    food = env.food
    
    # --- 1. 制造噪音 (Exploration/Error) ---
    if random.random() < epsilon:
        return random.randint(0, 2)

    # --- 2. 正常 BFS 教学 ---
    next_pos = bfs_shortest_path(env, head, food)
    
    # 如果 BFS 找不到路（被围住），尝试苟活模式
    if next_pos is None:
        for dx, dy in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
            nx, ny = head[0] + dx, head[1] + dy
            # 找到任意一个不撞墙、不撞身的格子
            if 0 <= nx < env.w and 0 <= ny < env.h and (nx, ny) not in env.snake:
                next_pos = (nx, ny)
                break
    
    # 转换动作
    if next_pos:
        action = get_action_from_coord(env, next_pos)
        return action if action is not None else 0 
    else:
        # 必死无疑，随机撞
        return random.randint(0, 2)

# ==========================================
# 4. 数据生成主循环
# ==========================================
def generate_data(n_samples=50000, min_score=5, data_file="expert_data.pkl"):
    
    # 路径修正：使用 data/ 目录
    SAVE_PATH = os.path.join("data", data_file)
    os.makedirs(os.path.dirname(SAVE_PATH), exist_ok=True)
    
    print(f"🎥 开始录制预训练数据 (BFS 专家模式)...")
    print(f"🎯 目标样本数: {n_samples}")
    print(f"🧹 过滤门槛: Score >= {min_score} (只保留高质量局)")
    
    # 初始化环境 (使用 Config 中的尺寸)
    env = SnakeEnv(render=False, w=Config.GRID_W, h=Config.GRID_H)
    
    buffer = []
    games_played = 0
    games_saved = 0
    total_score = 0
    
    while len(buffer) < n_samples:
        # 开启随机长蛇开局，增加长蛇样本
        state_image, state_features = env.reset(random_init=True) 
        
        episode_buffer = []
        
        while True:
            # 使用带噪音的 BFS 策略
            action = noisy_bfs_policy(env)
            
            next_image, next_features, reward, done = env.step(action)
            
            # **注意**: 这里保存的 reward 是 Env 原始 reward，不需要缩放
            episode_buffer.append((state_image, state_features, action, reward, next_image, next_features, done))
            state_image, state_features = next_image, next_features
            
            if done:
                score = env.score
                games_played += 1
                break
        
        # 过滤：只保留高分局
        if score >= min_score:
            buffer.extend(episode_buffer)
            games_saved += 1
            total_score += score
            
            # 打印进度 (每 1000 个样本打印一次，避免频繁 I/O)
            if len(buffer) % 1000 < 50 and len(buffer) > 0:
                avg = total_score / games_saved
                print(f"\rSamples: {len(buffer)}/{n_samples} | Saved Games: {games_saved} | Avg Score: {avg:.2f}", end="")

    print(f"\n✅ 录制完成！")
    print(f"💾 保存到 {SAVE_PATH} ...")
    with open(SAVE_PATH, "wb") as f:
        pickle.dump(buffer, f)
    
    print(f"📊 最终平均每局得分: {total_score / games_saved:.2f}")

if __name__ == "__main__":
    # 使用 Config 运行 (50000 样本, 过滤分数 >= 5)
    generate_data(n_samples=50000, min_score=5, data_file="expert_data.pkl")