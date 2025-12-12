# agents/ga.py

import numpy as np
import torch
import random
import time
import multiprocessing as mp
import os
import sys 

# --- 导入配置和所有可能的 Policy Backbones ---
from config import Config
from envs.snake_env import SnakeEnv
from agents.base_agent import BaseAgent 
from utils.torch_utils import set_model_params, get_model_params

# 导入所有 Policy 类，集中管理
from models.cnn import CNN
from models.mlp import MLP

# 使用 Config 中的 GA 设备
device = torch.device(Config.DEVICE_GA if Config.DEVICE_GA == "cuda" and torch.cuda.is_available() else "cpu")
NUM_CPUS = mp.cpu_count()

# ==========================================
# 辅助函数：选择 Policy 类 (保持不变)
# ==========================================
def _select_policy_class(name: str):
    """根据字符串名称返回 Policy 类"""
    if name == "CNN":
        return CNN
    elif name == "MLP":
        return MLP
    else:
        raise ValueError(f"未知 Policy Backbone: {name}. 请在 config.py 中设置为 'CNN' 或 'MLP'.")


# 用于多进程评估的全局变量
_GLOBAL_ENV = None 
_GLOBAL_MODEL = None
_GLOBAL_POLICY_CLASS = None # 存储 Policy 类定义

# ==========================================
# 核心评估函数 (在子进程中运行)
# ==========================================
def evaluate_genome(genome):
    global _GLOBAL_ENV, _GLOBAL_MODEL, _GLOBAL_POLICY_CLASS
    
    # 1. 延迟初始化
    if _GLOBAL_ENV is None:
        try:
            _GLOBAL_POLICY_CLASS = _select_policy_class(Config.GA_BACKBONE)
        except ValueError as e:
            print(f"🔴 子进程 Policy 配置错误: {e}", file=sys.stderr)
            return -9999.0, 0 
            
        _GLOBAL_ENV = SnakeEnv(render=False, w=Config.GRID_W, h=Config.GRID_H)
        input_shape = (3, Config.GRID_H, Config.GRID_W)
        feat_dim = Config.FEATURE_DIM
        action_size = 3
        
        _GLOBAL_MODEL = _GLOBAL_POLICY_CLASS(input_shape, feat_dim, action_size).to(device)
        _GLOBAL_MODEL.eval() 

    # 2. 注入基因
    set_model_params(_GLOBAL_MODEL, genome)
    
    # 3. 运行游戏
    # 70 行：正确获取状态
    state_img, state_feat = _GLOBAL_ENV.reset(random_init=False) 
    
    fitness = 0.0
    steps = 0
    time_to_live = 50 
    
    while steps < Config.GA_STEPS_LIMIT and time_to_live > 0:
        with torch.no_grad():
            img_t = torch.tensor(state_img).float().unsqueeze(0).to(device)
            # ★ 修正 77 行：使用 state_feat
            feat_t = torch.tensor(state_feat).float().unsqueeze(0).to(device) 
            q_values = _GLOBAL_MODEL(img_t, feat_t)
            action = torch.argmax(q_values).item()
            
        next_img, next_feat, reward, done = _GLOBAL_ENV.step(action)
        
        # --- 核心 Fitness 逻辑 ---
        fitness += 1.0 
        
        if reward > 1: 
            fitness += 100.0
            time_to_live += 50
            if time_to_live > 200: time_to_live = 200
        
        time_to_live -= 1
        
        if done:
            break
            
        # 83 行：正确更新状态
        state_img, state_feat = next_img, next_feat 
        steps += 1
        
    return fitness, _GLOBAL_ENV.score

# ==========================================
# GA Agent 实现 (其余部分保持不变)
# ==========================================
class GAAgent(BaseAgent):
    
    def __init__(self, image_shape, feature_size, action_size, initial_genome_path=None):
        # 1. 核心修正：在主进程中选择 Policy Model 类
        self.PolicyModel = _select_policy_class(Config.GA_BACKBONE)
             
        # 2. 记录参数
        self.env_params = (image_shape, feature_size, action_size)
        
        # 3. 初始化模型参数信息
        temp_model = self.PolicyModel(*self.env_params).to(device)
        self.param_count = len(get_model_params(temp_model))
        del temp_model

        # 4. 初始化种群
        self.population = np.random.randn(Config.GA_POP_SIZE, self.param_count).astype(np.float32) * Config.GA_INIT_VARIANCE

        # B. 【Warm Start】加载初始基因
        if initial_genome_path and os.path.exists(initial_genome_path):
            try:
                warm_start_genome = np.load(initial_genome_path)
                self.population[0] = warm_start_genome
                print(f"✅ GAAgent: 已从 {initial_genome_path} 加载初始基因 ({self.param_count} 参数) 进行 Warm Start。")
                
            except Exception as e:
                print(f"❌ GAAgent: 加载初始基因失败 ({e})，将使用随机初始化。")
        
        self.best_genome = None
        self.model = None 

        self.best_overall_score = 0
        self.log_file = os.path.join("checkpoints", "ga", "ga_log.txt")


    # --- 统一接口实现 ---
    
    def act(self, state_image: np.ndarray, state_features: np.ndarray, training=False) -> int:
        """核心预测方法，用于测试脚本调用"""
        if self.model is None:
             raise ValueError("Agent 尚未加载策略 (model is None). 请先调用 load_policy。")
             
        img_t = torch.tensor(state_image).float().unsqueeze(0).to(device)
        feat_t = torch.tensor(state_features).float().unsqueeze(0).to(device)

        self.model.eval()
        with torch.no_grad():
            q_values = self.model(img_t, feat_t)
            
        return torch.argmax(q_values).item()

    def load_policy(self, path: str):
        """加载最佳基因到模型实例"""
        self.best_genome = np.load(path)
        
        self.model = self.PolicyModel(*self.env_params).to(device) 
        set_model_params(self.model, self.best_genome)
        print(f"✅ GAAgent: 策略加载成功 from {path} (Backbone: {Config.GA_BACKBONE})")

    def save_policy(self, path: str):
        """保存当前最佳基因 (用于训练循环)"""
        if self.best_genome is not None:
             np.save(path, self.best_genome)
             print(f"💾 GAAgent: 策略保存成功 to {path}")
        else:
            print("⚠️ 警告: 无法保存，best_genome 为空。")
            
    # --- 训练核心逻辑 (run_evolution) ---
    
    def run_evolution(self):
        print(f"🧬 启动 GA ({Config.GA_BACKBONE}) | 种群: {Config.GA_POP_SIZE} | 核心: {NUM_CPUS}")
        
        pool = mp.Pool(processes=NUM_CPUS)
        
        os.makedirs(os.path.dirname(self.log_file), exist_ok=True)
        
        for gen in range(1, Config.GA_N_GENERATIONS + 1):
            start_time = time.time()
            
            # A. 并行评估
            results = pool.map(evaluate_genome, self.population)
            
            # 1. 提取结果
            fitnesses = np.array([r[0] for r in results])
            food_counts = [r[1] for r in results]
            
            # 检查是否有致命错误
            if (fitnesses < -9998.0).all():
                 print("🔴 严重错误: 所有进程评估失败，退出训练。")
                 break
                
            # B. 统计
            max_idx = np.argmax(fitnesses) 
            best_fitness = fitnesses[max_idx]
            best_food = food_counts[max_idx]
            
            valid_food_counts = np.array(food_counts)[fitnesses > -9998.0]
            if len(valid_food_counts) > 0:
                 avg_food = np.mean(valid_food_counts)
            else:
                 avg_food = 0.0
            
            # C. 检查新纪录并更新 self.best_genome
            save_path = os.path.join("checkpoints", "ga", "ga_best_genome.npy")
            
            # ★★★ 修正点：新增新纪录打印 ★★★
            is_new_record = best_food > self.best_overall_score
            
            if is_new_record:
                self.best_overall_score = best_food
                self.best_genome = self.population[max_idx]
                self.save_policy(save_path)
                # 打印新纪录信息
                print(f"💾 新纪录! Saved ga_best_genome.npy (Food: {best_food})")

            # D. 选择与进化 (保持不变)
            sorted_indices = np.argsort(fitnesses)[::-1]
            next_generation = np.empty((Config.GA_POP_SIZE, self.param_count), dtype=np.float32)
            
            # 1. 精英保留
            for i in range(Config.GA_ELITE_SIZE):
                winner_idx = sorted_indices[i]
                next_generation[i] = self.population[winner_idx]
                
            # 2. 变异繁殖
            top_k_indices = sorted_indices[:int(Config.GA_POP_SIZE * 0.4)]
            
            mutation_rate = Config.GA_MUTATION_RATE
            if gen > 1000 and best_food > 15: 
                mutation_rate = Config.GA_FINETUNE_RATE 

            for i in range(Config.GA_ELITE_SIZE, Config.GA_POP_SIZE):
                parent_idx = random.choice(top_k_indices)
                parent = self.population[parent_idx]
                noise = np.random.randn(self.param_count).astype(np.float32) * mutation_rate
                next_generation[i] = parent + noise
                
            self.population = next_generation
            
            # E. 打印日志 (将日志打印放在最后，不被新纪录打印打断)
            log_message = (
                f"Gen {gen} | Fitness: {best_fitness:.1f} | "
                f"Best Food: {best_food} | Avg Food: {avg_food:.2f} | "
                f"Time: {time.time()-start_time:.2f}s | Mut Rate: {mutation_rate}"
            )
            
            # 如果不是新纪录，正常打印日志
            if not is_new_record:
                print(log_message)
            
            with open(self.log_file, "a") as f:
                f.write(log_message + "\n")


        pool.close()
        pool.join()