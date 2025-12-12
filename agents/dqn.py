# agents/dqn.py
import numpy as np
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from collections import namedtuple, deque
import os 
import pickle 

# --- 导入配置和所有可能的 Policy Backbones ---
from config import Config
from agents.base_agent import BaseAgent
from models.cnn import CNN
from models.mlp import MLP 

# 使用 Config 中的 DQN 设备
device = torch.device(Config.DEVICE_DQN if Config.DEVICE_DQN == "cuda" and torch.cuda.is_available() else "cpu")
print(f"[Dueling DQN] Using device: {device}")


# ======================================================
#                     Replay Buffer (代码不变)
# ======================================================
Experience = namedtuple("Experience",
                        ["image", "features", "action", "reward",
                         "next_image", "next_features", "done"])

class ReplayBuffer:
    def __init__(self, buffer_size, batch_size, seed):
        self.memory = deque(maxlen=buffer_size)
        self.batch_size = Config.DQN_BATCH_SIZE 
        random.seed(seed)
    # ... (add, sample, len 方法不变) ...
    def add(self, *args):
        self.memory.append(Experience(*args))

    def sample(self):
        experiences = random.sample(self.memory, self.batch_size)

        images = torch.from_numpy(np.stack([e.image for e in experiences])).float().to(device)
        next_images = torch.from_numpy(np.stack([e.next_image for e in experiences])).float().to(device)

        features = torch.from_numpy(np.stack([e.features for e in experiences])).float().to(device)
        next_features = torch.from_numpy(np.stack([e.next_features for e in experiences])).float().to(device)

        actions = torch.LongTensor([e.action for e in experiences]).unsqueeze(1).to(device)
        rewards = torch.FloatTensor([e.reward for e in experiences]).unsqueeze(1).to(device)
        dones = torch.FloatTensor([e.done for e in experiences]).unsqueeze(1).to(device)

        return images, features, actions, rewards, next_images, next_features, dones

    def __len__(self):
        return len(self.memory)


# ======================================================
#             Dueling DQN Agent 实现 (继承 BaseAgent)
# ======================================================
class DuelingDQNAgent(BaseAgent):

    def __init__(self, image_shape, feature_size, action_size,
                 seed=0, n_step=3):

        # 1. 根据 config 选择 Policy Backbone
        if Config.POLICY_BACKBONE == "CNN":
            PolicyModel = CNN
        elif Config.POLICY_BACKBONE == "MLP":
            PolicyModel = MLP
        else:
            raise ValueError(f"未知 Policy Backbone: {Config.POLICY_BACKBONE}. 请在 config.py 中设置为 'CNN' 或 'MLP'.")

        # 2. 初始化核心参数
        self.PolicyModel = PolicyModel # 存储 PolicyModel 类定义
        self.action_size = action_size
        self.gamma = Config.DQN_GAMMA 
        self.tau = 1e-3
        self.n_step = n_step
        self.env_params = (image_shape, feature_size, action_size) 
        
        # 3. Networks: 使用选择的 PolicyModel
        self.q_local = self.PolicyModel(image_shape, feature_size, action_size).to(device)
        self.q_target = self.PolicyModel(image_shape, feature_size, action_size).to(device)
        
        self.optimizer = optim.Adam(self.q_local.parameters(), lr=Config.DQN_LR) 
        self.scheduler = optim.lr_scheduler.StepLR(self.optimizer, step_size=20000, gamma=0.5)

        # 4. Buffer & Logic
        self.memory = ReplayBuffer(int(2e5), Config.DQN_BATCH_SIZE, seed) 
        self.nstep_buffer = deque(maxlen=n_step)
        self.update_every = 8 
        self.t_step = 0

        self.eps = 1.0
        self.eps_min = 0.05
        self.eps_decay = 0.995


    # -------------------------------------------------------
    # 统一接口实现: ACT (保持不变)
    # -------------------------------------------------------
    def act(self, img: np.ndarray, feat: np.ndarray, training=True) -> int:
        img_t = torch.tensor(img).float().unsqueeze(0).to(device)
        feat_t = torch.tensor(feat).float().unsqueeze(0).to(device)

        self.q_local.eval()
        with torch.no_grad():
            q = self.q_local(img_t, feat_t)
        self.q_local.train()

        if training and random.random() < self.eps:
            return random.randint(0, self.action_size - 1)
        else:
            return torch.argmax(q).item()

    # -------------------------------------------------------
    # 统一接口实现: LOAD POLICY (保持不变)
    # -------------------------------------------------------
    def load_policy(self, path: str):
        if not os.path.exists(path):
            raise FileNotFoundError(f"策略文件未找到: {path}")

        ckpt = torch.load(path, map_location=device) 
        
        self.q_local.load_state_dict(ckpt["local"])
        self.q_target.load_state_dict(ckpt["target"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.eps = ckpt.get("eps", 0.05)
        print(f"✅ DuelingDQNAgent: 策略加载成功 from {path} (Backbone: {Config.POLICY_BACKBONE})")

    # -------------------------------------------------------
    # 统一接口实现: SAVE POLICY (保持不变)
    # -------------------------------------------------------
    def save_policy(self, path: str):
        torch.save({
            "local": self.q_local.state_dict(),
            "target": self.q_target.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "eps": self.eps
        }, path)
        print(f"💾 DuelingDQNAgent: 策略保存成功 to {path}")

    # -------------------------------------------------------
    # DQN 训练核心逻辑 (step, learn, load_memory_from_file, act_batch 保持不变)
    # -------------------------------------------------------
    def step(self, img, feat, action, reward, next_img, next_feat, done):
        self.nstep_buffer.append(
            (img, feat, action, reward, next_img, next_feat, done)
        )

        if len(self.nstep_buffer) < self.n_step:
            return

        R, n_img, n_feat, n_done = self._get_n_step()
        s_img, s_feat, s_a = self.nstep_buffer[0][0:3]
        self.memory.add(s_img, s_feat, s_a, R, n_img, n_feat, n_done)

        self.t_step = (self.t_step + 1) % self.update_every
        if self.t_step == 0 and len(self.memory) > self.memory.batch_size:
            batch = self.memory.sample()
            self.learn(batch)

    def _get_n_step(self):
        R = 0
        gamma = 1
        for (_, _, _, r, next_img, next_feat, done) in self.nstep_buffer:
            R += gamma * r
            gamma *= self.gamma
            if done:
                return R, next_img, next_feat, True
        last = self.nstep_buffer[-1]
        return R, last[4], last[5], last[6]

    def learn(self, batch):
        images, features, actions, rewards, next_images, next_features, dones = batch

        next_actions = self.q_local(next_images, next_features).argmax(1, keepdim=True)
        q_targets_next = self.q_target(next_images, next_features).gather(1, next_actions)

        q_targets = rewards + (self.gamma * q_targets_next * (1 - dones))
        q_expected = self.q_local(images, features).gather(1, actions)

        loss = F.mse_loss(q_expected, q_targets)

        self.optimizer.zero_grad()
        loss.backward()
        
        torch.nn.utils.clip_grad_norm_(self.q_local.parameters(), 10.0)
        
        self.optimizer.step()
        
        self.scheduler.step()

        for t, l in zip(self.q_target.parameters(), self.q_local.parameters()):
            t.data.copy_(self.tau * l.data + (1 - self.tau) * t.data)
            
    def load_memory_from_file(self, file_path):
        if not os.path.exists(file_path):
            print(f"⚠️ 警告：数据文件 {file_path} 不存在，跳过预填充。")
            return

        print(f"📥 正在加载离线数据: {file_path} ...")
        
        try:
            with open(file_path, "rb") as f:
                offline_data = pickle.load(f)
                
            count = 0
            for transition in offline_data:
                self.memory.add(*transition)
                count += 1
                
            print(f"✅ 成功注入 {count} 条经验！当前 Buffer 大小: {len(self.memory)}")
            
        except Exception as e:
            print(f"❌ 加载数据失败: {e}")

    def act_batch(self, imgs: np.ndarray, feats: np.ndarray, training=True) -> np.ndarray:
        img_t = torch.from_numpy(imgs).float().to(device)
        feat_t = torch.from_numpy(feats).float().to(device)

        self.q_local.eval()
        with torch.no_grad():
            q_values = self.q_local(img_t, feat_t)
        self.q_local.train()

        q_values = q_values.cpu().data.numpy()
        
        actions = []
        for i in range(len(q_values)):
            if training and random.random() < self.eps:
                actions.append(random.randint(0, self.action_size - 1))
            else:
                actions.append(np.argmax(q_values[i]))
                
        return np.array(actions)

# agents/dqn.py (修改 load_and_migrate_policy 函数)

# ... (在 DuelingDQNAgent 类定义内部修改)

    def load_and_migrate_policy(self, path: str):
        """
        从旧模型加载权重，只迁移尺寸匹配的层（例如：卷积层和部分共享层）。
        """
        if not os.path.exists(path):
            raise FileNotFoundError(f"迁移策略文件未找到: {path}")

        print(f"🔄 正在从 {path} 加载并迁移旧模型权重...")
        
        # 1. 加载旧的 state_dict
        old_ckpt = torch.load(path, map_location=device)
        old_state_dict = old_ckpt["local"]

        # 2. 获取当前（10x10）模型的 state_dict
        new_state_dict = self.q_local.state_dict()
        
        transfer_count = 0
        
        # 3. 遍历当前模型的键，并尝试从旧模型中复制匹配的参数
        for name, new_param in new_state_dict.items():
            if name in old_state_dict:
                old_param = old_state_dict[name]
                
                # 核心匹配逻辑：判断参数形状是否一致
                if new_param.shape == old_param.shape:
                    
                    # 排除 Dueling Head 的第一层 FC (它依赖于展平后的图像尺寸，不能迁移)
                    # Dueling Head: value_fc.weight 或 advantage_fc.weight
                    # 如果 Policy 是 CNN，展平后的尺寸会依赖于 H*W，这不能迁移。
                    # 只有当参数名是 'feature_fc' 或 'conv' 时才安全
                    
                    is_safe_to_migrate = False
                    
                    # 检查是否为 CNN/MLP 的安全层
                    if name.startswith('conv') or name.startswith('bn'):
                        # CNN 的卷积和 BN 层总是安全的
                        is_safe_to_migrate = True
                    elif name.startswith('feature_fc'):
                        # 特征处理层 (Lidar/Macro) 总是安全的
                        is_safe_to_migrate = True
                    elif name.startswith('fc') and name != 'fc1.weight' and name != 'fc1.bias':
                        # 如果是 MLP，且不是第一层，通常是安全的
                        is_safe_to_migrate = True
                    
                    
                    if is_safe_to_migrate:
                        new_state_dict[name].copy_(old_param)
                        transfer_count += 1
                        # print(f"  [Transferred] {name}: {old_param.shape}") # 调试用
                    # else:
                        # print(f"  [Skipped] {name} due to safety or size: {old_param.shape}") # 调试用
                # else:
                    # print(f"  [Skipped] {name}: Shape mismatch ({old_param.shape} -> {new_param.shape})") # 调试用
                    
            
        print(f"✅ 成功迁移 {transfer_count} 个参数层。")

        # 4. 将迁移后的 state_dict 注入模型
        self.q_local.load_state_dict(new_state_dict)
        self.q_target.load_state_dict(new_state_dict) 
        
        # 5. 重置优化器和 Epsilon
        self.eps = Config.DQN_FT_EPS_START
        # (优化器不需要重置，因为它只影响学习率，不影响权重本身)