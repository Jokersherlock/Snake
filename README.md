# 贪吃蛇 AI 训练项目

一个使用深度强化学习（DQN）和遗传算法（GA）训练贪吃蛇游戏 AI 的完整项目。支持多种神经网络架构（CNN/MLP），提供完整的训练、测试和预训练流程。

## 📋 目录

- [功能特性](#功能特性)
- [环境要求](#环境要求)
- [安装说明](#安装说明)
- [项目结构](#项目结构)
- [快速开始](#快速开始)
- [配置说明](#配置说明)
- [使用方法](#使用方法)
- [算法说明](#算法说明)
- [模型架构](#模型架构)
- [检查点与日志](#检查点与日志)

## ✨ 功能特性

- **多种算法支持**：
  - **DQN (Deep Q-Network)**：使用 Dueling DQN 架构，支持经验回放和 n-step 学习
  - **GA (Genetic Algorithm)**：使用遗传算法进行进化训练，支持多进程并行评估

- **灵活的模型架构**：
  - **CNN**：卷积神经网络，适合处理图像输入
  - **MLP**：多层感知机，轻量级网络结构

- **完整的训练流程**：
  - 在线训练（Online Training）
  - 离线预训练（Offline Pre-training）
  - 模型迁移（Model Migration）
  - 微调模式（Fine-tuning）

- **丰富的环境特性**：
  - 可配置的网格大小（默认 6x6）
  - 多模态观察空间（图像 + 特征向量）
  - 动态奖励机制和防循环机制
  - 可视化渲染支持

## 🎯 模型性能亮点

本项目提供的 **6x6 网格预训练模型**（`demo_pth/dqn_best_6_6.pth`）已经达到了接近最优的性能表现：

- **最优解表现**：在大部分情况下能够找到最优解，几乎完美地完成游戏
- **高级策略学习**：模型学会了**故意不吃最后一个食物来延迟死亡**的策略，这表明 AI 已经理解了游戏的长期目标，而不仅仅是短期的吃食物奖励
- **智能生存**：能够有效避免陷入死循环，展现出对游戏状态的深度理解

> 💡 **提示**：运行 `python test.py` 可以直观地观察这个模型的智能表现！

## 🔧 环境要求

- Python 3.10+
- PyTorch 1.8+
- NumPy
- Pygame（用于可视化）
- Matplotlib（用于绘图）

## 📦 安装说明

1. **克隆或下载项目**

```bash
cd snake
```

2. **安装依赖**

```bash
pip install torch numpy pygame matplotlib
```

3. **验证安装**

确保所有模块可以正常导入：

```bash
python -c "from config import Config; print('✅ 配置加载成功')"
```

## 📁 项目结构

```
snake/
├── agents/              # AI 代理实现
│   ├── base_agent.py    # 基础代理接口
│   ├── dqn.py          # DQN 算法实现
│   └── ga.py           # 遗传算法实现
├── envs/               # 游戏环境
│   └── snake_env.py    # 贪吃蛇环境实现
├── models/             # 神经网络模型
│   ├── cnn.py         # CNN 模型
│   ├── mlp.py         # MLP 模型
│   └── policy_interface.py  # 策略接口
├── train/              # 训练脚本
│   ├── train_dqn.py   # DQN 训练脚本
│   └── train_ga.py    # GA 训练脚本
├── utils/              # 工具函数
│   └── torch_utils.py # PyTorch 工具
├── checkpoints/        # 模型检查点
│   ├── dqn/           # DQN 检查点
│   └── ga/            # GA 检查点
├── data/              # 数据文件
│   ├── expert_data.pkl      # 专家数据
│   └── pretrained_model.pth # 预训练模型
├── demo_pth/          # 演示模型
├── config.py          # 全局配置
├── train.py           # 训练入口
├── test.py            # 测试脚本
├── pretrain.py        # 预训练脚本
└── generate_dataset.py # 数据集生成脚本
```

## 🚀 快速开始

### 1. 测试预训练模型

直接运行测试脚本查看 AI 表现：

```bash
python test.py
```

默认会加载 `demo_pth/dqn_best_6_6.pth` 模型进行测试。

### 2. 开始训练

使用默认配置开始训练：

```bash
python train.py
```

训练脚本会根据 `config.py` 中的 `TEST_AGENT` 配置自动选择 DQN 或 GA 算法。

## ⚙️ 配置说明

所有配置都在 `config.py` 文件中，主要配置项包括：

### 代理选择

```python
TEST_AGENT = "DQN"  # 可选: "DQN" 或 "GA"
POLICY_BACKBONE = "CNN"  # 可选: "CNN" 或 "MLP"
```

### 环境配置

```python
GRID_W = 6          # 网格宽度
GRID_H = 6          # 网格高度
FEATURE_DIM = 22    # 特征向量维度
```

### DQN 参数

```python
DQN_LR = 1e-4                    # 学习率
DQN_BATCH_SIZE = 256             # 批次大小
DQN_GAMMA = 0.99                 # 折扣因子
DQN_EPS_START = 0.5              # 初始探索率
DQN_EPS_END = 0.0001             # 最终探索率
DQN_EPS_DECAY = 0.999            # 探索率衰减
DQN_SAVE_INTERVAL = 100          # 检查点保存间隔
```

### GA 参数

```python
GA_POP_SIZE = 200                # 种群大小
GA_N_GENERATIONS = 3000          # 进化代数
GA_ELITE_SIZE = 20               # 精英数量
GA_MUTATION_RATE = 0.15          # 变异率
GA_STEPS_LIMIT = 200             # 每局最大步数
```

### 硬件配置

```python
DEVICE_DQN = "cuda"  # DQN 训练设备
DEVICE_GA = "cpu"    # GA 训练设备
```

## 📖 使用方法

### 训练 DQN

1. **修改配置**（`config.py`）：
   ```python
   TEST_AGENT = "DQN"
   POLICY_BACKBONE = "CNN"  # 或 "MLP"
   ```

2. **修改训练参数**（`train.py`）：
   ```python
   DQN_EPISODES = 10000
   DQN_LOAD_PATH = None  # 或指定预训练模型路径
   ```

3. **开始训练**：
   ```bash
   python train.py
   ```

### 训练 GA

1. **修改配置**（`config.py`）：
   ```python
   TEST_AGENT = "GA"
   GA_BACKBONE = "MLP"  # GA 通常使用 MLP
   ```

2. **开始训练**：
   ```bash
   python train.py
   ```

### 测试模型

1. **修改配置**（`config.py`）：
   ```python
   TEST_AGENT = "DQN"  # 或 "GA"
   ```

2. **修改测试路径**（`test.py`）：
   ```python
   DQN_PATH = "checkpoints/dqn/dqn_best.pth"
   GA_PATH = "checkpoints/ga/ga_best_genome.npy"
   ```

3. **运行测试**：
   ```bash
   python test.py
   ```

### 离线预训练

1. **生成专家数据**（如果还没有）：
   ```bash
   python generate_dataset.py
   ```

2. **运行预训练**：
   ```bash
   python pretrain.py
   ```

3. **使用预训练模型**：
   在 `train.py` 中设置：
   ```python
   DQN_LOAD_PATH = "data/pretrained_model.pth"
   ```

## 🧠 算法说明

### DQN (Deep Q-Network)

- **架构**：Dueling DQN，将 Q 值分解为状态值（Value）和优势（Advantage）
- **经验回放**：使用经验回放缓冲区存储和采样历史经验
- **n-step 学习**：使用 n-step 回报减少方差
- **目标网络**：使用目标网络稳定训练
- **探索策略**：ε-贪心策略，探索率随时间衰减

### GA (Genetic Algorithm)

- **编码**：将神经网络权重编码为基因（一维数组）
- **评估**：并行评估种群中每个个体的适应度
- **选择**：精英保留 + 轮盘赌选择
- **变异**：高斯噪声变异，支持自适应变异率
- **Warm Start**：支持从已有模型加载初始基因

## 🏗️ 模型架构

### CNN 模型

- **输入**：
  - 图像：`(3, H, W)` - 3 通道（食物、蛇头、蛇身）
  - 特征：`(22,)` - 特征向量（雷达、位置、方向等）
- **结构**：
  - 卷积层处理图像
  - 全连接层处理特征
  - 融合后输出 Q 值

### MLP 模型

- **输入**：展平的图像 + 特征向量
- **结构**：多层全连接网络
- **特点**：轻量级，训练速度快

## 💾 检查点与日志

### DQN 检查点

- **位置**：`checkpoints/dqn/`
- **格式**：`.pth` 文件
- **内容**：模型权重、优化器状态、探索率等
- **命名**：`checkpoint_ep_{episode}.pth`、`dqn_best.pth`

### GA 检查点

- **位置**：`checkpoints/ga/`
- **格式**：`.npy` 文件（NumPy 数组）
- **内容**：最佳基因（权重向量）
- **命名**：`ga_best_genome.npy`

### 日志文件

- **DQN 日志**：`checkpoints/dqn/dqn_log.txt`
- **GA 日志**：`checkpoints/ga/ga_log.txt`

## 📊 观察空间

### 图像观察

- **通道 0**：食物位置（1.0 表示食物，0.0 表示空白）
- **通道 1**：蛇头位置（1.0 表示蛇头）
- **通道 2**：蛇身位置（归一化的身体位置，值越大越靠近头部）

### 特征向量（22 维）

- **0-7**：8 方向雷达距离（归一化）
- **8-9**：食物相对位置（归一化）
- **10-13**：蛇头到边界的距离（4 个方向）
- **14-17**：当前方向（one-hot 编码）
- **18**：是否靠近食物（0/1）
- **19**：蛇长度（归一化）
- **20**：是否碰撞（0/1）
- **21**：可到达区域大小（FloodFill，归一化）

## 🎮 动作空间

- **动作 0**：直行
- **动作 1**：顺时针转向
- **动作 2**：逆时针转向

## 🏆 奖励机制

- **吃到食物**：`20 + 蛇长度 * 0.5`（鼓励长蛇）
- **碰撞/死亡**：`-20`
- **每步**：`-0.1`（鼓励快速吃食物）
- **距离奖励**：根据与食物的距离变化给予小奖励
- **防循环惩罚**：重复路径惩罚 `-0.5`

## 🔍 常见问题

### Q: 如何切换不同的网格大小？

A: 修改 `config.py` 中的 `GRID_W` 和 `GRID_H`，注意不同大小的模型不能直接迁移。

### Q: 训练时 GPU 内存不足怎么办？

A: 减小 `DQN_BATCH_SIZE` 或使用 CPU 训练（设置 `DEVICE_DQN = "cpu"`）。

### Q: GA 训练很慢怎么办？

A: GA 默认使用 CPU 多进程，可以通过修改 `NUM_CPUS` 调整进程数，或减少 `GA_POP_SIZE`。

### Q: 如何从旧模型迁移到新网格大小？

A: DQN Agent 提供了 `load_and_migrate_policy()` 方法，可以迁移匹配的层权重。

## 📝 许可证

本项目仅供学习和研究使用。

## 🤝 贡献

欢迎提交 Issue 和 Pull Request！

---

**祝训练愉快！** 🐍✨

