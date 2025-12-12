# config.py

class Config:

    # --- Agent/Test 配置 (新增) ---
    # 可选项: "DQN" (对应 DuelingDQNAgent), "GA" (对应 GAAgent)
    TEST_AGENT = "DQN"

    # --- Policy 选择配置 (新增) ---
    # 可选项: "CNN", "MLP"
    POLICY_BACKBONE = "CNN"  # 默认使用 CNN
    
    GA_BACKBONE = "MLP" # GA 还是倾向于 MLP，但 DQN/Test 脚本使用 POLICY_BACKBONE


    # --- 环境 ---
    GRID_W = 6
    GRID_H = 6
    FEATURE_DIM = 22 # 视距特征维度
    
    # --- DQN 参数 ---
    DQN_LR = 1e-4
    DQN_BATCH_SIZE = 256
    DQN_GAMMA = 0.99

    # Epsilon 策略 (在线训练)
    DQN_EPS_START = 0.5
    DQN_EPS_END = 0.0001
    DQN_EPS_DECAY = 0.999

    # 微调 (Fine-tuning) 模式的 Epsilon 策略
    DQN_FT_EPS_START = 0.3 
    DQN_FT_EPS_DECAY = 0.998

# 训练流程控制
    DQN_SAVE_INTERVAL = 100 # 多少局保存一次检查点
    
    # --- GA 参数 ---
    GA_POP_SIZE = 200
    GA_N_GENERATIONS = 3000
    GA_ELITE_SIZE = 20
    GA_MUTATION_RATE = 0.15
    GA_STEPS_LIMIT = 200
    
    # ★★★ 新增：变异/初始化方差 ★★★
    GA_INIT_VARIANCE = 1.0     # 初始随机权重范围 (1.0 适用于无 BN 的 MLP)
    GA_FINETUNE_RATE = 0.005   # 后期微调变异率 (用于突破瓶颈)
    
    # --- 硬件 ---
    DEVICE_DQN = "cuda"
    DEVICE_GA = "cpu"