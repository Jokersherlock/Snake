# train.py (位于项目根目录)

import sys
import os
import multiprocessing as mp

# ==========================================
# ★★★ 核心修正：调整 Python Path 以启用简洁导入 ★★★
# 确保 Python 能够找到 'train' 文件夹下的模块
train_dir = os.path.join(os.path.dirname(__file__), 'train')
if train_dir not in sys.path:
    sys.path.insert(0, train_dir)

# --- 导入配置 ---
from config import Config

# --- 导入训练函数 (现在可以直接导入了) ---
try:
    from train_dqn import train_dqn
    from train_ga import train_ga
except ImportError as e:
    # 打印详细错误信息并退出
    print(f"❌ 错误：无法导入 train_dqn 或 train_ga。请检查 train 目录结构和文件命名。")
    print(f"原始错误信息: {e}")
    sys.exit(1)


# ==========================================
# 训练参数 (固定在调度器内部)
# ==========================================
DQN_EPISODES = 10000         
DQN_LOAD_PATH = None       
#DQN_LOAD_PATH = "checkpoints/best/dqn_best_6_6.pth"
#DQN_LOAD_PATH = "data/pretrained_model.pth"


def main_train_dispatcher():
    """
    调度并执行相应的训练函数。
    """
    trainer_key = Config.TEST_AGENT.upper()
    
    print("=" * 50)
    print(f"🚀 训练调度器启动 (Active Trainer: {trainer_key})")
    print(f"DQN 目标局数: {DQN_EPISODES}, 加载路径: {DQN_LOAD_PATH}")
    print("=" * 50)

    try:
        if trainer_key == "DQN":
            print("🧠 正在启动 DQN (深度 Q 网络) 训练...")
            
            # 直接调用函数并传递参数
            train_dqn(
                n_episodes=DQN_EPISODES, 
                load_path=DQN_LOAD_PATH
            ) 
            
        elif trainer_key == "GA":
            print("🧬 正在启动 GA (遗传算法) 训练...")
            
            # 确保多进程启动方式正确
            try:
                if sys.platform != 'win32':
                    mp.set_start_method('spawn', force=True) 
            except RuntimeError:
                pass 
                
            # GA 的 train_ga() 函数不接收参数
            train_ga()
            
        else:
            print(f"❌ 错误：config.TEST_AGENT 值 '{trainer_key}' 无效。")
            print("请在 config.py 中将其设置为 'DQN' 或 'GA' 以启动训练。")
            
    except Exception as e:
        print(f"❌ 训练过程中发生致命错误: {e}")
        
    print("\n✅ 训练调度完成。")


if __name__ == "__main__":
    main_train_dispatcher()