# envs/snake_env.py
import pygame
import random
import numpy as np
from collections import deque, namedtuple
import sys

# --- 导入配置 ---
# 确保 config.py 中有 GRID_W, GRID_H, FEATURE_DIM 等配置
from config import Config 

# 从 Config 中获取尺寸
GRID_W = Config.GRID_W
GRID_H = Config.GRID_H

# -----------------------------------------------------
# Pygame Setup
# -----------------------------------------------------
CELL_SIZE = 40 
SCREEN_WIDTH = GRID_W * CELL_SIZE
SCREEN_HEIGHT = GRID_H * CELL_SIZE
FPS = 60

Direction = namedtuple("Direction", ["UP", "DOWN", "LEFT", "RIGHT"])
DIRECTIONS = Direction(0, 1, 2, 3)


class SnakeEnv:
    def __init__(self, render=False, w=GRID_W, h=GRID_H):
        self.render = render
        # 使用传入的参数 (默认来自 Config)
        self.w = w
        self.h = h
        
        # 确保特征维度与 Config 中的定义一致
        if Config.FEATURE_DIM != 22:
             print(f"⚠️ 警告: 环境特征维度 (22) 与 Config.FEATURE_DIM ({Config.FEATURE_DIM}) 不匹配！")
             
        self.feature_vector_size = Config.FEATURE_DIM

        if render:
            pygame.init()
            # 屏幕尺寸适配 Config
            self.screen = pygame.display.set_mode((self.w * CELL_SIZE, self.h * CELL_SIZE))
            pygame.display.set_caption(f"Snake AI ({self.w}x{self.h})")
            self.clock = pygame.time.Clock()

        self.reset()

    # ======================================================
    # RESET
    # ======================================================
    def reset(self, random_init=True):
        self.direction = DIRECTIONS.RIGHT
        
        # ★ 适配 Config 的随机初始化逻辑
        if random_init and random.random() < 0.7: 
            # 随机长度的上限适配地图大小
            max_start_len = min(15, self.w * self.h // 3)
            start_len = random.randint(4, max_start_len) 
            self.snake = self._generate_long_snake(start_len)
        else:
            # 统一开局 (长度3)
            mid_x = self.w // 2
            mid_y = self.h // 2
            self.snake = [(mid_x - 1, mid_y), (mid_x - 2, mid_y), (mid_x - 3, mid_y)]
        
        self.score = 0
        self.food = self._place_food()

        self.steps_since_eat = 0
        self.frame_iteration = 0

        self.recent_heads = deque(maxlen=self.w * self.h) # 历史容量适应地图大小
        self.recent_heads.append(self.snake[-1])

        return self._get_observation_image(), self._get_observation_features()

    # ======================================================
    # HELPER: Generate Long Snake (逻辑不变)
    # ======================================================
    def _generate_long_snake(self, target_length):
        best_snake = None
        for _ in range(10):
            start_x = random.randint(1, self.w - 2)
            start_y = random.randint(1, self.h - 2)
            body = [(start_x, start_y)]
            for _ in range(target_length - 1):
                valid_moves = []
                for dx, dy in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
                    nx, ny = body[-1][0] + dx, body[-1][1]
                    if 0 <= nx < self.w and 0 <= ny < self.h and (nx, ny) not in body:
                        valid_moves.append((nx, ny))
                if not valid_moves: break
                body.append(random.choice(valid_moves))
            
            if best_snake is None or len(body) > len(best_snake):
                best_snake = body
            if len(best_snake) >= target_length: break
        
        # 失败保护，返回长度3的基础蛇
        if len(best_snake) < 3:
             mid_x = self.w // 2
             mid_y = self.h // 2
             return [(mid_x - 1, mid_y), (mid_x - 2, mid_y), (mid_x - 3, mid_y)]
        
        # 修正方向
        head, neck = best_snake[-1], best_snake[-2]
        dx, dy = head[0] - neck[0], head[1] - neck[1]
        if dx == 1: self.direction = DIRECTIONS.RIGHT
        elif dx == -1: self.direction = DIRECTIONS.LEFT
        elif dy == 1: self.direction = DIRECTIONS.DOWN
        elif dy == -1: self.direction = DIRECTIONS.UP
        return best_snake

    # ======================================================
    # PLACE FOOD (逻辑不变)
    # ======================================================
    def _place_food(self):
        attempts = 0
        while attempts < 100:
            pos = (random.randint(0, self.w - 1), random.randint(0, self.h - 1))
            if pos not in self.snake:
                return pos
            attempts += 1
        
        for x in range(self.w):
            for y in range(self.h):
                if (x,y) not in self.snake:
                    return (x,y)
        return (-1, -1) 

    # ======================================================
    # OBS: 3-Channel Image (逻辑不变)
    # ======================================================
    def _get_observation_image(self):
        img = np.zeros((3, self.h, self.w), dtype=np.float32)
        fx, fy = self.food
        img[0, fy, fx] = 1.0
        
        hx, hy = self.snake[-1]
        img[1, hy, hx] = 1.0
        
        current_len = len(self.snake)
        for i, (x, y) in enumerate(self.snake[:-1]):
            img[2, y, x] = (i + 1) / current_len
        return img

    # ======================================================
    # OBS: Features (Lidar + Macro) (逻辑不变)
    # ======================================================
    def _get_observation_features(self):
        head_x, head_y = self.snake[-1]
        food_x, food_y = self.food
        
        # --- 1. 8方向雷达 (Lidar) ---
        lidar_readings = []
        directions = [(0, -1), (1, -1), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1)]
        
        for dx, dy in directions:
            distance = 0
            # 视野长度适应地图大小
            for i in range(1, self.w + self.h): 
                nx, ny = head_x + dx * i, head_y + dy * i
                if not (0 <= nx < self.w and 0 <= ny < self.h) or (nx, ny) in self.snake[:-1]:
                    distance = i
                    break
                distance = i 
            lidar_readings.append(distance / max(self.w, self.h))
            
        # --- 2. 原有特征 (共 14 维) ---
        feats = []
        feats.extend(lidar_readings) # +8 dims
        
        feats.append((food_x - head_x) / self.w)
        feats.append((food_y - head_y) / self.h)
        
        feats.append(head_x / (self.w - 1))
        feats.append((self.w - 1 - head_x) / (self.w - 1))
        feats.append(head_y / (self.h - 1))
        feats.append((self.h - 1 - head_y) / (self.h - 1))
        
        onehot = [0, 0, 0, 0]
        onehot[self.direction] = 1
        feats.extend(onehot)
        
        nx, ny = self._next_head_pos()
        old_d = abs(food_x - head_x) + abs(food_y - head_y)
        new_d = abs(food_x - nx) + abs(food_y - ny)
        feats.append(1.0 if new_d < old_d else 0.0)
        
        feats.append(len(self.snake) / (self.w * self.h)) # 长度归一化
        feats.append(int(self._is_collision((nx, ny))))
        
        # FloodFill Area
        feats.append(self._floodfill_area((head_x, head_y)) / (self.w * self.h))
        
        return np.array(feats, dtype=np.float32)

    # ======================================================
    # UTILS (逻辑不变)
    # ======================================================
    def _next_head_pos(self):
        x, y = self.snake[-1]
        if self.direction == DIRECTIONS.RIGHT: x += 1
        elif self.direction == DIRECTIONS.LEFT: x -= 1
        elif self.direction == DIRECTIONS.DOWN: y += 1
        elif self.direction == DIRECTIONS.UP: y -= 1
        return x, y

    def _floodfill_area(self, start):
        visited = set()
        q = deque([start])
        while q:
            x, y = q.popleft()
            if (x, y) in visited: continue
            visited.add((x, y))
            for dx, dy in [(1,0),(-1,0),(0,1),(0,-1)]:
                nx, ny = x + dx, y + dy
                if 0 <= nx < self.w and 0 <= ny < self.h and (nx, ny) not in self.snake[:-1]:
                    if (nx, ny) not in visited:
                        q.append((nx, ny))
        return len(visited)

    def _is_collision(self, p):
        x, y = p
        return x < 0 or x >= self.w or y < 0 or y >= self.h or p in self.snake[:-1]

    # ======================================================
    # REWARD FUNCTION (Dynamic Anti-Looping) (逻辑不变)
    # ======================================================
    def _calculate_reward(self, old_head, new_head, action, food_eaten, done):
        if done: return -20 
        
        if food_eaten:
            # 改进：奖励根据蛇长动态增加，鼓励生存
            return 20 + len(self.snake) * 0.5 

        reward = -0.1 

        # 距离引导
        fx, fy = self.food
        ox, oy = old_head
        nx, ny = new_head
        reward += (abs(ox - fx) + abs(oy - fy) - abs(nx - fx) - abs(ny - fy)) * 0.05 

        # 动态无聊惩罚
        dynamic_limit = int(len(self.snake) + 5)
        if dynamic_limit > 20: dynamic_limit = 20 # 封顶 20 步
        
        recent_path = list(self.recent_heads)[-dynamic_limit:]
        
        if new_head in recent_path:
            reward -= 0.5 # 惩罚重复路径

        return reward

    # ======================================================
    # STEP (逻辑不变)
    # ======================================================
    def step(self, action):
        self.frame_iteration += 1
        self.steps_since_eat += 1
        old_head = self.snake[-1]

        # 动作转向逻辑
        cw = [DIRECTIONS.RIGHT, DIRECTIONS.DOWN, DIRECTIONS.LEFT, DIRECTIONS.UP]
        idx = cw.index(self.direction)
        if action == 1: self.direction = cw[(idx + 1) % 4]
        elif action == 2: self.direction = cw[(idx - 1) % 4]

        new_head = self._next_head_pos()

        # 饥饿致死逻辑
        max_no_eat = 30 + len(self.snake) * 2
        if max_no_eat > 100: max_no_eat = 100

        if self._is_collision(new_head) or self.steps_since_eat > max_no_eat:
            return self._get_observation_image(), self._get_observation_features(), -20, True
        
        self.snake.append(new_head)
        # 自撞保护 (虽然 _is_collision 已经包含了，但这里做双重检查)
        if len(self.snake) != len(set(self.snake)):
             return self._get_observation_image(), self._get_observation_features(), -20, True

        food_eaten = new_head == self.food
        if food_eaten:
            self.score += 1
            self.food = self._place_food()
            self.steps_since_eat = 0
            self.recent_heads.clear() 
        else:
            self.snake.pop(0)

        reward = self._calculate_reward(old_head, new_head, action, food_eaten, False)
        self.recent_heads.append(new_head)

        if self.render: self._render()

        return self._get_observation_image(), self._get_observation_features(), reward, False

    def _render(self):
        # ... (渲染逻辑不变) ...
        self.screen.fill((20, 20, 20))
        for x, y in self.snake:
            pygame.draw.rect(self.screen, (0, 255, 0), (x * CELL_SIZE, y * CELL_SIZE, CELL_SIZE, CELL_SIZE))
        fx, fy = self.food
        pygame.draw.rect(self.screen, (255, 0, 0), (fx * CELL_SIZE, fy * CELL_SIZE, CELL_SIZE, CELL_SIZE))
        pygame.display.flip()
        self.clock.tick(120)

    def close(self):
        if self.render: pygame.quit()