"""
本文件实现了自定义的贪吃蛇游戏环境 `SnakeEnv`，继承自 `gymnasium.Env`。
该环境专为强化学习 (RL) 训练而设计，提供了标准化的接口 (reset, step, render)。

实现思路：
1.  **环境配置**：定义了网格大小 (20x20)、单元格大小 (20px)，以及动作空间和观察空间。
    *   **动作空间**：离散空间 (0:上, 1:下, 2:左, 3:右)。
    *   **观察空间**：3通道网格图像 (20x20x3)，通道分别表示蛇头、蛇身、食物。
2.  **游戏逻辑 (`step`)**：
    *   根据动作更新蛇头位置，并处理身体移动逻辑。
    *   **碰撞检测**：检查是否撞墙或撞到自己。
    *   **奖励机制**：吃到食物(+10)，撞墙/自撞(-10)，靠近食物(+1)，远离食物(-1)。
    *   **状态返回**：返回新的观察值、奖励、是否结束等信息。
3.  **状态观测 (`_get_observation`)**：
    *   生成 20x20x3 的特征图，使用 CNN 进行处理。
4.  **渲染 (`render`)**：
    *   使用 Pygame 绘制游戏画面，支持人类观看模式 ("human") 和 RGB 数组模式 ("rgb_array")。
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pygame
import random
import math

class SnakeEnv(gym.Env):
    metadata = {'render_modes': ['human', 'rgb_array'], 'render_fps': 15}

    def __init__(self, render_mode=None):
        super(SnakeEnv, self).__init__()
        self.grid_size = 20
        self.cell_size = 20
        self.window_size = self.grid_size * self.cell_size
        self.render_mode = render_mode
        self.window = None
        self.clock = None

        # 动作空间: 0: 上, 1: 下, 2: 左, 3: 右
        self.action_space = spaces.Discrete(4)

        # 改进的观察空间: 3通道的网格图像
        # Shape: (grid_size, grid_size, 3)
        # Channel 0: 蛇头 (1 表示蛇头, 0 表示无)
        # Channel 1: 蛇身 (1 表示蛇身, 0 表示无)
        # Channel 2: 食物 (1 表示食物, 0 表示无)
        self.observation_space = spaces.Box(
            low=0, high=255, shape=(self.grid_size, self.grid_size, 3), dtype=np.uint8
        )

        self.snake = []
        self.food = None
        self.direction = None
        self.score = 0
        self.steps = 0
        self.max_steps = 100 * self.grid_size * self.grid_size # 防止死循环
        self.prev_distance = 0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        # 初始化蛇
        self.snake = [(self.grid_size // 2, self.grid_size // 2),
                      (self.grid_size // 2 - 1, self.grid_size // 2),
                      (self.grid_size // 2 - 2, self.grid_size // 2)]
        self.direction = 3 # 初始向右移动
        self.score = 0
        self.steps = 0

        self._place_food()
        self.prev_distance = self._get_distance_to_food()

        observation = self._get_observation()
        info = {}

        if self.render_mode == "human":
            self._render_frame()

        return observation, info

    def step(self, action):
        # 0: 上, 1: 下, 2: 左, 3: 右

        # 防止 180 度掉头
        clock_wise = [0, 3, 1, 2] # 上 -> 右 -> 下 -> 左

        # 将动作映射到新方向
        # 当前逻辑假设动作是绝对方向
        # 但我们也可以让动作变成相对方向 (直行, 左转, 右转)
        # 为简单起见，我们保留绝对方向，但忽略无效的方向变更

        if action == 0 and self.direction != 1:
            self.direction = 0
        elif action == 1 and self.direction != 0:
            self.direction = 1
        elif action == 2 and self.direction != 3:
            self.direction = 2
        elif action == 3 and self.direction != 2:
            self.direction = 3

        # 移动蛇头
        head_x, head_y = self.snake[0]
        if self.direction == 0:
            head_y -= 1
        elif self.direction == 1:
            head_y += 1
        elif self.direction == 2:
            head_x -= 1
        elif self.direction == 3:
            head_x += 1

        new_head = (head_x, head_y)

        # 检查碰撞
        terminated = False
        reward = 0

        # 检查是否撞墙或撞到自己
        if (head_x < 0 or head_x >= self.grid_size or
            head_y < 0 or head_y >= self.grid_size or
            new_head in self.snake):
            terminated = True
            reward = -10
        else:
            self.snake.insert(0, new_head)

            # 距离奖励
            current_distance = self._get_distance_to_food()
            if current_distance < self.prev_distance:
                reward += 1  # 靠近食物奖励
            else:
                reward -= 1  # 远离食物惩罚
            self.prev_distance = current_distance

            if new_head == self.food:
                reward = 10
                self.score += 1
                self._place_food()
                self.prev_distance = self._get_distance_to_food()
            else:
                self.snake.pop()

        self.steps += 1
        truncated = False
        if self.steps >= self.max_steps:
            truncated = True

        observation = self._get_observation()
        info = {"score": self.score}

        if self.render_mode == "human":
            self._render_frame()

        return observation, reward, terminated, truncated, info

    def _place_food(self):
        while True:
            food = (random.randint(0, self.grid_size - 1),
                    random.randint(0, self.grid_size - 1))
            if food not in self.snake:
                self.food = food
                break

    def _get_distance_to_food(self):
        head = self.snake[0]
        return abs(head[0] - self.food[0]) + abs(head[1] - self.food[1]) # 曼哈顿距离

    def _get_observation(self):
        # 创建一个 (grid_size, grid_size, 3) 的零矩阵
        # dtype=np.uint8 (0-255)
        # 兼容 CnnPolicy (通常期望 HxWxC 或 CxHxW，Stable Baselines3 处理 channel-last)
        obs = np.zeros((self.grid_size, self.grid_size, 3), dtype=np.uint8)

        # Channel 0: 蛇头
        head = self.snake[0]
        # 注意: 矩阵索引通常是 [y, x] 而不是 [x, y]
        # 我们这里约定: x 是列, y 是行 -> obs[y, x]
        obs[head[1], head[0], 0] = 255

        # Channel 1: 蛇身 (包括蛇头，或者不包括？通常包括比较好，表示"障碍物")
        # 这里我们将整个蛇（包括头）都画在 Channel 1
        for pt in self.snake:
            obs[pt[1], pt[0], 1] = 255

        # Channel 2: 食物
        if self.food:
            obs[self.food[1], self.food[0], 2] = 255

        return obs

    def _is_collision(self, pt=None):
        if pt is None:
            pt = self.snake[0]
        return (pt[0] > self.grid_size - 1 or pt[0] < 0 or
                pt[1] > self.grid_size - 1 or pt[1] < 0 or
                pt in self.snake[1:]) # 撞到自己 (排除蛇头)

    def render(self):
        if self.render_mode == "rgb_array":
            return self._render_frame()

    def _render_frame(self):
        if self.window is None and self.render_mode == "human":
            pygame.init()
            pygame.display.init()
            self.window = pygame.display.set_mode((self.window_size, self.window_size))
            pygame.display.set_caption("Snake AI")

        if self.clock is None and self.render_mode == "human":
            self.clock = pygame.time.Clock()

        canvas = pygame.Surface((self.window_size, self.window_size))
        canvas.fill((0, 0, 0)) # 黑色背景

        # 绘制蛇
        for i, (x, y) in enumerate(self.snake):
            color = (0, 255, 0) # 绿色
            if i == 0:
                color = (0, 200, 0) # 蛇头用深绿色
            pygame.draw.rect(canvas, color, pygame.Rect(
                x * self.cell_size, y * self.cell_size, self.cell_size, self.cell_size
            ))

        # 绘制食物
        if self.food:
            pygame.draw.rect(canvas, (255, 0, 0), pygame.Rect(
                self.food[0] * self.cell_size, self.food[1] * self.cell_size, self.cell_size, self.cell_size
            ))

        if self.render_mode == "human":
            self.window.blit(canvas, canvas.get_rect())
            pygame.event.pump()
            pygame.display.update()
            self.clock.tick(self.metadata["render_fps"])
        else:
            return np.transpose(
                np.array(pygame.surfarray.pixels3d(canvas)), axes=(1, 0, 2)
            )

    def close(self):
        if self.window is not None:
            pygame.display.quit()
            pygame.quit()
