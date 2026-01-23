"""
本文件实现了适配 MLP (多层感知机) 的贪吃蛇环境。
核心区别：
- 观察空间不是图像，而是人工提取的 11 维特征向量。
- 这种状态表示极大地简化了输入，使得模型可以在 CPU 上极速训练。
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pygame
import random
import time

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

        # MLP 观察空间: 11 维向量
        # [危险直行, 危险右转, 危险左转,
        #  方向左, 方向右, 方向上, 方向下,
        #  食物左, 食物右, 食物上, 食物下]
        self.observation_space = spaces.Box(
            low=0, high=1, shape=(11,), dtype=np.int8
        )

        self.snake = []
        self.food = None
        self.direction = None
        self.score = 0
        self.steps = 0
        self.max_steps = 100 * self.grid_size * self.grid_size
        self.prev_distance = 0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        # 初始化蛇 (长度3)
        self.snake = [(self.grid_size // 2, self.grid_size // 2),
                      (self.grid_size // 2 - 1, self.grid_size // 2),
                      (self.grid_size // 2 - 2, self.grid_size // 2)]
        self.direction = 3 # 初始向右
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

        # 简单的方向转换逻辑
        # 如果新方向与当前方向相反，则保持不变 (不能直接掉头)
        if (action == 0 and self.direction == 1) or \
           (action == 1 and self.direction == 0) or \
           (action == 2 and self.direction == 3) or \
           (action == 3 and self.direction == 2):
            pass # 保持原方向
        else:
            self.direction = action

        # 移动蛇头
        head_x, head_y = self.snake[0]
        if self.direction == 0: head_y -= 1
        elif self.direction == 1: head_y += 1
        elif self.direction == 2: head_x -= 1
        elif self.direction == 3: head_x += 1

        new_head = (head_x, head_y)

        terminated = False
        reward = 0

        # 碰撞检测
        if self._is_collision(new_head):
            terminated = True
            reward = -10
        else:
            self.snake.insert(0, new_head)

            # 奖励机制
            current_distance = self._get_distance_to_food()

            if new_head == self.food:
                reward = 10
                self.score += 1
                self._place_food()
                self.prev_distance = self._get_distance_to_food()
            else:
                self.snake.pop()
                # 距离奖励 (引导性)
                if current_distance < self.prev_distance:
                    reward += 1
                else:
                    reward -= 1
                self.prev_distance = current_distance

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
        return abs(head[0] - self.food[0]) + abs(head[1] - self.food[1])

    def _is_collision(self, pt=None):
        if pt is None:
            pt = self.snake[0]
        # 撞墙 或 撞自己(不含尾巴，因为移动后尾巴会收缩，除非吃到食物)
        # 这里简化处理：撞到当前身体即算撞
        return (pt[0] > self.grid_size - 1 or pt[0] < 0 or
                pt[1] > self.grid_size - 1 or pt[1] < 0 or
                pt in self.snake)

    def _get_observation(self):
        head = self.snake[0]

        # 定义四个方向的相对点
        point_l = (head[0] - 1, head[1])
        point_r = (head[0] + 1, head[1])
        point_u = (head[0], head[1] - 1)
        point_d = (head[0], head[1] + 1)

        dir_l = self.direction == 2
        dir_r = self.direction == 3
        dir_u = self.direction == 0
        dir_d = self.direction == 1

        state = [
            # 1. 危险探测 (直线、右转、左转)
            # 直行有危险
            (dir_r and self._is_collision(point_r)) or
            (dir_l and self._is_collision(point_l)) or
            (dir_u and self._is_collision(point_u)) or
            (dir_d and self._is_collision(point_d)),

            # 右转有危险
            (dir_u and self._is_collision(point_r)) or
            (dir_d and self._is_collision(point_l)) or
            (dir_l and self._is_collision(point_u)) or
            (dir_r and self._is_collision(point_d)),

            # 左转有危险
            (dir_d and self._is_collision(point_r)) or
            (dir_u and self._is_collision(point_l)) or
            (dir_r and self._is_collision(point_u)) or
            (dir_l and self._is_collision(point_d)),

            # 2. 当前移动方向
            dir_l,
            dir_r,
            dir_u,
            dir_d,

            # 3. 食物方位
            self.food[0] < head[0],  # 食物在左
            self.food[0] > head[0],  # 食物在右
            self.food[1] < head[1],  # 食物在上
            self.food[1] > head[1]   # 食物在下
        ]

        return np.array(state, dtype=np.int8)

    def render(self):
        return self._render_frame()

    def _render_frame(self):
        if self.window is None and self.render_mode == "human":
            pygame.init()
            pygame.display.init()
            self.window = pygame.display.set_mode((self.window_size, self.window_size))
        if self.clock is None and self.render_mode == "human":
            self.clock = pygame.time.Clock()

        canvas = pygame.Surface((self.window_size, self.window_size))
        canvas.fill((0, 0, 0)) # 背景黑

        # 画蛇
        for pt in self.snake:
            pygame.draw.rect(
                canvas,
                (0, 255, 0), # 蛇身绿
                pygame.Rect(
                    pt[0] * self.cell_size,
                    pt[1] * self.cell_size,
                    self.cell_size,
                    self.cell_size,
                ),
            )

        # 画头 (深绿)
        head = self.snake[0]
        pygame.draw.rect(
            canvas,
            (0, 200, 0),
            pygame.Rect(
                head[0] * self.cell_size,
                head[1] * self.cell_size,
                self.cell_size,
                self.cell_size,
            ),
        )

        # 画食物 (红)
        pygame.draw.rect(
            canvas,
            (255, 0, 0),
            pygame.Rect(
                self.food[0] * self.cell_size,
                self.food[1] * self.cell_size,
                self.cell_size,
                self.cell_size,
            ),
        )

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

if __name__ == "__main__":
    env = SnakeEnv(render_mode="human")
    obs, info = env.reset()
    print("Environment reset. Observation:", obs)

    for _ in range(50):
        action = env.action_space.sample()  # Random action
        obs, reward, terminated, truncated, info = env.step(action)
        env.render()
        time.sleep(0.1)

        if terminated or truncated:
            print("Episode finished")
            obs, info = env.reset()

    env.close()
    print("Test finished")
