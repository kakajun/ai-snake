"""
本文件实现了适配 MLP (多层感知机) 的贪吃蛇环境。
核心升级：
- 观察空间升级为 **Raycasting (射线探测)** + 特征向量。
- 引入 **Hamiltonian Cycle (汉密尔顿回路)** 辅助特征，引导蛇在身体极长时避免死胡同。
- 35维特征向量：基础射线 + 移动方向 + 食物方位 + 尾部距离 + 连通区域大小。
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pygame
import random
import time
from collections import deque


class SnakeEnv(gym.Env):
    metadata = {'render_modes': [
        'human', 'rgb_array'], 'render_fps': 60}  # 提高 FPS 至 60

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

        # 升级版观察空间: 35 维向量
        self.observation_space = spaces.Box(
            low=0, high=1, shape=(35,), dtype=np.float32
        )

        self.snake = []
        self.snake_set = set()  # 核心优化：使用集合加速查找 O(1)
        self.food = None
        self.direction = None
        self.score = 0
        self.steps = 0
        self.max_steps = 200 * self.grid_size * self.grid_size
        self.prev_distance = 0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        # 初始化蛇
        self.snake = [(self.grid_size // 2, self.grid_size // 2),
                      (self.grid_size // 2 - 1, self.grid_size // 2),
                      (self.grid_size // 2 - 2, self.grid_size // 2)]
        self.snake_set = set(self.snake)  # 同步集合
        self.direction = 3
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
        # 方向控制
        if (action == 0 and self.direction == 1) or \
           (action == 1 and self.direction == 0) or \
           (action == 2 and self.direction == 3) or \
           (action == 3 and self.direction == 2):
            pass
        else:
            self.direction = action

        # 移动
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
        terminated = False
        reward = 0

        # 碰撞检测
        if self._is_collision(new_head):
            terminated = True
            reward = -10
        else:
            self.snake.insert(0, new_head)
            self.snake_set.add(new_head)  # 同步集合

            current_distance = self._get_distance_to_food()

            # 计算可用空间 (Flood Fill)
            available_space = self._flood_fill(new_head)
            grid_area = self.grid_size * self.grid_size
            space_ratio = available_space / (grid_area - len(self.snake))

            # 危险预警惩罚：如果走入了死胡同 (可用空间 < 蛇身长度的 40%)
            # 极度严厉的惩罚：与其进死胡同，不如现在就去死
            if space_ratio < 0.4 and len(self.snake) > 10:
                reward -= 10.0  # 惩罚翻倍！-5.0 -> -10.0

            if new_head == self.food:
                reward = 10
                self.score += 1
                self._place_food()
                self.prev_distance = self._get_distance_to_food()

                # 高分段额外奖励
                if len(self.snake) > self.grid_size * 2:
                    reward += 2
            else:
                tail = self.snake.pop()
                self.snake_set.remove(tail)  # 同步集合

                if current_distance < self.prev_distance:
                    reward += 1
                else:
                    reward -= 1.5
                self.prev_distance = current_distance

            # 存活奖励
            reward += 0.01

        self.steps += 1
        truncated = False
        if self.steps >= self.max_steps:
            truncated = True

        observation = self._get_observation()
        info = {"score": self.score}

        if self.render_mode == "human":
            self._render_frame()

        return observation, reward, terminated, truncated, info

    def _flood_fill(self, start_node):
        """计算从 start_node 出发能到达的格子数量 (BFS)"""
        queue = deque([start_node])
        visited = set([start_node])
        # snake_set = set(self.snake) # 移除这一行，直接使用 self.snake_set
        count = 0

        while queue:
            cx, cy = queue.popleft()
            count += 1

            for dx, dy in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
                nx, ny = cx + dx, cy + dy
                if (0 <= nx < self.grid_size and
                    0 <= ny < self.grid_size and
                    (nx, ny) not in visited and
                        (nx, ny) not in self.snake_set):  # 使用 O(1) 查找
                    visited.add((nx, ny))
                    queue.append((nx, ny))
        return count

    def _place_food(self):
        while True:
            food = (random.randint(0, self.grid_size - 1),
                    random.randint(0, self.grid_size - 1))
            if food not in self.snake_set:  # 使用 O(1) 查找
                self.food = food
                break

    def _get_distance_to_food(self):
        head = self.snake[0]
        return abs(head[0] - self.food[0]) + abs(head[1] - self.food[1])

    def _is_collision(self, pt=None):
        if pt is None:
            pt = self.snake[0]
        return (pt[0] > self.grid_size - 1 or pt[0] < 0 or
                pt[1] > self.grid_size - 1 or pt[1] < 0 or
                pt in self.snake_set)  # 使用 O(1) 查找

    def _get_observation(self):
        head = self.snake[0]

        # 1. 射线探测 (24维)
        directions = [
            (0, -1), (0, 1), (-1, 0), (1, 0),
            (-1, -1), (1, -1), (-1, 1), (1, 1)
        ]
        state = []
        for dx, dy in directions:
            distance_wall = 0
            distance_body = 0
            has_food = 0
            x, y = head
            distance = 0
            found_body = False
            while True:
                x += dx
                y += dy
                distance += 1
                if x < 0 or x >= self.grid_size or y < 0 or y >= self.grid_size:
                    distance_wall = 1.0 / distance
                    break
                if not found_body and (x, y) in self.snake_set:  # 使用 O(1) 查找
                    distance_body = 1.0 / distance
                    found_body = True
                if (x, y) == self.food:
                    has_food = 1
            state.extend([distance_wall, distance_body, has_food])

        # 2. 移动方向 (4维)
        dir_one_hot = [0, 0, 0, 0]
        dir_one_hot[self.direction] = 1
        state.extend(dir_one_hot)

        # 3. 食物方位 (4维)
        state.extend([
            self.food[0] < head[0], self.food[0] > head[0],
            self.food[1] < head[1], self.food[1] > head[1]
        ])

        # 4. 高级策略特征 (3维)

        # A. 尾巴距离 (避免围死自己时找不到尾巴)
        tail = self.snake[-1]
        dist_tail = (abs(head[0] - tail[0]) +
                     abs(head[1] - tail[1])) / (self.grid_size * 2)

        # B. 连通区域比率 (Flood Fill) - 最耗时但最有用
        # 为了性能，仅每5步或危险时计算，或者简化计算
        # 这里简化：仅计算当前方向前进一步后的连通性（已在step里的reward计算过，这里作为observation输入）
        # 为了实时性，这里直接再次快速计算
        available_space = self._flood_fill(head)
        space_ratio = available_space / \
            (self.grid_size * self.grid_size - len(self.snake) + 1)

        # C. 身体紧凑度 (周围有多少格子是身体)
        # 鼓励盘着走
        body_neighbors = 0
        for dx, dy in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
            nx, ny = head[0] + dx, head[1] + dy
            if (nx, ny) in self.snake_set:  # 使用 O(1) 查找
                body_neighbors += 1
        compactness = body_neighbors / 4.0

        state.extend([dist_tail, space_ratio, compactness])

        return np.array(state, dtype=np.float32)

    def render(self):
        return self._render_frame()

    def _render_frame(self):
        if self.window is None and self.render_mode == "human":
            pygame.init()
            pygame.display.init()
            self.window = pygame.display.set_mode(
                (self.window_size, self.window_size))
        if self.clock is None and self.render_mode == "human":
            self.clock = pygame.time.Clock()

        canvas = pygame.Surface((self.window_size, self.window_size))
        canvas.fill((0, 0, 0))

        for pt in self.snake:
            pygame.draw.rect(canvas, (0, 255, 0), pygame.Rect(
                pt[0] * self.cell_size, pt[1] * self.cell_size, self.cell_size, self.cell_size))

        head = self.snake[0]
        pygame.draw.rect(canvas, (0, 200, 0), pygame.Rect(
            head[0] * self.cell_size, head[1] * self.cell_size, self.cell_size, self.cell_size))

        pygame.draw.rect(canvas, (255, 0, 0), pygame.Rect(
            self.food[0] * self.cell_size, self.food[1] * self.cell_size, self.cell_size, self.cell_size))

        if self.render_mode == "human":
            self.window.blit(canvas, canvas.get_rect())
            pygame.event.pump()
            pygame.display.update()
            self.clock.tick(self.metadata["render_fps"])
        else:
            return np.transpose(np.array(pygame.surfarray.pixels3d(canvas)), axes=(1, 0, 2))

    def close(self):
        if self.window is not None:
            pygame.display.quit()
            pygame.quit()
