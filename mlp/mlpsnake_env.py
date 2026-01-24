"""
本文件实现了适配 MLP (多层感知机) 的贪吃蛇环境。
核心升级：
- 观察空间升级为 **Raycasting (射线探测)** + 特征向量。
- 引入 **Hamiltonian Cycle (汉密尔顿回路)** 辅助特征，引导蛇在身体极长时避免死胡同。
- 35维特征向量：基础射线 + 移动方向 + 食物方位 + 尾部距离 + 连通区域大小。
"""

from collections import deque
import time
import random
import pygame
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import warnings

# 忽略 pkg_resources 废弃警告 (来自 pygame)
warnings.filterwarnings("ignore", category=UserWarning,
                        module="pygame.pkgdata")


class SnakeEnv(gym.Env):
    metadata = {'render_modes': [
        'human', 'rgb_array'], 'render_fps': 60}  # 提高 FPS 至 60

    def __init__(self, render_mode=None, start_length=3):
        super(SnakeEnv, self).__init__()
        self.grid_size = 20
        self.cell_size = 20
        self.window_size = self.grid_size * self.cell_size
        self.render_mode = render_mode
        self.start_length = start_length  # 支持长蛇开局
        self.window = None
        self.clock = None
        self.font = None  # 初始化字体

        # 动作空间: 0: 上, 1: 下, 2: 左, 3: 右
        self.action_space = spaces.Discrete(4)

        # 升级版观察空间: 35 维向量 -> 36维
        # 1. 基础射线 (8方向 * 3属性) = 24
        # 2. 移动方向 One-Hot = 4
        # 3. 食物方位 One-Hot = 4
        # 4. 新增策略特征:
        #    - 距离尾巴的距离 (归一化)
        #    - 当前位置可达的空格数量 (Flood Fill，归一化，判断是否进入死胡同)
        #    - 身体紧凑度 (周围有多少格子是身体，鼓励盘着走)
        #    - [NEW] 是否能连通尾巴 (1.0/0.0)
        #    - [REMOVED] 紧张度 (Tension Level) - 移除人工特征，改用隐式奖励引导
        self.observation_space = spaces.Box(
            low=0, high=1, shape=(36,), dtype=np.float32
        )

        self.snake = []
        self.snake_set = set()  # 核心优化：使用集合加速查找 O(1)
        self.food = None
        self.direction = None
        self.score = 0
        self.steps = 0
        self.max_steps = 200 * self.grid_size * self.grid_size
        self.prev_distance = 0
        # 记录最近的访问位置，用于检测是否在转圈
        self.visited_locations = deque(maxlen=40)  # 增加记忆长度，更严格检测转圈

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        # 初始化蛇
        # 混合开局：训练时随机选择长度，增强泛化能力
        if self.start_length == "random":
            actual_start_length = random.randint(3, self.grid_size * 2)
        else:
            actual_start_length = self.start_length

        if actual_start_length > 3:
            self._generate_long_snake(length=actual_start_length)
        else:
            self.snake = [(self.grid_size // 2, self.grid_size // 2),
                          (self.grid_size // 2 - 1, self.grid_size // 2),
                          (self.grid_size // 2 - 2, self.grid_size // 2)]

        self.snake_set = set(self.snake)  # 同步集合
        self.visited_locations.clear()   # 清空访问记录
        self.direction = 3
        self.score = 0
        self.steps = 0
        # self.tension = 0.0  # 移除紧张度变量

        # 修正：如果初始长度很长，分数应该匹配长度，否则会导致逻辑不一致
        if actual_start_length > 3:
            self.score = actual_start_length - 3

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
            reward = -50.0  # 调整惩罚：从 -100 回调至 -50，避免习得性无助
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
                reward -= 20.0  # 惩罚

            # 闭环惩罚：如果当前位置最近已经来过多次，说明在转圈
            # 逻辑：如果最近40步内，有超过4次出现在同一个位置附近，视为消极转圈
            if new_head in self.visited_locations:
                reward -= 10.0  # 重罚原地转圈
            self.visited_locations.append(new_head)

            # [NEW] 舒展度奖励 (Sprawl Reward)
            # 鼓励蛇把身体甩开，而不是盘在一起
            # 计算所有身体节点到头的平均曼哈顿距离
            if len(self.snake) > 10:
                total_dist = 0
                for body_part in self.snake[1:]:
                    dist = abs(body_part[0] - new_head[0]) + \
                        abs(body_part[1] - new_head[1])
                    total_dist += dist
                avg_dist = total_dist / (len(self.snake) - 1)

                # 归一化平均距离
                normalized_avg_dist = avg_dist / self.grid_size
                # 如果身体舒展 (avg_dist 大)，给予奖励
                reward += 0.1 * normalized_avg_dist

            if new_head == self.food:
                # 动态奖励：平滑缩放 (Smooth Scaling)
                # 长度越长，吃食奖励越低 (10.0 -> 1.0)
                # 避免了硬阈值导致的价值函数断裂
                max_len = self.grid_size * self.grid_size
                food_reward = 10.0 * (1.0 - len(self.snake) / max_len)
                reward = max(1.0, food_reward)  # 最低保留 1.0

                self.score += 1
                self._place_food()
                self.prev_distance = self._get_distance_to_food()
            else:
                tail = self.snake.pop()
                self.snake_set.remove(tail)  # 同步集合

                if current_distance < self.prev_distance:
                    reward += 0.5  # 降低引导奖励，避免为了这一丁点分去冒险
                else:
                    reward -= 0.6

                self.prev_distance = current_distance

            # 存活奖励：线性增长
            # 长度越长，每一步的存活价值越高
            survival_bonus = 0.01 * len(self.snake)
            reward += survival_bonus

        self.steps += 1
        truncated = False
        if self.steps >= self.max_steps:
            truncated = True

        observation = self._get_observation()
        info = {"score": self.score}

        if self.render_mode == "human":
            self._render_frame()

        return observation, reward, terminated, truncated, info

    def _generate_long_snake(self, length):
        """生成指定长度的随机蛇"""
        # 简单随机游走生成长蛇
        # 注意：这可能失败（走进死胡同），所以需要重试机制
        attempts = 0
        while attempts < 100:
            start_x = random.randint(2, self.grid_size - 3)
            start_y = random.randint(2, self.grid_size - 3)
            temp_snake = [(start_x, start_y)]
            temp_set = {(start_x, start_y)}

            success = True
            for _ in range(length - 1):
                head = temp_snake[0]
                neighbors = []
                for dx, dy in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
                    nx, ny = head[0] + dx, head[1] + dy
                    if (0 <= nx < self.grid_size and
                        0 <= ny < self.grid_size and
                            (nx, ny) not in temp_set):
                        neighbors.append((nx, ny))

                if not neighbors:
                    success = False
                    break

                next_node = random.choice(neighbors)
                temp_snake.insert(0, next_node)
                temp_set.add(next_node)

            if success:
                self.snake = temp_snake
                return
            attempts += 1

        # 如果生成失败，回退到默认长度
        print("Warning: Failed to generate long snake, fallback to length 3")
        self.snake = [(self.grid_size // 2, self.grid_size // 2),
                      (self.grid_size // 2 - 1, self.grid_size // 2),
                      (self.grid_size // 2 - 2, self.grid_size // 2)]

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

        # 4. 高级策略特征 (3维 -> 4维)

        # A. 尾巴距离 (避免围死自己时找不到尾巴)
        tail = self.snake[-1]
        dist_tail = (abs(head[0] - tail[0]) +
                     abs(head[1] - tail[1])) / (self.grid_size * 2)

        # B. 连通区域比率 (Flood Fill)
        available_space = self._flood_fill(head)
        space_ratio = available_space / \
            (self.grid_size * self.grid_size - len(self.snake) + 1)

        # C. 身体紧凑度
        body_neighbors = 0
        for dx, dy in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
            nx, ny = head[0] + dx, head[1] + dy
            if (nx, ny) in self.snake_set:
                body_neighbors += 1
        compactness = body_neighbors / 4.0

        # D. [NEW] 闭环风险预警 (Loop Risk)
        # 算法原理：检查当前位置是否能通过 BFS 找到尾巴。如果找不到尾巴，说明已经形成了死循环包围圈，或者进入了无法撤退的死胡同。
        # 这是一个比单纯 Flood Fill 更强的信号：只要能连通尾巴，就理论上永远不死。
        can_reach_tail = 1.0 if self._can_reach_tail(head) else 0.0

        # E. [NEW] 计算紧张度 (Tension Level)
        # 紧张度 = (1 - 空间占比) * 0.4 + (1 - 可达尾巴) * 0.3 + 身体紧凑度 * 0.1 + (蛇长度/总格子数) * 0.2
        # 新增逻辑：随着吃的食物越多（蛇变长），基础紧张度也会增加
        # 修正：大幅增加长度对紧张度的影响，因为长度是不可逆的风险
        # snake_len_ratio = len(self.snake) / (self.grid_size * self.grid_size)

        # 长度超过一半时，直接进入中高紧张状态
        # base_tension = snake_len_ratio * 0.8  # 权重从 0.2 提升到 0.8

        # self.tension = (1.0 - space_ratio) * 0.4 + \
        #                (1.0 - can_reach_tail) * 0.3 + \
        #     compactness * 0.1 + \
        #     base_tension

        # self.tension = np.clip(self.tension, 0, 1)  # 限制在 0-1 之间

        state.extend([dist_tail, space_ratio, compactness,
                     can_reach_tail])

        return np.array(state, dtype=np.float32)

        return np.array(state, dtype=np.float32)

    def _can_reach_tail(self, start_node):
        """检查从 start_node 是否能到达蛇尾 (BFS)"""
        # 优化：蛇身较短时，几乎不可能自己围死自己，直接返回 True，节省计算
        if len(self.snake) < self.grid_size * 1.5:
            return True

        tail = self.snake[-1]
        # 尾巴在下一帧会移动，所以实际上尾巴的位置是安全的空地
        # 但为了算法稳健，我们直接把当前尾巴视为目标
        queue = deque([start_node])
        visited = set([start_node])

        while queue:
            cx, cy = queue.popleft()
            if (cx, cy) == tail:
                return True

            for dx, dy in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
                nx, ny = cx + dx, cy + dy
                if (0 <= nx < self.grid_size and
                    0 <= ny < self.grid_size and
                        (nx, ny) not in visited):
                    # 关键：除了尾巴，其他身体部位都是障碍
                    if (nx, ny) not in self.snake_set or (nx, ny) == tail:
                        visited.add((nx, ny))
                        queue.append((nx, ny))
        return False

    def render(self):
        return self._render_frame()

    def _render_frame(self):
        if self.window is None and self.render_mode == "human":
            pygame.init()
            pygame.display.init()
            self.font = pygame.font.SysFont("Arial", 24)  # 设置字体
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
            # 渲染分数
            if self.font:
                score_surface = self.font.render(
                    f"Score: {self.score}", True, (255, 255, 255))
                canvas.blit(score_surface, (10, 10))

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
