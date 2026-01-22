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
        
        # Actions: 0: Up, 1: Down, 2: Left, 3: Right
        self.action_space = spaces.Discrete(4)
        
        # Improved Observation: Feature vector of size 12
        # [
        #   danger_straight, danger_right, danger_left,
        #   direction_left, direction_right, direction_up, direction_down,
        #   food_left, food_right, food_up, food_down
        # ]
        self.observation_space = spaces.Box(
            low=0, high=1, shape=(11,), dtype=np.float32
        )
        
        self.snake = []
        self.food = None
        self.direction = None
        self.score = 0
        self.steps = 0
        self.max_steps = 100 * self.grid_size * self.grid_size # Prevent infinite loops
        self.prev_distance = 0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        # Initialize snake
        self.snake = [(self.grid_size // 2, self.grid_size // 2),
                      (self.grid_size // 2 - 1, self.grid_size // 2),
                      (self.grid_size // 2 - 2, self.grid_size // 2)]
        self.direction = 3 # Start moving Right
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
        # 0: Up, 1: Down, 2: Left, 3: Right
        
        # Prevent 180 degree turn
        clock_wise = [0, 3, 1, 2] # Up -> Right -> Down -> Left
        
        # Map action to new direction
        # Current logic assumes action is absolute direction
        # But we can also make action relative (Straight, Right, Left)
        # For simplicity, let's keep absolute direction but ignore invalid ones
        
        if action == 0 and self.direction != 1:
            self.direction = 0
        elif action == 1 and self.direction != 0:
            self.direction = 1
        elif action == 2 and self.direction != 3:
            self.direction = 2
        elif action == 3 and self.direction != 2:
            self.direction = 3
            
        # Move head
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
        
        # Check collision
        terminated = False
        reward = 0
        
        # Check if hit wall or self
        if (head_x < 0 or head_x >= self.grid_size or 
            head_y < 0 or head_y >= self.grid_size or 
            new_head in self.snake):
            terminated = True
            reward = -10
        else:
            self.snake.insert(0, new_head)
            
            # Distance reward
            current_distance = self._get_distance_to_food()
            if current_distance < self.prev_distance:
                reward += 1  # Reward for moving closer
            else:
                reward -= 1  # Penalty for moving away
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
        return abs(head[0] - self.food[0]) + abs(head[1] - self.food[1]) # Manhattan distance

    def _get_observation(self):
        head = self.snake[0]
        
        # Points around the head
        point_l = (head[0] - 1, head[1])
        point_r = (head[0] + 1, head[1])
        point_u = (head[0], head[1] - 1)
        point_d = (head[0], head[1] + 1)
        
        dir_l = self.direction == 2
        dir_r = self.direction == 3
        dir_u = self.direction == 0
        dir_d = self.direction == 1
        
        state = [
            # Danger straight
            (dir_r and self._is_collision(point_r)) or 
            (dir_l and self._is_collision(point_l)) or 
            (dir_u and self._is_collision(point_u)) or 
            (dir_d and self._is_collision(point_d)),

            # Danger right
            (dir_u and self._is_collision(point_r)) or 
            (dir_d and self._is_collision(point_l)) or 
            (dir_l and self._is_collision(point_u)) or 
            (dir_r and self._is_collision(point_d)),

            # Danger left
            (dir_d and self._is_collision(point_r)) or 
            (dir_u and self._is_collision(point_l)) or 
            (dir_r and self._is_collision(point_u)) or 
            (dir_l and self._is_collision(point_d)),
            
            # Move direction
            dir_l,
            dir_r,
            dir_u,
            dir_d,
            
            # Food location 
            self.food[0] < head[0], # Food left
            self.food[0] > head[0], # Food right
            self.food[1] < head[1], # Food up
            self.food[1] > head[1]  # Food down
        ]
        
        return np.array(state, dtype=np.float32)

    def _is_collision(self, pt):
        return (pt[0] > self.grid_size - 1 or pt[0] < 0 or 
                pt[1] > self.grid_size - 1 or pt[1] < 0 or 
                pt in self.snake)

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
        canvas.fill((0, 0, 0)) # Black background
        
        # Draw Snake
        for i, (x, y) in enumerate(self.snake):
            color = (0, 255, 0) # Green
            if i == 0:
                color = (0, 200, 0) # Darker green for head
            pygame.draw.rect(canvas, color, pygame.Rect(
                x * self.cell_size, y * self.cell_size, self.cell_size, self.cell_size
            ))
            
        # Draw Food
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
