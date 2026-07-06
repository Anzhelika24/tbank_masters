from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ACTION_UP = 0
ACTION_RIGHT = 1
ACTION_DOWN = 2
ACTION_LEFT = 3
ACTION_PICKUP = 4

ACTION_NAMES = {
    ACTION_UP: "up",
    ACTION_RIGHT: "right",
    ACTION_DOWN: "down",
    ACTION_LEFT: "left",
    ACTION_PICKUP: "pickup",
}
NUM_ACTIONS = len(ACTION_NAMES)

DIRECTIONS = {
    ACTION_UP: (-1, 0),
    ACTION_RIGHT: (0, 1),
    ACTION_DOWN: (1, 0),
    ACTION_LEFT: (0, -1),
}


FLOOR = (246, 246, 242)
WALL = (52, 55, 60)
GRID = (205, 207, 210)
AGENT = (35, 108, 220)
KEY = (246, 199, 35)
GOAL = (54, 179, 84)


@dataclass(frozen=True)
class State:
    row: int
    col: int
    direction: int
    has_key: bool = False
    done: bool = False

    def as_tuple(self) -> tuple[int, int, int, int, int]:
        return self.row, self.col, self.direction, int(self.has_key), int(self.done)

    @classmethod
    def from_tuple(cls, item: tuple[int, int, int, int, int]) -> "State":
        row, col, direction, has_key, done = item
        return cls(int(row), int(col), int(direction), bool(has_key), bool(done))


class KeyGoalEnv:
    """A small MiniGrid-like visual environment.

    The observation is an RGB image. The agent must first pick up the yellow key
    and then reach the green goal. Ground-truth state is exposed only to the
    environment and to optional auxiliary labels used while training the world
    model; planners receive observations and learned latent states.
    """

    def __init__(
        self,
        size: int = 5,
        key_pos: tuple[int, int] = (1, 1),
        goal_pos: tuple[int, int] = (3, 3),
        max_steps: int = 25,
        cell_size: int = 48,
    ) -> None:
        if size < 5:
            raise ValueError("size must be at least 5")
        self.size = int(size)
        self.key_pos = tuple(key_pos)
        self.goal_pos = tuple(goal_pos)
        self.max_steps = int(max_steps)
        self.cell_size = int(cell_size)
        self.rng = np.random.default_rng(0)
        self.state = State(size - 2, 1, 1, False, False)
        self.steps = 0

    @property
    def interior_size(self) -> int:
        return self.size - 2

    @property
    def free_cells(self) -> list[tuple[int, int]]:
        return [
            (row, col)
            for row in range(1, self.size - 1)
            for col in range(1, self.size - 1)
        ]

    def reset(self, seed: int | None = None, state: State | None = None) -> Image.Image:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.steps = 0
        if state is not None:
            self.state = state
            return self.render()
        candidates = [cell for cell in self.free_cells if cell not in (self.key_pos, self.goal_pos)]
        row, col = candidates[int(self.rng.integers(len(candidates)))]
        direction = int(self.rng.integers(4))
        self.state = State(row, col, direction, False, False)
        return self.render()

    def is_wall(self, row: int, col: int) -> bool:
        return row == 0 or col == 0 or row == self.size - 1 or col == self.size - 1

    def transition(self, state: State, action: int) -> tuple[State, float, bool, dict[str, bool]]:
        if state.done:
            return state, 0.0, True, {"success": True}

        row, col, direction = state.row, state.col, state.direction
        has_key = state.has_key
        reward = 0.0

        if action in DIRECTIONS:
            direction = int(action)
            d_row, d_col = DIRECTIONS[action]
            next_row, next_col = row + d_row, col + d_col
            if not self.is_wall(next_row, next_col):
                row, col = next_row, next_col
        elif action == ACTION_PICKUP:
            if (row, col) == self.key_pos and not has_key:
                has_key = True
                reward = 0.2
        else:
            raise ValueError(f"unknown action: {action}")

        success = (row, col) == self.goal_pos and has_key
        if success:
            reward += 1.0
        next_state = State(row, col, direction, has_key, success)
        return next_state, reward, success, {"success": success}

    def step(self, action: int) -> tuple[Image.Image, float, bool, dict[str, bool]]:
        self.steps += 1
        next_state, reward, success, info = self.transition(self.state, action)
        timeout = self.steps >= self.max_steps and not success
        done = success or timeout
        if timeout:
            next_state = State(
                next_state.row,
                next_state.col,
                next_state.direction,
                next_state.has_key,
                True,
            )
        self.state = next_state
        info = dict(info)
        info["timeout"] = timeout
        return self.render(), reward, done, info

    def all_states(self, include_done: bool = False) -> Iterable[State]:
        for row, col in self.free_cells:
            for direction in range(4):
                for has_key in (False, True):
                    yield State(row, col, direction, has_key, False)
                    if include_done:
                        yield State(row, col, direction, has_key, True)

    def render(self, state: State | None = None, cell_size: int | None = None) -> Image.Image:
        """Render a VLM-friendly top-down frame.

        The agent is drawn as a blue robot with a direction arrow. The goal and
        key remain simple, semantically recognizable objects. No state metadata
        is written into the image.
        """
        state = state or self.state
        cell = int(cell_size or self.cell_size)
        image = Image.new("RGB", (self.size * cell, self.size * cell), FLOOR)
        draw = ImageDraw.Draw(image)

        for row in range(self.size):
            for col in range(self.size):
                x0, y0 = col * cell, row * cell
                x1, y1 = x0 + cell, y0 + cell
                fill = WALL if self.is_wall(row, col) else FLOOR
                draw.rectangle([x0, y0, x1, y1], fill=fill, outline=GRID, width=max(1, cell // 20))

        self._draw_goal(draw, self.goal_pos, cell)
        if not state.has_key:
            self._draw_key(draw, self.key_pos, cell)
        self._draw_robot(draw, state, cell)
        if state.has_key:
            self._draw_key_badge(draw, state, cell)
        return image

    def observation_array(self, state: State | None = None, size: int = 32) -> np.ndarray:
        image = self.render(state=state).resize((size, size), Image.Resampling.NEAREST)
        return np.asarray(image, dtype=np.float32) / 255.0

    @staticmethod
    def _cell_box(pos: tuple[int, int], cell: int, inset: int) -> tuple[int, int, int, int]:
        row, col = pos
        return (
            col * cell + inset,
            row * cell + inset,
            (col + 1) * cell - inset,
            (row + 1) * cell - inset,
        )

    def _draw_goal(self, draw: ImageDraw.ImageDraw, pos: tuple[int, int], cell: int) -> None:
        box = self._cell_box(pos, cell, max(3, cell // 7))
        draw.rounded_rectangle(box, radius=max(3, cell // 7), fill=GOAL, outline=(25, 120, 52), width=max(2, cell // 15))
        x0, y0, x1, y1 = box
        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
        r1, r2 = max(4, cell // 4), max(2, cell // 9)
        draw.ellipse([cx - r1, cy - r1, cx + r1, cy + r1], outline=(235, 255, 238), width=max(2, cell // 14))
        draw.ellipse([cx - r2, cy - r2, cx + r2, cy + r2], fill=(235, 255, 238))

    def _draw_key(self, draw: ImageDraw.ImageDraw, pos: tuple[int, int], cell: int) -> None:
        row, col = pos
        cx = col * cell + int(cell * 0.38)
        cy = row * cell + int(cell * 0.43)
        radius = max(4, int(cell * 0.17))
        width = max(3, cell // 9)
        draw.ellipse([cx - radius, cy - radius, cx + radius, cy + radius], outline=KEY, width=width)
        x0 = cx + radius - width // 2
        x1 = col * cell + int(cell * 0.82)
        draw.line([x0, cy, x1, cy], fill=KEY, width=width)
        draw.line([x1 - int(cell * 0.11), cy, x1 - int(cell * 0.11), cy + int(cell * 0.16)], fill=KEY, width=width)
        draw.line([x1, cy, x1, cy + int(cell * 0.12)], fill=KEY, width=width)

    def _draw_robot(self, draw: ImageDraw.ImageDraw, state: State, cell: int) -> None:
        row, col = state.row, state.col
        cx = col * cell + cell // 2
        cy = row * cell + cell // 2
        radius = max(7, int(cell * 0.31))
        draw.ellipse(
            [cx - radius, cy - radius, cx + radius, cy + radius],
            fill=AGENT,
            outline=(13, 58, 145),
            width=max(2, cell // 14),
        )
        eye_r = max(1, cell // 18)
        eye_y = cy - cell // 10
        draw.ellipse([cx - cell // 9 - eye_r, eye_y - eye_r, cx - cell // 9 + eye_r, eye_y + eye_r], fill="white")
        draw.ellipse([cx + cell // 9 - eye_r, eye_y - eye_r, cx + cell // 9 + eye_r, eye_y + eye_r], fill="white")

        d_row, d_col = DIRECTIONS[state.direction]
        end_x = cx + int(d_col * cell * 0.31)
        end_y = cy + int(d_row * cell * 0.31)
        draw.line([cx, cy + cell // 12, end_x, end_y], fill="white", width=max(2, cell // 12))
        perp_x, perp_y = -d_row, d_col
        head = max(3, cell // 9)
        draw.polygon(
            [
                (end_x, end_y),
                (end_x - d_col * head + perp_x * head, end_y - d_row * head + perp_y * head),
                (end_x - d_col * head - perp_x * head, end_y - d_row * head - perp_y * head),
            ],
            fill="white",
        )

    def _draw_key_badge(self, draw: ImageDraw.ImageDraw, state: State, cell: int) -> None:
        row, col = state.row, state.col
        cx = col * cell + int(cell * 0.73)
        cy = row * cell + int(cell * 0.27)
        radius = max(3, int(cell * 0.10))
        draw.ellipse([cx - radius, cy - radius, cx + radius, cy + radius], outline=KEY, width=max(2, cell // 14))
        draw.line([cx + radius, cy, cx + int(cell * 0.24), cy], fill=KEY, width=max(2, cell // 14))
