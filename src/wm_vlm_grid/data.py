from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .env import (
    ACTION_UP,
    ACTION_RIGHT,
    ACTION_DOWN,
    ACTION_LEFT,
    ACTION_PICKUP,
    NUM_ACTIONS,
    KeyGoalEnv,
    State,
)


@dataclass
class TrajectoryDataset:
    observations: np.ndarray  # [N, T+1, H, W, C], uint8
    actions: np.ndarray       # [N, T]
    rewards: np.ndarray       # [N, T]
    dones: np.ndarray         # [N, T]
    valid: np.ndarray         # [N, T]
    states: np.ndarray        # [N, T+1, 5]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            observations=self.observations,
            actions=self.actions,
            rewards=self.rewards,
            dones=self.dones,
            valid=self.valid,
            states=self.states,
        )

    @classmethod
    def load(cls, path: Path) -> "TrajectoryDataset":
        data = np.load(path)
        return cls(**{name: data[name] for name in ("observations", "actions", "rewards", "dones", "valid", "states")})

    def split(self, train_fraction: float = 0.85, seed: int = 0) -> tuple["TrajectoryDataset", "TrajectoryDataset"]:
        rng = np.random.default_rng(seed)
        indices = rng.permutation(len(self.actions))
        cut = int(round(len(indices) * train_fraction))
        return self._take(indices[:cut]), self._take(indices[cut:])

    def _take(self, indices: np.ndarray) -> "TrajectoryDataset":
        return TrajectoryDataset(
            observations=self.observations[indices],
            actions=self.actions[indices],
            rewards=self.rewards[indices],
            dones=self.dones[indices],
            valid=self.valid[indices],
            states=self.states[indices],
        )


def collect_trajectories(
    env: KeyGoalEnv,
    episodes: int = 800,
    horizon: int = 20,
    image_size: int = 32,
    seed: int = 0,
    guided_fraction: float = 0.55,
    action_noise: float = 0.18,
) -> TrajectoryDataset:
    """Collect sequences from random and noisy goal-directed behavior.

    The guided fraction is used only to ensure that the dataset contains key
    pickups and successful terminal transitions. The learned planner never uses
    this controller.
    """
    rng = np.random.default_rng(seed)
    observations = np.zeros((episodes, horizon + 1, image_size, image_size, 3), dtype=np.uint8)
    actions = np.full((episodes, horizon), ACTION_PICKUP, dtype=np.int64)
    rewards = np.zeros((episodes, horizon), dtype=np.float32)
    dones = np.zeros((episodes, horizon), dtype=np.float32)
    valid = np.zeros((episodes, horizon), dtype=np.float32)
    states = np.zeros((episodes, horizon + 1, 5), dtype=np.int64)

    for episode in range(episodes):
        guided = bool(rng.random() < guided_fraction)
        if guided and rng.random() < 0.45:
            # Curated starts make sparse pickup/goal events visible without
            # enumerating the transition table or giving state to the planner.
            if rng.random() < 0.5:
                row, col = env.key_pos
                initial = State(row, col, int(rng.integers(4)), False, False)
            else:
                candidates = [cell for cell in env.free_cells if cell != env.goal_pos]
                row, col = candidates[int(rng.integers(len(candidates)))]
                initial = State(row, col, int(rng.integers(4)), True, False)
            env.reset(seed=seed + episode * 37, state=initial)
        else:
            env.reset(seed=seed + episode * 37)
        observations[episode, 0] = np.rint(env.observation_array(size=image_size) * 255.0).astype(np.uint8)
        states[episode, 0] = np.asarray(env.state.as_tuple(), dtype=np.int64)
        alive = True

        for t in range(horizon):
            if alive:
                if guided and rng.random() >= action_noise:
                    action = shortest_path_action(env.state, env.key_pos, env.goal_pos)
                else:
                    action = int(rng.integers(NUM_ACTIONS))
                _, reward, done, _ = env.step(action)
                valid[episode, t] = 1.0
                rewards[episode, t] = reward
                dones[episode, t] = float(done)
                actions[episode, t] = action
                alive = not done
            observations[episode, t + 1] = np.rint(env.observation_array(size=image_size) * 255.0).astype(np.uint8)
            states[episode, t + 1] = np.asarray(env.state.as_tuple(), dtype=np.int64)

    return TrajectoryDataset(observations, actions, rewards, dones, valid, states)


def shortest_path_action(
    state: State,
    key_pos: tuple[int, int],
    goal_pos: tuple[int, int],
) -> int:
    if not state.has_key and (state.row, state.col) == key_pos:
        return ACTION_PICKUP
    target_row, target_col = goal_pos if state.has_key else key_pos
    if state.row < target_row:
        return ACTION_DOWN
    if state.row > target_row:
        return ACTION_UP
    if state.col < target_col:
        return ACTION_RIGHT
    if state.col > target_col:
        return ACTION_LEFT
    return ACTION_PICKUP
