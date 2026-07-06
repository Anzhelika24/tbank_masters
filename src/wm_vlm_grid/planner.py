from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .env import ACTION_UP, ACTION_RIGHT, ACTION_DOWN, ACTION_LEFT, ACTION_PICKUP, NUM_ACTIONS, KeyGoalEnv
from .rssm import CompactRSSM, RSSMState
from .scorer import StateFrameScoreCache


@dataclass
class PlanningConfig:
    horizon: int = 6
    candidates: int = 4096
    discount: float = 0.96
    reward_weight: float = 1.0
    vlm_weight: float = 2.0
    terminal_weight: float = 0.5


class RandomShootingPlanner:
    """Random-shooting MPC over batched prior rollouts of the learned RSSM."""

    def __init__(
        self,
        env: KeyGoalEnv,
        model: CompactRSSM,
        config: PlanningConfig,
        rng: np.random.Generator,
        score_cache: StateFrameScoreCache | None = None,
    ) -> None:
        self.env = env
        self.model = model
        self.config = config
        self.rng = rng
        self.score_cache = score_cache
        self.action_probs = np.asarray([0.22, 0.22, 0.22, 0.22, 0.12], dtype=np.float64)
        self.action_probs /= self.action_probs.sum()
        self.last_sequence: np.ndarray | None = None

    @torch.no_grad()
    def act(self, belief: RSSMState) -> int:
        sequences = self._sample_sequences()
        action_tensor = torch.from_numpy(sequences).to(self.model.device)
        start = belief.repeat(self.config.candidates)
        imagined = self.model.imagine(start, action_tensor, deterministic=True)
        reward_scores = self._discounted_sum(imagined["rewards"])
        total = self.config.reward_weight * reward_scores

        if self.score_cache is not None:
            states_by_time = imagined["states"]
            flat_states = [state for time_states in states_by_time for state in time_states]
            flat_scores = self.score_cache.score(flat_states)
            vlm = flat_scores.reshape(self.config.horizon, self.config.candidates).T
            discounts = self.config.discount ** np.arange(self.config.horizon, dtype=np.float32)
            mean_progress = (vlm * discounts[None, :]).sum(axis=1) / discounts.sum()
            best_progress = vlm.max(axis=1)
            vlm_score = 0.35 * mean_progress + 0.65 * best_progress
            vlm_score += self.config.terminal_weight * vlm[:, -1]
            total = total + self.config.vlm_weight * torch.from_numpy(vlm_score).to(total.device)

        best = int(torch.argmax(total).item())
        self.last_sequence = sequences[best].copy()
        return int(sequences[best, 0])

    def _sample_sequences(self) -> np.ndarray:
        sequences = self.rng.choice(
            NUM_ACTIONS,
            size=(self.config.candidates, self.config.horizon),
            p=self.action_probs,
        ).astype(np.int64)
        scripted = [
            [ACTION_UP] * self.config.horizon,
            [ACTION_RIGHT] * self.config.horizon,
            [ACTION_DOWN] * self.config.horizon,
            [ACTION_LEFT] * self.config.horizon,
            [ACTION_PICKUP] + [ACTION_RIGHT] * (self.config.horizon - 1),
        ]
        for idx, sequence in enumerate(scripted):
            if idx < len(sequences):
                sequences[idx] = np.asarray(sequence, dtype=np.int64)
        return sequences

    def _discounted_sum(self, values: torch.Tensor) -> torch.Tensor:
        discounts = torch.pow(
            torch.tensor(self.config.discount, device=values.device),
            torch.arange(values.shape[1], device=values.device),
        )
        return (values * discounts.unsqueeze(0)).sum(dim=1)
