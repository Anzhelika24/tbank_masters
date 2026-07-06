from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .env import NUM_ACTIONS, State


@dataclass
class RSSMConfig:
    image_size: int = 32
    embed_dim: int = 96
    deterministic_dim: int = 72
    hidden_dim: int = 96
    num_actions: int = NUM_ACTIONS
    grid_size: int = 5
    goal_row: int = 3
    goal_col: int = 3
    gumbel_temperature: float = 0.8

    @property
    def categories(self) -> tuple[int, int, int, int]:
        interior = self.grid_size - 2
        return interior, interior, 4, 2  # row, column, direction, has_key

    @property
    def stochastic_dim(self) -> int:
        return sum(self.categories)


class RSSMState(NamedTuple):
    h: torch.Tensor
    z: torch.Tensor

    def repeat(self, repeats: int) -> "RSSMState":
        return RSSMState(self.h.repeat(repeats, 1), self.z.repeat(repeats, 1))


class CompactRSSM(nn.Module):
    """Compact categorical RSSM inspired by DreamerV2.

    The model has a deterministic GRU state h_t and a stochastic factorized
    categorical latent z_t. A prior predicts z_t from h_t, while a posterior
    corrects it using the current RGB observation. It is trained with a
    reconstruction term, categorical KL, reward/continuation prediction, and
    auxiliary semantic-state supervision. During MPC only the prior is used.
    """

    def __init__(self, config: RSSMConfig | None = None) -> None:
        super().__init__()
        self.config = config or RSSMConfig()
        c = self.config
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 20, 4, 2, 1), nn.ELU(),
            nn.Conv2d(20, 40, 4, 2, 1), nn.ELU(),
            nn.Conv2d(40, 56, 4, 2, 1), nn.ELU(),
            nn.Flatten(),
            nn.Linear(56 * 4 * 4, c.embed_dim), nn.ELU(),
        )
        self.gru = nn.GRUCell(c.stochastic_dim + c.num_actions, c.deterministic_dim)
        self.prior_net = nn.Sequential(
            nn.Linear(c.stochastic_dim + c.num_actions, c.hidden_dim), nn.ELU(),
            nn.Linear(c.hidden_dim, c.hidden_dim), nn.ELU(),
            nn.Linear(c.hidden_dim, c.stochastic_dim),
        )
        self.prior_context_net = nn.Linear(c.deterministic_dim, c.stochastic_dim)
        nn.init.zeros_(self.prior_context_net.weight)
        nn.init.zeros_(self.prior_context_net.bias)
        self.posterior_image_net = nn.Sequential(
            nn.Linear(c.embed_dim, c.hidden_dim), nn.ELU(),
            nn.Linear(c.hidden_dim, c.stochastic_dim),
        )
        self.posterior_context_net = nn.Linear(c.deterministic_dim, c.stochastic_dim)
        nn.init.zeros_(self.posterior_context_net.weight)
        nn.init.zeros_(self.posterior_context_net.bias)
        feature_dim = c.deterministic_dim + c.stochastic_dim
        self.image_decoder = nn.Sequential(
            nn.Linear(feature_dim, 56 * 4 * 4), nn.ELU(),
            nn.Unflatten(1, (56, 4, 4)),
            nn.ConvTranspose2d(56, 40, 4, 2, 1), nn.ELU(),
            nn.ConvTranspose2d(40, 20, 4, 2, 1), nn.ELU(),
            nn.ConvTranspose2d(20, 3, 4, 2, 1),
        )
        self.reward_head = nn.Sequential(
            nn.Linear(feature_dim, c.hidden_dim), nn.ELU(), nn.Linear(c.hidden_dim, 3)
        )
        self.continue_head = nn.Sequential(
            nn.Linear(feature_dim, c.hidden_dim), nn.ELU(), nn.Linear(c.hidden_dim, 1)
        )

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def initial(self, batch_size: int) -> RSSMState:
        return RSSMState(
            torch.zeros(batch_size, self.config.deterministic_dim, device=self.device),
            torch.zeros(batch_size, self.config.stochastic_dim, device=self.device),
        )

    def encode(self, observations: torch.Tensor) -> torch.Tensor:
        if observations.ndim == 5:
            b, t = observations.shape[:2]
            embedded = self.encoder(observations.reshape(b * t, *observations.shape[2:]))
            return embedded.reshape(b, t, -1)
        return self.encoder(observations)

    def _split(self, tensor: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return torch.split(tensor, self.config.categories, dim=-1)

    def _latent_from_logits(self, logits: torch.Tensor, deterministic: bool) -> torch.Tensor:
        parts = []
        for part in self._split(logits):
            if deterministic:
                index = part.argmax(dim=-1)
                parts.append(F.one_hot(index, part.shape[-1]).float())
            else:
                parts.append(F.gumbel_softmax(part, tau=self.config.gumbel_temperature, hard=True, dim=-1))
        return torch.cat(parts, dim=-1)

    def _latent_probs(self, logits: torch.Tensor) -> torch.Tensor:
        return torch.cat([torch.softmax(part, dim=-1) for part in self._split(logits)], dim=-1)

    def prior(
        self,
        h: torch.Tensor,
        previous_z: torch.Tensor | None = None,
        action_one_hot: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if previous_z is None:
            previous_z = torch.zeros(h.shape[0], self.config.stochastic_dim, device=h.device)
        if action_one_hot is None:
            action_one_hot = torch.zeros(h.shape[0], self.config.num_actions, device=h.device)
        learned = self.prior_net(torch.cat([previous_z, action_one_hot], dim=-1))
        return learned + self.prior_context_net(h)

    def posterior(self, h: torch.Tensor, embed: torch.Tensor) -> torch.Tensor:
        return self.posterior_image_net(embed) + self.posterior_context_net(h)

    def feature(self, state: RSSMState) -> torch.Tensor:
        return torch.cat([state.h, state.z], dim=-1)

    def transition(self, state: RSSMState, action: torch.Tensor, deterministic: bool = True) -> RSSMState:
        action_one_hot = F.one_hot(action.long(), self.config.num_actions).float()
        h = self.gru(torch.cat([state.z, action_one_hot], dim=-1), state.h)
        prior_logits = self.prior(h, state.z, action_one_hot)
        z = self._latent_from_logits(prior_logits, deterministic=deterministic)
        return RSSMState(h, z)

    def observe_initial(self, observation: torch.Tensor, deterministic: bool = True) -> RSSMState:
        if observation.ndim == 3:
            observation = observation.unsqueeze(0)
        h = self.initial(observation.shape[0]).h
        logits = self.posterior(h, self.encode(observation))
        return RSSMState(h, self._latent_from_logits(logits, deterministic=deterministic))

    def observe_step(
        self,
        previous: RSSMState,
        action: torch.Tensor,
        observation: torch.Tensor,
        deterministic: bool = True,
    ) -> RSSMState:
        if observation.ndim == 3:
            observation = observation.unsqueeze(0)
        action_one_hot = F.one_hot(action.long(), self.config.num_actions).float()
        h = self.gru(torch.cat([previous.z, action_one_hot], dim=-1), previous.h)
        logits = self.posterior(h, self.encode(observation))
        return RSSMState(h, self._latent_from_logits(logits, deterministic=deterministic))

    def decode_image_logits(self, state: RSSMState) -> torch.Tensor:
        return self.image_decoder(self.feature(state))

    def decode_heads(self, state: RSSMState) -> dict[str, torch.Tensor]:
        row, col, direction, key = self._split(state.z)
        done_logit = (
            8.0 * (row[:, self.config.goal_row - 1] + col[:, self.config.goal_col - 1] + key[:, 1] - 2.5)
        )
        return {
            "row": row,
            "col": col,
            "direction": direction,
            "has_key": 8.0 * (key[:, 1] - 0.5),
            "done": done_logit,
            "reward": self.reward_head(self.feature(state)),
            "continue": self.continue_head(self.feature(state)).squeeze(-1),
        }

    def decode_discrete_states(self, state: RSSMState) -> list[State]:
        row, col, direction, key = self._split(state.z)
        rows = row.argmax(dim=-1).cpu().numpy() + 1
        cols = col.argmax(dim=-1).cpu().numpy() + 1
        directions = direction.argmax(dim=-1).cpu().numpy()
        keys = key.argmax(dim=-1).cpu().numpy().astype(bool)
        output = []
        for r, c, d, has_key in zip(rows, cols, directions, keys):
            done = bool(has_key and int(r) == self.config.goal_row and int(c) == self.config.goal_col)
            output.append(State(int(r), int(c), int(d), bool(has_key), done))
        return output

    def expected_reward(self, state: RSSMState) -> torch.Tensor:
        probabilities = torch.softmax(self.reward_head(self.feature(state)), dim=-1)
        values = torch.tensor([0.0, 0.2, 1.2], device=probabilities.device)
        return (probabilities * values).sum(dim=-1)

    @torch.no_grad()
    def imagine(self, start: RSSMState, action_sequences: torch.Tensor, deterministic: bool = True) -> dict[str, object]:
        if action_sequences.ndim != 2:
            raise ValueError("action_sequences must have shape [candidates, horizon]")
        state = start
        rewards: list[torch.Tensor] = []
        continue_probs: list[torch.Tensor] = []
        semantic_states: list[list[State]] = []
        absorbed = torch.zeros(action_sequences.shape[0], dtype=torch.bool, device=action_sequences.device)
        for t in range(action_sequences.shape[1]):
            proposed = self.transition(state, action_sequences[:, t], deterministic=deterministic)
            if absorbed.any():
                mask = absorbed.unsqueeze(-1)
                proposed = RSSMState(
                    torch.where(mask, state.h, proposed.h),
                    torch.where(mask, state.z, proposed.z),
                )
            state = proposed
            decoded = self.decode_discrete_states(state)
            reward = self.expected_reward(state) * (~absorbed).float()
            rewards.append(reward)
            continue_probs.append(torch.sigmoid(self.continue_head(self.feature(state)).squeeze(-1)))
            semantic_states.append(decoded)
            newly_done = torch.tensor([item.done for item in decoded], dtype=torch.bool, device=action_sequences.device)
            absorbed = absorbed | newly_done
        return {
            "rewards": torch.stack(rewards, dim=1),
            "continue": torch.stack(continue_probs, dim=1),
            "states": semantic_states,
            "final_state": state,
        }

    def sequence_loss(
        self,
        observations: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        dones: torch.Tensor,
        valid: torch.Tensor,
        state_labels: torch.Tensor,
        kl_scale: float = 0.25,
        free_nats: float = 0.05,
    ) -> dict[str, torch.Tensor]:
        batch, time_plus_one = observations.shape[:2]
        embeds = self.encode(observations)
        h = self.initial(batch).h
        posterior_logits = self.posterior(h, embeds[:, 0])
        z = self._latent_from_logits(posterior_logits, deterministic=False)
        state = RSSMState(h, z)

        image_losses = [self._image_loss(state, observations[:, 0])]
        state_losses = [self._state_loss_from_logits(posterior_logits, state_labels[:, 0])]
        reward_losses: list[torch.Tensor] = []
        continue_losses: list[torch.Tensor] = []
        kl_losses: list[torch.Tensor] = []

        for t in range(time_plus_one - 1):
            action_one_hot = F.one_hot(actions[:, t].long(), self.config.num_actions).float()
            h = self.gru(torch.cat([state.z, action_one_hot], dim=-1), state.h)
            prior_logits = self.prior(h, state.z, action_one_hot)
            posterior_logits = self.posterior(h, embeds[:, t + 1])
            prior_z = self._latent_probs(prior_logits)
            posterior_z = self._latent_from_logits(posterior_logits, deterministic=False)
            prior_state = RSSMState(h, prior_z)
            state = RSSMState(h, posterior_z)
            mask = valid[:, t]

            # Reconstruction only needs the posterior. All quantities used by
            # planning (state, reward, continuation) are supervised on the prior.
            image_losses.append(self._image_loss(state, observations[:, t + 1]) * mask)
            prior_state_loss = self._state_loss_from_logits(prior_logits, state_labels[:, t + 1])
            posterior_state_loss = self._state_loss_from_logits(posterior_logits, state_labels[:, t + 1])
            state_losses.append((0.7 * prior_state_loss + 0.3 * posterior_state_loss) * mask)
            reward_losses.append(self._reward_loss(prior_state, rewards[:, t]) * mask)
            continue_target = 1.0 - dones[:, t]
            continue_losses.append(F.binary_cross_entropy_with_logits(
                self.continue_head(self.feature(prior_state)).squeeze(-1),
                continue_target,
                reduction="none",
            ) * mask)
            kl_losses.append(torch.clamp(categorical_kl(posterior_logits, prior_logits, self.config.categories), min=free_nats) * mask)

        denom_states = valid.sum() + batch
        denom_transitions = valid.sum().clamp_min(1.0)
        image_loss = torch.stack(image_losses, dim=1).sum() / denom_states
        state_loss = torch.stack(state_losses, dim=1).sum() / denom_states
        reward_loss = torch.stack(reward_losses, dim=1).sum() / denom_transitions
        continue_loss = torch.stack(continue_losses, dim=1).sum() / denom_transitions
        kl_loss = torch.stack(kl_losses, dim=1).sum() / denom_transitions
        total = image_loss + 7.0 * state_loss + 3.0 * reward_loss + continue_loss + kl_scale * kl_loss
        return {
            "loss": total,
            "image": image_loss,
            "state": state_loss,
            "reward": reward_loss,
            "continue": continue_loss,
            "kl": kl_loss,
        }

    def _image_loss(self, state: RSSMState, target: torch.Tensor) -> torch.Tensor:
        return F.binary_cross_entropy_with_logits(
            self.decode_image_logits(state), target, reduction="none"
        ).mean(dim=(1, 2, 3))

    def _state_loss_from_logits(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        row_logits, col_logits, direction_logits, key_logits = self._split(logits)
        row = (labels[:, 0] - 1).clamp(0, self.config.grid_size - 3)
        col = (labels[:, 1] - 1).clamp(0, self.config.grid_size - 3)
        direction = labels[:, 2]
        key = labels[:, 3]
        return (
            F.cross_entropy(row_logits, row, reduction="none")
            + F.cross_entropy(col_logits, col, reduction="none")
            + F.cross_entropy(direction_logits, direction, reduction="none")
            + F.cross_entropy(key_logits, key, reduction="none")
        ) / 4.0

    def _reward_loss(self, state: RSSMState, rewards: torch.Tensor) -> torch.Tensor:
        targets = torch.zeros_like(rewards, dtype=torch.long)
        targets = torch.where((rewards > 0.05) & (rewards < 0.8), torch.ones_like(targets), targets)
        targets = torch.where(rewards >= 0.8, torch.full_like(targets, 2), targets)
        weights = torch.tensor([1.0, 4.0, 7.0], device=rewards.device)
        return F.cross_entropy(self.reward_head(self.feature(state)), targets, weight=weights, reduction="none")

    def save_checkpoint(self, path: Path, extra: dict | None = None) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"config": asdict(self.config), "state_dict": self.state_dict(), "extra": extra or {}}, path)

    @classmethod
    def load_checkpoint(cls, path: Path, device: str | torch.device = "cpu") -> tuple["CompactRSSM", dict]:
        payload = torch.load(path, map_location=device, weights_only=False)
        model = cls(RSSMConfig(**payload["config"]))
        model.load_state_dict(payload["state_dict"])
        model.to(device).eval()
        return model, payload.get("extra", {})


def categorical_kl(q_logits: torch.Tensor, p_logits: torch.Tensor, categories: tuple[int, ...]) -> torch.Tensor:
    # Sum the KL over the factorized categorical latent variables.
    total = torch.zeros(q_logits.shape[0], device=q_logits.device)
    for q_part, p_part in zip(torch.split(q_logits, categories, dim=-1), torch.split(p_logits, categories, dim=-1)):
        q = torch.softmax(q_part, dim=-1)
        log_q = torch.log_softmax(q_part, dim=-1)
        log_p = torch.log_softmax(p_part, dim=-1)
        total = total + (q * (log_q - log_p)).sum(dim=-1)
    return total


def observation_to_tensor(observation: np.ndarray | "Image.Image", image_size: int, device: torch.device) -> torch.Tensor:
    from PIL import Image

    if isinstance(observation, Image.Image):
        array = np.asarray(observation.resize((image_size, image_size), Image.Resampling.NEAREST), dtype=np.float32) / 255.0
    else:
        array = np.asarray(observation, dtype=np.float32)
        if array.max() > 1.5:
            array = array / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).contiguous().to(device)
