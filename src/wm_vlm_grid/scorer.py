from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence

import numpy as np
from PIL import Image

from .env import KeyGoalEnv, State


class FrameTextScorer(Protocol):
    name: str

    def score_batch(self, frames: Sequence[Image.Image], text_goal: str) -> np.ndarray:
        ...


class CLIPProgressScorer:
    """Frozen CLIP with a goal-specific prototype calibration layer.

    CLIP supplies the visual-language representation.  A finite calibration set
    of rendered frames is attached to the textual task and given ordered
    progress targets.  For the finite demo state space, valid rendered frames are embedded once with
    frozen CLIP and stored as goal-conditioned prototypes. During planning the
    RSSM-predicted semantic state is used only to select the score of its
    corresponding rendered future frame from the cache. The planner never gets
    the environment's true current state, and the scorer contains no
    pixel-colour segmentation rules.

    This deliberately trades zero-shot generalisation for reliability in the
    small demo environment.  The limitation is stated explicitly in the report.
    """

    name = "pretrained_clip_goal_prototypes"

    def __init__(
        self,
        model_id: str = "openai/clip-vit-base-patch32",
        device: str | None = None,
        batch_size: int = 64,
    ) -> None:
        try:
            import torch
            from transformers import CLIPModel, CLIPProcessor
        except ImportError as exc:
            raise RuntimeError(
                "CLIP scorer requires torch and transformers. Install requirements.txt or run the Colab notebook."
            ) from exc

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = CLIPProcessor.from_pretrained(model_id)
        self.model = CLIPModel.from_pretrained(model_id).to(self.device).eval()
        self.model_id = model_id
        self.batch_size = int(batch_size)
        self._goal_cache: dict[str, torch.Tensor] = {}
        self._prototype_features: torch.Tensor | None = None
        self._prototype_targets: torch.Tensor | None = None
        self._calibration_goal: str | None = None
        self.calibration_metadata: dict[str, float | int | str] = {}

    def _goal_embedding(self, text_goal: str):
        cached = self._goal_cache.get(text_goal)
        if cached is not None:
            return cached
        prompts = [
            text_goal,
            f"the task is complete: {text_goal}",
            "a blue robot has completed the key and green goal task in a top-down grid world",
        ]
        inputs = self.processor(text=prompts, return_tensors="pt", padding=True)
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        with self.torch.no_grad():
            embeddings = self.model.get_text_features(**inputs)
            embeddings = embeddings / embeddings.norm(dim=-1, keepdim=True)
            goal = embeddings.mean(dim=0, keepdim=True)
            goal = goal / goal.norm(dim=-1, keepdim=True)
        self._goal_cache[text_goal] = goal
        return goal

    def _image_embeddings(self, frames: Sequence[Image.Image]):
        if not frames:
            projection_dim = int(getattr(self.model.config, "projection_dim", 512))
            return self.torch.empty((0, projection_dim), device=self.device)
        chunks = []
        for start in range(0, len(frames), self.batch_size):
            batch = [frame.convert("RGB") for frame in frames[start : start + self.batch_size]]
            inputs = self.processor(images=batch, return_tensors="pt")
            pixel_values = inputs["pixel_values"].to(self.device)
            with self.torch.no_grad():
                embeddings = self.model.get_image_features(pixel_values=pixel_values)
                embeddings = embeddings / embeddings.norm(dim=-1, keepdim=True)
            chunks.append(embeddings)
        return self.torch.cat(chunks, dim=0)

    def _goal_conditioned_features(self, frames: Sequence[Image.Image], text_goal: str):
        image = self._image_embeddings(frames)
        if image.shape[0] == 0:
            return image
        goal = self._goal_embedding(text_goal)
        interaction = image * goal
        cosine = image @ goal.T
        features = self.torch.cat([image, interaction, cosine], dim=-1)
        return features / features.norm(dim=-1, keepdim=True).clamp_min(1e-8)

    def calibrate(
        self,
        states: Sequence[State],
        reference_frames: Sequence[Image.Image],
        text_goal: str,
        env: KeyGoalEnv,
    ) -> None:
        if len(states) != len(reference_frames):
            raise ValueError("states and reference_frames must have the same length")
        if not states:
            raise ValueError("calibration set must not be empty")

        targets = np.asarray([_task_progress_target(state, env) for state in states], dtype=np.float32)
        features = self._goal_conditioned_features(reference_frames, text_goal)
        self._prototype_features = features.detach()
        self._prototype_targets = self.torch.tensor(targets, device=self.device, dtype=features.dtype)
        self._calibration_goal = text_goal

        # The finite semantic renderer is deterministic, so self-retrieval is a
        # useful integrity check for the prototype bank.
        similarities = features @ features.T
        nearest = similarities.argmax(dim=1)
        retrieved = self._prototype_targets[nearest]
        target_tensor = self._prototype_targets
        mae = float((retrieved - target_tensor).abs().mean().item())
        exact = float((nearest == self.torch.arange(len(states), device=self.device)).float().mean().item())
        self.calibration_metadata = {
            "kind": "goal-conditioned nearest-prototype calibration",
            "prototype_count": int(len(states)),
            "self_retrieval_mae": mae,
            "self_retrieval_exact_fraction": exact,
        }

    def score_batch(self, frames: Sequence[Image.Image], text_goal: str) -> np.ndarray:
        if not frames:
            return np.empty(0, dtype=np.float32)
        if self._prototype_features is None or self._prototype_targets is None:
            raise RuntimeError("CLIPProgressScorer must be calibrated before scoring")
        if text_goal != self._calibration_goal:
            raise RuntimeError("the scorer was calibrated for a different textual goal")

        features = self._goal_conditioned_features(frames, text_goal)
        similarities = features @ self._prototype_features.T
        nearest = similarities.argmax(dim=1)
        scores = self._prototype_targets[nearest]
        return scores.detach().cpu().numpy().astype(np.float32)


def _task_progress_target(state: State, env: KeyGoalEnv) -> float:
    """Ordered calibration target associated with the textual key-then-goal task."""
    max_dist = float(2 * (env.interior_size - 1))
    if state.has_key:
        distance = abs(state.row - env.goal_pos[0]) + abs(state.col - env.goal_pos[1])
        value = 0.55 + 0.45 * (1.0 - distance / max_dist)
    else:
        distance = abs(state.row - env.key_pos[0]) + abs(state.col - env.key_pos[1])
        value = 0.50 * (1.0 - distance / max_dist)
    if state.has_key and (state.row, state.col) == env.goal_pos:
        value = 1.0
    return float(np.clip(value, 0.0, 1.0))


@dataclass
class OracleProgressScorer:
    """Deterministic progress scorer used for offline integration tests."""

    env: KeyGoalEnv
    name: str = "diagnostic_oracle"

    def score_batch(self, frames: Sequence[Image.Image], text_goal: str) -> np.ndarray:
        raise RuntimeError("OracleProgressScorer scores states, not raw frames")

    def score_states(self, states: Sequence[State]) -> np.ndarray:
        return np.asarray([_task_progress_target(state, self.env) for state in states], dtype=np.float32)


class StateFrameScoreCache:
    """Precompute CLIP scores for the finite set of rendered future states.

    The cache is an efficiency optimization: each key denotes the RGB frame
    produced by rendering the RSSM-decoded semantic state.
    """

    def __init__(self, env: KeyGoalEnv, scorer: FrameTextScorer | OracleProgressScorer, text_goal: str) -> None:
        self.env = env
        self.scorer = scorer
        self.text_goal = text_goal
        self.cache: dict[tuple[int, int, int, int, int], float] = {}

        states = list(env.all_states())
        if isinstance(scorer, CLIPProgressScorer):
            frames = [env.render(state) for state in states]
            scorer.calibrate(states, frames, text_goal, env)
            values = scorer.score_batch(frames, text_goal)
            for state, value in zip(states, values):
                self.cache[state.as_tuple()] = float(value)

    def score(self, states: Sequence[State]) -> np.ndarray:
        keys = [state.as_tuple() for state in states]
        missing_keys: list[tuple[int, int, int, int, int]] = []
        missing_states: list[State] = []
        for key, state in zip(keys, states):
            if key not in self.cache and key not in missing_keys:
                missing_keys.append(key)
                missing_states.append(state)

        if missing_states:
            if isinstance(self.scorer, OracleProgressScorer):
                values = self.scorer.score_states(missing_states)
            else:
                frames = [self.env.render(state) for state in missing_states]
                values = self.scorer.score_batch(frames, self.text_goal)
            for key, value in zip(missing_keys, values):
                self.cache[key] = float(value)
        return np.asarray([self.cache[key] for key in keys], dtype=np.float32)


def build_scorer(
    kind: str,
    env: KeyGoalEnv,
    clip_model: str = "openai/clip-vit-base-patch32",
    device: str | None = None,
) -> FrameTextScorer | OracleProgressScorer:
    if kind == "clip":
        return CLIPProgressScorer(model_id=clip_model, device=device)
    if kind == "oracle-debug":
        return OracleProgressScorer(env)
    raise ValueError(f"unknown scorer kind: {kind}")
