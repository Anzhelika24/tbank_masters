from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wm_vlm_grid.data import TrajectoryDataset
from wm_vlm_grid.env import KeyGoalEnv
from wm_vlm_grid.experiment import run_policy
from wm_vlm_grid.planner import PlanningConfig
from wm_vlm_grid.rssm import CompactRSSM
from wm_vlm_grid.scorer import OracleProgressScorer, StateFrameScoreCache
from wm_vlm_grid.training import evaluate_world_model


def main() -> None:
    torch.set_num_threads(min(4, max(1, torch.get_num_threads())))
    checkpoint = ROOT / "checkpoints" / "rssm.pt"
    dataset_path = ROOT / "data" / "trajectories.npz"
    if not checkpoint.exists() or not dataset_path.exists():
        raise SystemExit("Missing included checkpoint or trajectory dataset")

    model, _ = CompactRSSM.load_checkpoint(checkpoint, "cpu")
    data = TrajectoryDataset.load(dataset_path)
    _, validation = data.split(seed=0)
    metrics = evaluate_world_model(model, validation, max_episodes=24, rollout_horizon=8)
    if metrics["multi_step_exact_state_accuracy"] < 0.90:
        raise AssertionError(f"world-model rollout accuracy is too low: {metrics}")

    env = KeyGoalEnv(max_steps=25)
    scorer = OracleProgressScorer(env)
    cache = StateFrameScoreCache(env, scorer, "debug goal")
    result, _, _, _ = run_policy(
        policy="wm_vlm",
        episodes=1,
        seed=7,
        env=env,
        model=model,
        planning_config=PlanningConfig(horizon=5, candidates=32),
        score_cache=cache,
        capture_demo=False,
    )
    if result.successes < 1:
        raise AssertionError(f"RSSM/MPC integration smoke test failed: {result}")

    print("Smoke test passed")
    print(
        "world model: exact={:.3f}, position={:.3f}, key={:.3f}; "
        "debug MPC successes={}/{}".format(
            metrics["multi_step_exact_state_accuracy"],
            metrics["multi_step_position_accuracy"],
            metrics["multi_step_key_accuracy"],
            result.successes,
            result.episodes,
        )
    )
    print("The integration check uses the deterministic diagnostic scorer.")


if __name__ == "__main__":
    main()
