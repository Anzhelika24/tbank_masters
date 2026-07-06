from pathlib import Path

from wm_vlm_grid.data import TrajectoryDataset
from wm_vlm_grid.rssm import CompactRSSM
from wm_vlm_grid.training import evaluate_world_model


ROOT = Path(__file__).resolve().parents[1]


def test_checkpoint_rollout_accuracy() -> None:
    model, _ = CompactRSSM.load_checkpoint(ROOT / "checkpoints" / "rssm.pt", "cpu")
    data = TrajectoryDataset.load(ROOT / "data" / "trajectories.npz")
    _, validation = data.split(seed=0)
    metrics = evaluate_world_model(model, validation, max_episodes=12, rollout_horizon=6)
    assert metrics["multi_step_exact_state_accuracy"] >= 0.9
