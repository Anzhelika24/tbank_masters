from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wm_vlm_grid.data import collect_trajectories
from wm_vlm_grid.env import KeyGoalEnv


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "trajectories.npz")
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--horizon", type=int, default=12)
    parser.add_argument("--image-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    dataset = collect_trajectories(
        KeyGoalEnv(max_steps=args.horizon),
        episodes=args.episodes,
        horizon=args.horizon,
        image_size=args.image_size,
        seed=args.seed,
    )
    dataset.save(args.output)
    successes = int(((dataset.rewards >= 0.8) * dataset.valid).sum())
    pickups = int((((dataset.rewards > 0.05) & (dataset.rewards < 0.8)) * dataset.valid).sum())
    print(f"saved {args.output}: {args.episodes} episodes, pickups={pickups}, successes={successes}")


if __name__ == "__main__":
    main()
