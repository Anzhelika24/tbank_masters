from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wm_vlm_grid.data import TrajectoryDataset
from wm_vlm_grid.rssm import RSSMConfig
from wm_vlm_grid.training import (
    evaluate_world_model,
    save_reconstruction_grid,
    save_rollout_comparison,
    save_training_curve,
    train_rssm,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train compact neural RSSM")
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "trajectories.npz")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints" / "rssm.pt")
    parser.add_argument("--metrics", type=Path, default=ROOT / "outputs" / "training_metrics.json")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--pretrain-epochs", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    dataset = TrajectoryDataset.load(args.data)
    train_data, val_data = dataset.split(seed=args.seed)
    model, metrics = train_rssm(
        train_data,
        val_data,
        checkpoint_path=args.checkpoint,
        metrics_path=args.metrics,
        config=RSSMConfig(image_size=dataset.observations.shape[2]),
        epochs=args.epochs,
        pretrain_epochs=args.pretrain_epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        seed=args.seed,
        device=args.device,
    )
    rollout_metrics = evaluate_world_model(model, val_data)
    metrics["rollout"] = rollout_metrics
    args.metrics.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    output_dir = args.metrics.parent
    save_training_curve(metrics, output_dir / "training_curve.png")
    save_reconstruction_grid(model, val_data, output_dir / "reconstructions.png")
    save_rollout_comparison(model, val_data, output_dir / "world_model_rollout.png")
    print(json.dumps(rollout_metrics, indent=2))


if __name__ == "__main__":
    main()
