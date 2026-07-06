from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wm_vlm_grid.experiment import run_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Random, RSSM MPC, and RSSM+VLM MPC")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints" / "rssm.pt")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 17, 27])
    parser.add_argument("--episodes", type=int, default=20, help="episodes per seed")
    parser.add_argument("--horizon", type=int, default=6)
    parser.add_argument("--candidates", type=int, default=4096)
    parser.add_argument("--scorer", choices=["clip", "oracle-debug"], default="clip")
    parser.add_argument("--clip-model", default="openai/clip-vit-base-patch32")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    payload = run_experiment(
        checkpoint=args.checkpoint,
        output_dir=args.output_dir,
        seeds=args.seeds,
        episodes_per_seed=args.episodes,
        horizon=args.horizon,
        candidates=args.candidates,
        scorer_kind=args.scorer,
        clip_model=args.clip_model,
        device=args.device,
    )
    for row in payload["aggregate"]:
        print(
            f"{row['policy']:>9}: success={row['success_rate_mean']:.3f} +/- {row['success_rate_std']:.3f}, "
            f"return={row['avg_return_mean']:.3f}"
        )


if __name__ == "__main__":
    main()
