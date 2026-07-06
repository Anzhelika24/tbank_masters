from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(command: list[str]) -> None:
    print("\n$", " ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="End-to-end RSSM + VLM demo")
    parser.add_argument("--debug", action="store_true", help="small offline run with oracle scorer")
    args = parser.parse_args()
    python = sys.executable
    if args.debug:
        run([python, "scripts/collect_data.py", "--episodes", "180", "--horizon", "12"])
        run([python, "scripts/train_world_model.py", "--epochs", "10", "--batch-size", "32"])
        run([
            python, "scripts/run_experiment.py", "--scorer", "oracle-debug", "--seeds", "7",
            "--episodes", "3", "--horizon", "5", "--candidates", "64", "--output-dir", "outputs_debug",
        ])
        print("Diagnostic run completed.")
    else:
        run([python, "scripts/collect_data.py"])
        run([python, "scripts/train_world_model.py"])
        run([python, "scripts/run_experiment.py", "--scorer", "clip"])
        run([python, "scripts/make_report.py"])


if __name__ == "__main__":
    main()
