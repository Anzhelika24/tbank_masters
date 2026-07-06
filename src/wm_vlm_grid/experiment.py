from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from statistics import mean, pstdev

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from .env import ACTION_NAMES, NUM_ACTIONS, KeyGoalEnv, State
from .planner import PlanningConfig, RandomShootingPlanner
from .rssm import CompactRSSM, observation_to_tensor
from .scorer import StateFrameScoreCache, build_scorer

TEXT_GOAL = "a blue robot carrying a yellow key is standing on the green goal in a top-down grid world"
POLICY_LABELS = {
    "random": "Случайные действия",
    "wm_reward": "RSSM по награде",
    "wm_vlm": "RSSM + CLIP",
}
POLICY_SEED_OFFSETS = {"random": 101, "wm_reward": 211, "wm_vlm": 307}


@dataclass
class SeedResult:
    policy: str
    seed: int
    episodes: int
    successes: int
    success_rate: float
    avg_return: float
    avg_steps: float


@dataclass
class AggregateResult:
    policy: str
    seeds: int
    episodes_per_seed: int
    success_rate_mean: float
    success_rate_std: float
    avg_return_mean: float
    avg_return_std: float
    avg_steps_mean: float
    avg_steps_std: float


def run_experiment(
    checkpoint: Path,
    output_dir: Path,
    seeds: list[int],
    episodes_per_seed: int = 20,
    horizon: int = 6,
    candidates: int = 4096,
    scorer_kind: str = "clip",
    clip_model: str = "openai/clip-vit-base-patch32",
    device: str | None = None,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    chosen_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if str(chosen_device).startswith("cpu"):
        torch.set_num_threads(min(4, max(1, torch.get_num_threads())))
    model, checkpoint_extra = CompactRSSM.load_checkpoint(checkpoint, chosen_device)
    env = KeyGoalEnv(max_steps=25)
    config = PlanningConfig(horizon=horizon, candidates=candidates)

    scorer = build_scorer(scorer_kind, env=env, clip_model=clip_model, device=chosen_device)
    score_cache = StateFrameScoreCache(env, scorer, TEXT_GOAL)
    vlm_probe = probe_scorer(score_cache, env)

    per_seed: list[SeedResult] = []
    demo_frames: list[Image.Image] = []
    demo_actions: list[int] = []
    demo_imagined: list[Image.Image] = []

    for policy in ("random", "wm_reward", "wm_vlm"):
        for seed in seeds:
            result, frames, actions, imagined = run_policy(
                policy=policy,
                episodes=episodes_per_seed,
                seed=seed,
                env=env,
                model=model,
                planning_config=config,
                score_cache=score_cache if policy == "wm_vlm" else None,
                capture_demo=(policy == "wm_vlm" and not demo_frames),
            )
            per_seed.append(result)
            if frames and not demo_frames:
                demo_frames, demo_actions, demo_imagined = frames, actions, imagined

    aggregate = aggregate_results(per_seed, episodes_per_seed)
    payload = {
        "task": TEXT_GOAL,
        "world_model": "neural categorical RSSM (GRU deterministic state + factorized categorical stochastic latent)",
        "checkpoint": str(checkpoint),
        "checkpoint_extra": {key: value for key, value in checkpoint_extra.items() if key != "history"},
        "scorer": scorer_kind,
        "scorer_name": getattr(scorer, "name", type(scorer).__name__),
        "scorer_metadata": getattr(scorer, "calibration_metadata", {}),
        "clip_model": clip_model if scorer_kind == "clip" else None,
        "device": chosen_device,
        "seeds": seeds,
        "episodes_per_seed": episodes_per_seed,
        "planner": {
            "base": asdict(config),
            "wm_reward": asdict(replace(config, reward_weight=1.0, vlm_weight=0.0)),
            "wm_vlm": asdict(replace(config, reward_weight=0.0, vlm_weight=2.0)),
        },
        "vlm_probe": vlm_probe,
        "per_seed": [asdict(item) for item in per_seed],
        "aggregate": [asdict(item) for item in aggregate],
    }
    write_results(output_dir, payload)
    write_visuals(output_dir, payload, demo_frames, demo_actions, demo_imagined)
    return payload


def run_policy(
    policy: str,
    episodes: int,
    seed: int,
    env: KeyGoalEnv,
    model: CompactRSSM,
    planning_config: PlanningConfig,
    score_cache: StateFrameScoreCache | None,
    capture_demo: bool,
) -> tuple[SeedResult, list[Image.Image], list[int], list[Image.Image]]:
    successes: list[bool] = []
    returns: list[float] = []
    steps: list[int] = []
    stored_frames: list[Image.Image] = []
    stored_actions: list[int] = []
    stored_imagined: list[Image.Image] = []

    for episode in range(episodes):
        observation = env.reset(seed=seed * 10_000 + episode * 53)
        rng = np.random.default_rng(seed + episode * 991 + POLICY_SEED_OFFSETS[policy])
        total_return = 0.0
        success = False
        episode_frames = [observation.copy()]
        episode_actions: list[int] = []
        first_imagined: list[Image.Image] = []

        belief = None
        planner = None
        if policy != "random":
            obs_tensor = observation_to_tensor(observation, model.config.image_size, model.device)
            belief = model.observe_initial(obs_tensor, deterministic=True)
            effective_config = planning_config
            if policy == "wm_vlm":
                effective_config = replace(planning_config, reward_weight=0.0, vlm_weight=2.0)
            elif policy == "wm_reward":
                effective_config = replace(planning_config, reward_weight=1.0, vlm_weight=0.0)
            planner = RandomShootingPlanner(
                env=env,
                model=model,
                config=effective_config,
                rng=rng,
                score_cache=score_cache,
            )

        for step in range(env.max_steps):
            if policy == "random":
                action = int(rng.integers(NUM_ACTIONS))
            else:
                assert planner is not None and belief is not None
                action = planner.act(belief)
                if capture_demo and episode == 0 and step == 0 and planner.last_sequence is not None:
                    first_imagined = make_single_imagined_rollout(model, env, belief, planner.last_sequence)

            next_observation, reward, done, info = env.step(action)
            total_return += reward
            success = bool(info.get("success", False))
            episode_frames.append(next_observation.copy())
            episode_actions.append(action)

            if belief is not None:
                next_tensor = observation_to_tensor(next_observation, model.config.image_size, model.device)
                action_tensor = torch.tensor([action], device=model.device)
                belief = model.observe_step(belief, action_tensor, next_tensor, deterministic=True)

            if done:
                steps.append(step + 1)
                break
        else:
            steps.append(env.max_steps)

        successes.append(success)
        returns.append(total_return)
        if capture_demo and (success or episode == episodes - 1):
            stored_frames = episode_frames
            stored_actions = episode_actions
            stored_imagined = first_imagined
            if success:
                capture_demo = False

    return (
        SeedResult(
            policy=policy,
            seed=seed,
            episodes=episodes,
            successes=int(sum(successes)),
            success_rate=float(np.mean(successes)),
            avg_return=float(np.mean(returns)),
            avg_steps=float(np.mean(steps)),
        ),
        stored_frames,
        stored_actions,
        stored_imagined,
    )


@torch.no_grad()
def make_single_imagined_rollout(
    model: CompactRSSM,
    env: KeyGoalEnv,
    belief,
    action_sequence: np.ndarray,
) -> list[Image.Image]:
    # Visualize the actual best candidate selected by random-shooting MPC.
    actions = torch.as_tensor(action_sequence, device=model.device, dtype=torch.long).unsqueeze(0)
    imagined = model.imagine(belief, actions, deterministic=True)
    states_by_time = imagined["states"]
    return [env.render(states[0]) for states in states_by_time]


def aggregate_results(per_seed: list[SeedResult], episodes_per_seed: int) -> list[AggregateResult]:
    output: list[AggregateResult] = []
    for policy in ("random", "wm_reward", "wm_vlm"):
        rows = [row for row in per_seed if row.policy == policy]
        output.append(
            AggregateResult(
                policy=policy,
                seeds=len(rows),
                episodes_per_seed=episodes_per_seed,
                success_rate_mean=mean(row.success_rate for row in rows),
                success_rate_std=pstdev(row.success_rate for row in rows) if len(rows) > 1 else 0.0,
                avg_return_mean=mean(row.avg_return for row in rows),
                avg_return_std=pstdev(row.avg_return for row in rows) if len(rows) > 1 else 0.0,
                avg_steps_mean=mean(row.avg_steps for row in rows),
                avg_steps_std=pstdev(row.avg_steps for row in rows) if len(rows) > 1 else 0.0,
            )
        )
    return output


def probe_scorer(score_cache: StateFrameScoreCache, env: KeyGoalEnv) -> list[dict[str, object]]:
    far_state = State(env.goal_pos[0], env.goal_pos[1], 0, False, False)
    near_goal_col = max(1, env.goal_pos[1] - 1)
    examples = [
        ("far from key", far_state),
        ("at key", State(env.key_pos[0], env.key_pos[1], 1, False, False)),
        ("key collected", State(env.key_pos[0], env.key_pos[1], 1, True, False)),
        ("with key near goal", State(env.goal_pos[0], near_goal_col, 1, True, False)),
        ("goal reached", State(env.goal_pos[0], env.goal_pos[1], 1, True, True)),
    ]
    scores = score_cache.score([state for _, state in examples])
    return [
        {"description": description, "state": state.as_tuple(), "score": float(score)}
        for (description, state), score in zip(examples, scores)
    ]


def write_results(output_dir: Path, payload: dict) -> None:
    (output_dir / "results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    with (output_dir / "results.csv").open("w", newline="", encoding="utf-8") as handle:
        fieldnames = [
            "policy", "seed", "episodes", "successes", "success_rate", "avg_return", "avg_steps"
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(payload["per_seed"])
    with (output_dir / "aggregate.csv").open("w", newline="", encoding="utf-8") as handle:
        fieldnames = list(payload["aggregate"][0].keys())
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(payload["aggregate"])


def write_visuals(
    output_dir: Path,
    payload: dict,
    demo_frames: list[Image.Image],
    demo_actions: list[int],
    demo_imagined: list[Image.Image],
) -> None:
    write_success_plot(output_dir / "success_rates.png", payload)
    write_vlm_probe_plot(output_dir / "vlm_probe.png", payload)
    if demo_frames:
        write_gif(output_dir / "trajectory_vlm.gif", demo_frames)
        write_trajectory_strip(output_dir / "trajectory_strip.png", demo_frames, demo_actions)
    if demo_imagined:
        write_image_strip(output_dir / "imagined_rollout.png", demo_imagined, "RSSM imagined future")


def write_success_plot(path: Path, payload: dict) -> None:
    import matplotlib.pyplot as plt

    labels = [POLICY_LABELS[row["policy"]] for row in payload["aggregate"]]
    means = [row["success_rate_mean"] for row in payload["aggregate"]]
    errors = [row["success_rate_std"] for row in payload["aggregate"]]
    fig = plt.figure(figsize=(7.2, 4.3))
    ax = fig.add_subplot(111)
    bars = ax.bar(labels, means, yerr=errors, capsize=5)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Доля успешных эпизодов")
    ax.set_title(f"{len(payload['seeds'])} запуска, по {payload['episodes_per_seed']} эпизодов")
    ax.grid(axis="y", alpha=0.25)
    for bar, value in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.035, f"{value:.2f}", ha="center")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def write_vlm_probe_plot(path: Path, payload: dict) -> None:
    import matplotlib.pyplot as plt

    labels = [row["description"] for row in payload["vlm_probe"]]
    values = [row["score"] for row in payload["vlm_probe"]]
    fig = plt.figure(figsize=(8.2, 4.0))
    ax = fig.add_subplot(111)
    ax.plot(range(len(values)), values, marker="o")
    ax.set_xticks(range(len(labels)), labels, rotation=18, ha="right")
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("VLM progress score")
    ax.set_title("Frozen VLM scorer sanity check")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def write_gif(path: Path, frames: list[Image.Image]) -> None:
    resized = [frame.resize((224, 224), Image.Resampling.NEAREST) for frame in frames]
    resized[0].save(path, save_all=True, append_images=resized[1:], duration=260, loop=0)


def write_trajectory_strip(path: Path, frames: list[Image.Image], actions: list[int], max_frames: int = 10) -> None:
    selected = np.linspace(0, len(frames) - 1, min(max_frames, len(frames))).astype(int).tolist()
    thumbs = [frames[index].resize((128, 128), Image.Resampling.NEAREST) for index in selected]
    canvas = Image.new("RGB", (128 * len(thumbs), 128), "white")
    for column, thumb in enumerate(thumbs):
        canvas.paste(thumb, (column * 128, 0))
    canvas.save(path)


def write_image_strip(path: Path, frames: list[Image.Image], title: str, max_frames: int = 10) -> None:
    frames = frames[:max_frames]
    thumbs = [frame.resize((128, 128), Image.Resampling.NEAREST) for frame in frames]
    canvas = Image.new("RGB", (128 * len(thumbs), 160), "white")
    draw = ImageDraw.Draw(canvas)
    font = _load_font(14)
    for index, thumb in enumerate(thumbs):
        canvas.paste(thumb, (index * 128, 32))
        draw.text((index * 128 + 7, 8), f"t+{index + 1}", fill=(20, 20, 20), font=font)
    canvas.save(path)


def _load_font(size: int) -> ImageFont.ImageFont:
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
    ):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass
    return ImageFont.load_default()
