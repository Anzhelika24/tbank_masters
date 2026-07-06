from __future__ import annotations

import json
import random
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .data import TrajectoryDataset
from .rssm import CompactRSSM, RSSMConfig, RSSMState


class TorchTrajectoryDataset(Dataset):
    def __init__(self, data: TrajectoryDataset) -> None:
        self.data = data

    def __len__(self) -> int:
        return len(self.data.actions)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, ...]:
        observations = torch.from_numpy(self.data.observations[index]).permute(0, 3, 1, 2).float() / 255.0
        return (
            observations,
            torch.from_numpy(self.data.actions[index]).long(),
            torch.from_numpy(self.data.rewards[index]).float(),
            torch.from_numpy(self.data.dones[index]).float(),
            torch.from_numpy(self.data.valid[index]).float(),
            torch.from_numpy(self.data.states[index]).long(),
        )


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(min(4, max(1, torch.get_num_threads())))


def train_rssm(
    train_data: TrajectoryDataset,
    val_data: TrajectoryDataset,
    checkpoint_path: Path,
    metrics_path: Path,
    config: RSSMConfig | None = None,
    epochs: int = 35,
    pretrain_epochs: int = 5,
    batch_size: int = 48,
    learning_rate: float = 3e-4,
    seed: int = 0,
    device: str | None = None,
) -> tuple[CompactRSSM, dict]:
    set_seed(seed)
    chosen_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = CompactRSSM(config).to(chosen_device)
    if pretrain_epochs > 0:
        pretrain_representation(
            model, train_data, epochs=pretrain_epochs, batch_size=max(64, batch_size), learning_rate=1e-3
        )
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    train_loader = DataLoader(TorchTrajectoryDataset(train_data), batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(TorchTrajectoryDataset(val_data), batch_size=batch_size, shuffle=False, num_workers=0)

    history: list[dict[str, float]] = []
    best_val = float("inf")
    best_payload: dict | None = None

    for epoch in range(1, epochs + 1):
        model.train()
        train_metrics = _run_epoch(model, train_loader, optimizer)
        model.eval()
        with torch.no_grad():
            val_metrics = _run_epoch(model, val_loader, optimizer=None)
        row = {"epoch": epoch, **{f"train_{k}": v for k, v in train_metrics.items()}, **{f"val_{k}": v for k, v in val_metrics.items()}}
        history.append(row)
        print(
            f"epoch {epoch:03d}/{epochs} "
            f"train={train_metrics['loss']:.4f} val={val_metrics['loss']:.4f} "
            f"state={val_metrics['state']:.4f} reward={val_metrics['reward']:.4f}"
        )
        if val_metrics["loss"] < best_val:
            best_val = val_metrics["loss"]
            best_payload = {
                "epoch": epoch,
                "val_loss": best_val,
                "history": history,
                "seed": seed,
            }
            model.save_checkpoint(checkpoint_path, extra=best_payload)

    if best_payload is None:
        raise RuntimeError("training produced no checkpoint")
    model, extra = CompactRSSM.load_checkpoint(checkpoint_path, chosen_device)
    metrics = {
        "config": asdict(model.config),
        "best_epoch": extra["epoch"],
        "best_val_loss": extra["val_loss"],
        "history": history,
        "device": str(chosen_device),
        "train_episodes": len(train_data.actions),
        "val_episodes": len(val_data.actions),
    }
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return model, metrics


def pretrain_representation(
    model: CompactRSSM,
    data: TrajectoryDataset,
    epochs: int = 5,
    batch_size: int = 128,
    learning_rate: float = 1e-3,
) -> None:
    """Pretrain the pixel posterior with balanced visual-state samples.

    Padded terminal frames are excluded. Sampling weights are inverse to the
    frequency of each semantic state, preventing successful terminal states
    from dominating the visual encoder. This is only an auxiliary perception
    warm-up; action-conditioned dynamics are learned later from sequences.
    """
    observations_all = data.observations.reshape(-1, *data.observations.shape[2:])
    labels_all = data.states.reshape(-1, 5)
    valid_observations = np.concatenate(
        [np.ones((len(data.valid), 1), dtype=np.float32), data.valid], axis=1
    ).reshape(-1) > 0.5
    observations = torch.from_numpy(observations_all[valid_observations])
    labels = torch.from_numpy(labels_all[valid_observations]).long()

    state_keys = [tuple(row[:4].tolist()) for row in labels]
    counts: dict[tuple[int, ...], int] = {}
    for key in state_keys:
        counts[key] = counts.get(key, 0) + 1
    weights = torch.tensor([1.0 / counts[key] for key in state_keys], dtype=torch.float32)

    optimizer = torch.optim.Adam(
        list(model.encoder.parameters()) + list(model.posterior_image_net.parameters()),
        lr=learning_rate,
    )
    model.train()
    for epoch in range(1, epochs + 1):
        sampled = torch.multinomial(weights, num_samples=len(weights), replacement=True)
        total_loss = 0.0
        total = 0
        for start_index in range(0, len(sampled), batch_size):
            indices = sampled[start_index : start_index + batch_size]
            batch_obs = observations[indices].permute(0, 3, 1, 2).float().to(model.device) / 255.0
            batch_labels = labels[indices].to(model.device)
            embed = model.encode(batch_obs)
            logits = model.posterior_image_net(embed)
            loss = model._state_loss_from_logits(logits, batch_labels).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach().cpu()) * len(indices)
            total += len(indices)
        print(
            f"representation pretrain {epoch:02d}/{epochs} "
            f"loss={total_loss / max(1, total):.4f} states={len(counts)}"
        )


def _run_epoch(
    model: CompactRSSM,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer | None,
) -> dict[str, float]:
    totals = {name: 0.0 for name in ("loss", "image", "state", "reward", "continue", "kl")}
    examples = 0
    for batch in loader:
        observations, actions, rewards, dones, valid, states = [item.to(model.device) for item in batch]
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
        losses = model.sequence_loss(observations, actions, rewards, dones, valid, states)
        if optimizer is not None:
            losses["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 100.0)
            optimizer.step()
        batch_size = observations.shape[0]
        examples += batch_size
        for key in totals:
            totals[key] += float(losses[key].detach().cpu()) * batch_size
    return {key: value / max(1, examples) for key, value in totals.items()}


@torch.no_grad()
def evaluate_world_model(
    model: CompactRSSM,
    data: TrajectoryDataset,
    max_episodes: int = 200,
    rollout_horizon: int = 10,
) -> dict[str, float]:
    model.eval()
    count = min(max_episodes, len(data.actions))
    exact = 0
    position = 0
    direction = 0
    key = 0
    total = 0
    reward_abs_error: list[float] = []

    for episode in range(count):
        observations = torch.from_numpy(data.observations[episode]).permute(0, 3, 1, 2).float().to(model.device) / 255.0
        actions = torch.from_numpy(data.actions[episode]).long().to(model.device)
        labels = data.states[episode]
        valid = data.valid[episode]
        state = model.observe_initial(observations[0], deterministic=True)
        horizon = min(rollout_horizon, len(actions))
        for t in range(horizon):
            if valid[t] <= 0:
                break
            state = model.transition(state, actions[t : t + 1], deterministic=True)
            predicted = model.decode_discrete_states(state)[0]
            truth = labels[t + 1]
            predicted_tuple = np.asarray(predicted.as_tuple())
            exact += int(np.array_equal(predicted_tuple[:4], truth[:4]))
            position += int(np.array_equal(predicted_tuple[:2], truth[:2]))
            direction += int(predicted_tuple[2] == truth[2])
            key += int(predicted_tuple[3] == truth[3])
            expected_reward = float(model.expected_reward(state).item())
            reward_abs_error.append(abs(expected_reward - float(data.rewards[episode, t])))
            total += 1

    return {
        "multi_step_exact_state_accuracy": exact / max(1, total),
        "multi_step_position_accuracy": position / max(1, total),
        "multi_step_direction_accuracy": direction / max(1, total),
        "multi_step_key_accuracy": key / max(1, total),
        "reward_mae": float(np.mean(reward_abs_error)) if reward_abs_error else 0.0,
        "rollout_horizon": rollout_horizon,
        "evaluated_transitions": total,
    }

@torch.no_grad()
def save_reconstruction_grid(
    model: CompactRSSM,
    data: TrajectoryDataset,
    path: Path,
    columns: int = 6,
) -> None:
    """Save true RGB observations and posterior reconstructions."""
    from PIL import Image, ImageDraw, ImageFont

    model.eval()
    valid_obs = np.concatenate(
        [np.ones((len(data.valid), 1), dtype=np.float32), data.valid], axis=1
    ) > 0.5
    chosen: list[tuple[int, int]] = []
    seen: set[tuple[int, ...]] = set()
    for episode in range(len(data.actions)):
        for t in range(data.observations.shape[1]):
            if not valid_obs[episode, t]:
                continue
            key = tuple(data.states[episode, t, :4].tolist())
            if key not in seen:
                chosen.append((episode, t))
                seen.add(key)
            if len(chosen) >= columns:
                break
        if len(chosen) >= columns:
            break
    if not chosen:
        return

    thumb = 128
    label_h = 26
    canvas = Image.new("RGB", (thumb * len(chosen), label_h + 2 * thumb), "white")
    draw = ImageDraw.Draw(canvas)
    font = _font(14)
    for col, (episode, t) in enumerate(chosen):
        true_array = data.observations[episode, t]
        true_image = Image.fromarray(true_array).resize((thumb, thumb), Image.Resampling.NEAREST)
        tensor = torch.from_numpy(true_array).permute(2, 0, 1).float().to(model.device) / 255.0
        state = model.observe_initial(tensor, deterministic=True)
        reconstruction = torch.sigmoid(model.decode_image_logits(state))[0].permute(1, 2, 0).cpu().numpy()
        recon_image = Image.fromarray(np.clip(reconstruction * 255.0, 0, 255).astype(np.uint8)).resize(
            (thumb, thumb), Image.Resampling.NEAREST
        )
        x = col * thumb
        canvas.paste(true_image, (x, label_h))
        canvas.paste(recon_image, (x, label_h + thumb))
        draw.text((x + 5, 5), f"state {col + 1}", font=font, fill=(30, 30, 30))
    draw.text((5, label_h + 5), "true", font=font, fill=(15, 15, 15))
    draw.text((5, label_h + thumb + 5), "reconstruction", font=font, fill=(15, 15, 15))
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


@torch.no_grad()
def save_rollout_comparison(
    model: CompactRSSM,
    data: TrajectoryDataset,
    path: Path,
    horizon: int = 6,
) -> None:
    """Save true future frames and prior-imagined semantic frames."""
    from PIL import Image, ImageDraw
    from .env import KeyGoalEnv

    model.eval()
    episode = next(
        (idx for idx in range(len(data.actions)) if int(data.valid[idx].sum()) >= horizon),
        0,
    )
    horizon = min(horizon, int(data.valid[episode].sum()))
    if horizon <= 0:
        return
    obs0 = torch.from_numpy(data.observations[episode, 0]).permute(2, 0, 1).float().to(model.device) / 255.0
    state = model.observe_initial(obs0, deterministic=True)
    actions = torch.from_numpy(data.actions[episode, :horizon]).long().to(model.device)
    predicted_states = []
    for t in range(horizon):
        state = model.transition(state, actions[t : t + 1], deterministic=True)
        predicted_states.append(model.decode_discrete_states(state)[0])

    env = KeyGoalEnv()
    thumb = 112
    canvas = Image.new("RGB", (thumb * horizon, 2 * thumb), "white")
    for t in range(horizon):
        true_image = Image.fromarray(data.observations[episode, t + 1]).resize((thumb, thumb), Image.Resampling.NEAREST)
        imagined_image = env.render(predicted_states[t]).resize((thumb, thumb), Image.Resampling.NEAREST)
        x = t * thumb
        canvas.paste(true_image, (x, 0))
        canvas.paste(imagined_image, (x, thumb))
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def save_training_curve(metrics: dict, path: Path) -> None:
    import matplotlib.pyplot as plt

    history = metrics.get("history", [])
    if not history:
        return
    epochs = [row["epoch"] for row in history]
    train_loss = [row["train_loss"] for row in history]
    val_loss = [row["val_loss"] for row in history]
    fig = plt.figure(figsize=(6.8, 4.0))
    ax = fig.add_subplot(111)
    ax.plot(epochs, train_loss, marker="o", label="train")
    ax.plot(epochs, val_loss, marker="o", label="validation")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("RSSM loss")
    ax.set_title("World-model training")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _font(size: int):
    from PIL import ImageFont

    for candidate in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
    ):
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            pass
    return ImageFont.load_default()
