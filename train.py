#!/usr/bin/env python3
"""Standard TD3 with norm-balanced temporal two-task PCGrad."""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


TRAIN_SEED = 20260717
FULL_TRAIN_STEPS = 100_000


class Actor(nn.Module):
    """Plain deterministic MLP actor used by standard TD3."""

    def __init__(self, obs_dim: int, act_dim: int, max_action: float) -> None:
        super().__init__()
        self.fc1 = nn.Linear(obs_dim, 256)
        self.fc2 = nn.Linear(256, 256)
        self.out = nn.Linear(256, act_dim)
        self.max_action = float(max_action)

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        hidden = F.relu(self.fc1(observation))
        hidden = F.relu(self.fc2(hidden))
        return self.max_action * torch.tanh(self.out(hidden))


class TwinCritic(nn.Module):
    """The two independent Q networks required by standard TD3."""

    def __init__(self, obs_dim: int, act_dim: int) -> None:
        super().__init__()
        input_dim = obs_dim + act_dim

        self.q1_fc1 = nn.Linear(input_dim, 256)
        self.q1_fc2 = nn.Linear(256, 256)
        self.q1_out = nn.Linear(256, 1)

        self.q2_fc1 = nn.Linear(input_dim, 256)
        self.q2_fc2 = nn.Linear(256, 256)
        self.q2_out = nn.Linear(256, 1)

    def forward(
        self, observation: torch.Tensor, action: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        features = torch.cat((observation, action), dim=-1)
        q1 = F.relu(self.q1_fc1(features))
        q1 = F.relu(self.q1_fc2(q1))
        q1 = self.q1_out(q1)

        q2 = F.relu(self.q2_fc1(features))
        q2 = F.relu(self.q2_fc2(q2))
        q2 = self.q2_out(q2)
        return q1, q2

    def first(self, observation: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        features = torch.cat((observation, action), dim=-1)
        q1 = F.relu(self.q1_fc1(features))
        q1 = F.relu(self.q1_fc2(q1))
        return self.q1_out(q1)


class ReplayBuffer:
    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        capacity: int,
        device: torch.device,
        rng: np.random.Generator,
    ) -> None:
        self.observations = np.empty((capacity, obs_dim), dtype=np.float32)
        self.actions = np.empty((capacity, act_dim), dtype=np.float32)
        self.next_observations = np.empty((capacity, obs_dim), dtype=np.float32)
        self.rewards = np.empty((capacity, 1), dtype=np.float32)
        self.terminated = np.empty((capacity, 1), dtype=np.float32)
        self.episode_end = np.empty((capacity, 1), dtype=np.float32)
        self.capacity = capacity
        self.device = device
        self.rng = rng
        self.position = 0
        self.size = 0

    def add(
        self,
        observation: np.ndarray,
        action: np.ndarray,
        next_observation: np.ndarray,
        reward: float,
        terminated: bool,
        episode_end: bool,
    ) -> None:
        index = self.position
        self.observations[index] = observation
        self.actions[index] = action
        self.next_observations[index] = next_observation
        self.rewards[index, 0] = reward
        self.terminated[index, 0] = float(terminated)
        self.episode_end[index, 0] = float(episode_end)
        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(
        self, batch_size: int
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        indices = self.rng.integers(0, self.size, size=batch_size)

        def tensor(array: np.ndarray) -> torch.Tensor:
            return torch.as_tensor(array[indices], device=self.device)

        return (
            tensor(self.observations),
            tensor(self.actions),
            tensor(self.next_observations),
            tensor(self.rewards),
            tensor(self.terminated),
            tensor(self.episode_end),
        )


def _flat_gradients(
    parameters: tuple[nn.Parameter, ...],
    gradients: tuple[torch.Tensor | None, ...],
) -> torch.Tensor:
    """Flatten a task gradient, treating unused parameters as exact zeros."""
    return torch.cat(
        [
            torch.zeros_like(parameter).reshape(-1)
            if gradient is None
            else gradient.detach().reshape(-1)
            for parameter, gradient in zip(parameters, gradients)
        ]
    )


def _set_two_task_pcgrad(
    parameters: tuple[nn.Parameter, ...],
    return_gradients: tuple[torch.Tensor | None, ...],
    temporal_gradients: tuple[torch.Tensor | None, ...],
) -> None:
    """Assign return-priority, norm-balanced two-task PCGrad to ``parameter.grad``.

    Active task gradients are first normalized so the temporal objective
    cannot disappear solely because its raw gradient has a smaller scale than
    the critic-derived return gradient. When their global dot product is
    negative, only the unit temporal gradient is projected off the unit return
    gradient, leaving return progress as the priority. Their mean is finally
    restored to the return gradient's norm, keeping the standard TD3 actor step
    as the scale anchor without a loss weight. An absent or all-zero objective
    contributes nothing rather than diluting the valid task gradient.
    """
    return_flat = _flat_gradients(parameters, return_gradients)
    temporal_flat = _flat_gradients(parameters, temporal_gradients)
    return_norm_sq = torch.dot(return_flat, return_flat)
    temporal_norm_sq = torch.dot(temporal_flat, temporal_flat)
    epsilon = torch.finfo(return_flat.dtype).eps
    has_return = bool(return_norm_sq.item() > 0.0)
    has_temporal = bool(temporal_norm_sq.item() > 0.0)

    if has_return and has_temporal:
        return_norm = return_norm_sq.sqrt().clamp_min(epsilon)
        temporal_norm = temporal_norm_sq.sqrt().clamp_min(epsilon)
        balanced_return = return_flat / return_norm
        balanced_temporal = temporal_flat / temporal_norm
        dot_product = torch.dot(balanced_return, balanced_temporal)
        if dot_product.item() < 0.0:
            projected_temporal = balanced_temporal - dot_product * balanced_return
        else:
            projected_temporal = balanced_temporal
        merged = 0.5 * return_norm * (balanced_return + projected_temporal)
    elif has_return:
        merged = return_flat
    elif has_temporal:
        merged = temporal_flat
    else:
        merged = torch.zeros_like(return_flat)

    offset = 0
    for parameter in parameters:
        count = parameter.numel()
        parameter.grad = merged[offset : offset + count].view_as(parameter).clone()
        offset += count


class TD3:
    """Standard TD3 with temporal PCGrad only on delayed actor updates."""

    def __init__(
        self, obs_dim: int, act_dim: int, max_action: float, device: torch.device
    ) -> None:
        self.device = device
        self.max_action = float(max_action)

        self.actor = Actor(obs_dim, act_dim, max_action).to(device)
        self.actor_target = Actor(obs_dim, act_dim, max_action).to(device)
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=3e-4)

        self.critic = TwinCritic(obs_dim, act_dim).to(device)
        self.critic_target = TwinCritic(obs_dim, act_dim).to(device)
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=3e-4)

        self.gamma = 0.99
        self.tau = 0.005
        self.policy_noise = 0.2 * self.max_action
        self.noise_clip = 0.5 * self.max_action
        self.policy_delay = 2
        self.update_count = 0

    @torch.no_grad()
    def act(self, observation: np.ndarray) -> np.ndarray:
        state = torch.as_tensor(
            observation, dtype=torch.float32, device=self.device
        ).unsqueeze(0)
        return self.actor(state).squeeze(0).cpu().numpy()

    def update(self, replay: ReplayBuffer, batch_size: int) -> None:
        state, action, next_state, reward, terminated, episode_end = replay.sample(
            batch_size
        )

        # Standard TD3 critic update: twin-Q minimum and clipped target-policy
        # smoothing. Time-limit truncation remains bootstrap-able; only true
        # environment termination cuts the Bellman target.
        with torch.no_grad():
            noise = torch.randn_like(action) * self.policy_noise
            noise.clamp_(-self.noise_clip, self.noise_clip)
            next_action = self.actor_target(next_state) + noise
            next_action.clamp_(-self.max_action, self.max_action)
            target_q1, target_q2 = self.critic_target(next_state, next_action)
            target_q = reward + (1.0 - terminated) * self.gamma * torch.minimum(
                target_q1, target_q2
            )

        current_q1, current_q2 = self.critic(state, action)
        critic_loss = F.mse_loss(current_q1, target_q) + F.mse_loss(
            current_q2, target_q
        )
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_optimizer.step()

        self.update_count += 1
        if self.update_count % self.policy_delay != 0:
            return

        # The actor has exactly two objectives and no weighting coefficient:
        # standard deterministic return and direct adjacent-state action
        # variation. Their gradients are calculated on separate graphs and
        # reconciled solely by two-task PCGrad geometry.
        actor_parameters = tuple(self.actor.parameters())
        for parameter in self.critic.parameters():
            parameter.requires_grad_(False)
        try:
            return_loss = -self.critic.first(state, self.actor(state)).mean()
            return_gradients = torch.autograd.grad(
                return_loss,
                actor_parameters,
                allow_unused=True,
            )

            nonterminal = episode_end.squeeze(-1) < 0.5
            if bool(nonterminal.any().item()):
                current_policy_action = self.actor(state[nonterminal])
                next_policy_action = self.actor(next_state[nonterminal])
                temporal_loss = (
                    (next_policy_action - current_policy_action).square().sum(dim=-1)
                ).mean()
                temporal_gradients = torch.autograd.grad(
                    temporal_loss,
                    actor_parameters,
                    allow_unused=True,
                )
            else:
                temporal_gradients = tuple(None for _ in actor_parameters)

            self.actor_optimizer.zero_grad(set_to_none=True)
            _set_two_task_pcgrad(
                actor_parameters,
                return_gradients,
                temporal_gradients,
            )
            self.actor_optimizer.step()
        finally:
            for parameter in self.critic.parameters():
                parameter.requires_grad_(True)

        with torch.no_grad():
            for online, target in zip(
                self.critic.parameters(), self.critic_target.parameters()
            ):
                target.mul_(1.0 - self.tau).add_(online, alpha=self.tau)
            for online, target in zip(
                self.actor.parameters(), self.actor_target.parameters()
            ):
                target.mul_(1.0 - self.tau).add_(online, alpha=self.tau)


def read_public_inputs() -> tuple[str, list[int]]:
    env_id = Path("data/env_id.txt").read_text(encoding="utf-8").strip()
    seed_lines = Path("data/validation_seeds.txt").read_text(
        encoding="utf-8"
    ).splitlines()
    validation_seeds = [int(line.strip()) for line in seed_lines if line.strip()]
    if not validation_seeds:
        raise RuntimeError("data/validation_seeds.txt contains no seeds")
    return env_id, validation_seeds


def train(
    env_id: str,
    agent: TD3,
    device: torch.device,
    rng: np.random.Generator,
    train_deadline: float,
    smoke: bool,
) -> int:
    env = gym.make(env_id)
    env.action_space.seed(TRAIN_SEED)
    observation, _ = env.reset(seed=TRAIN_SEED)
    observation = np.asarray(observation, dtype=np.float32)

    obs_dim = int(np.prod(env.observation_space.shape))
    act_dim = int(np.prod(env.action_space.shape))
    replay = ReplayBuffer(
        obs_dim, act_dim, FULL_TRAIN_STEPS, device=device, rng=rng
    )
    random_steps = 500 if smoke else 5_000
    max_steps = 1_500 if smoke else FULL_TRAIN_STEPS
    batch_size = 256
    completed_steps = 0

    try:
        for timestep in range(max_steps):
            if time.monotonic() >= train_deadline:
                break

            if timestep < random_steps:
                action = np.asarray(env.action_space.sample(), dtype=np.float32)
            else:
                action = agent.act(observation)
                action += rng.normal(0.0, 0.1 * agent.max_action, size=act_dim)
                action = np.clip(
                    action, env.action_space.low, env.action_space.high
                ).astype(np.float32)

            next_observation, reward, terminated, truncated, _ = env.step(action)
            next_observation = np.asarray(next_observation, dtype=np.float32)
            episode_end = bool(terminated or truncated)
            replay.add(
                observation,
                action,
                next_observation,
                float(reward),
                bool(terminated),
                episode_end,
            )
            observation = next_observation
            completed_steps = timestep + 1

            if episode_end:
                observation, _ = env.reset()
                observation = np.asarray(observation, dtype=np.float32)

            # Standard replay warmup: no critic or actor optimization occurs
            # until random exploration has populated the buffer.
            if timestep >= random_steps and replay.size >= batch_size:
                agent.update(replay, batch_size)

            if completed_steps % 10_000 == 0:
                print(f"training_steps:   {completed_steps}", flush=True)
    finally:
        env.close()

    return completed_steps


@torch.no_grad()
def evaluate_policy(
    env_id: str, agent: TD3, validation_seeds: list[int]
) -> list[dict[str, object]]:
    env = gym.make(env_id)
    agent.actor.eval()
    episodes: list[dict[str, object]] = []
    try:
        for seed in validation_seeds:
            observation, _ = env.reset(seed=seed)
            observation = np.asarray(observation, dtype=np.float32)
            episode_return = 0.0
            actions: list[list[float]] = []
            terminated = False
            truncated = False

            while not (terminated or truncated):
                # Evaluation uses the raw deterministic actor with no noise,
                # output filtering, temporal post-processing, or projection.
                action = agent.act(observation)
                action = np.clip(
                    action, env.action_space.low, env.action_space.high
                ).astype(np.float32)
                next_observation, reward, terminated, truncated, _ = env.step(action)
                actions.append([float(value) for value in action.reshape(-1)])
                episode_return += float(reward)
                observation = np.asarray(next_observation, dtype=np.float32)

            episodes.append(
                {
                    "seed": int(seed),
                    "return": float(episode_return),
                    "actions": actions,
                }
            )
    finally:
        env.close()
    return episodes


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_minutes", type=float, required=True)
    parser.add_argument("--run_name", type=str, required=True)
    args = parser.parse_args()
    if not np.isfinite(args.max_minutes) or args.max_minutes <= 0.0:
        parser.error("--max_minutes must be a positive finite number")
    run_path = Path(args.run_name)
    if (
        not args.run_name
        or run_path.name != args.run_name
        or args.run_name in {".", ".."}
    ):
        parser.error("--run_name must be a single safe path component")
    return args


def main() -> None:
    args = parse_args()
    started = time.monotonic()
    total_seconds = args.max_minutes * 60.0
    reserve_seconds = min(30.0, max(8.0, total_seconds * 0.1))
    train_deadline = started + max(0.0, total_seconds - reserve_seconds)
    smoke = args.max_minutes <= 2.01

    available_cpus = os.cpu_count() or 1
    torch.set_num_threads(max(1, min(4, available_cpus)))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    random.seed(TRAIN_SEED)
    np.random.seed(TRAIN_SEED)
    torch.manual_seed(TRAIN_SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(TRAIN_SEED)
    rng = np.random.default_rng(TRAIN_SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    env_id, validation_seeds = read_public_inputs()
    probe_env = gym.make(env_id)
    try:
        obs_dim = int(np.prod(probe_env.observation_space.shape))
        act_dim = int(np.prod(probe_env.action_space.shape))
        max_action = float(np.max(np.abs(probe_env.action_space.high)))
    finally:
        probe_env.close()

    agent = TD3(obs_dim, act_dim, max_action, device)
    completed_steps = train(
        env_id, agent, device, rng, train_deadline=train_deadline, smoke=smoke
    )
    seeds_to_evaluate = validation_seeds[:1] if smoke else validation_seeds
    episodes = evaluate_policy(env_id, agent, seeds_to_evaluate)

    artifact_path = Path("runs") / args.run_name / "results.json"
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    output = {"env_id": env_id, "backbone": "TD3", "episodes": episodes}
    with artifact_path.open("w", encoding="utf-8") as handle:
        json.dump(output, handle, allow_nan=False, separators=(",", ":"))

    peak_vram_mb = 0.0
    if device.type == "cuda":
        peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024.0**2)
    print(f"completed_steps:  {completed_steps}")
    print("---")
    print(f"artifact:         {artifact_path.as_posix()}")
    print(f"peak_vram_mb:     {peak_vram_mb:.1f}")


if __name__ == "__main__":
    main()
