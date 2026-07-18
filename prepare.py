"""
Public surface for the Gymnasium Pendulum-v1 online-RL task.

No download is needed — Pendulum-v1 ships with Gymnasium. This script only
materializes evaluation metadata under data/ so every train.py evaluates on the
same env id, the same validation seeds, and knows obs/act dims.

Runs once at bootstrap; read-only thereafter. It never names or loads any
held-out reference.
"""
import os
import sys

ENV_ID = "Pendulum-v1"

# Fixed validation seeds — one evaluation episode per seed, used in order.
# Deterministic across runs so nodes are directly comparable.
VALIDATION_SEEDS = [
    178132, 6021, 40415, 92510, 13377,
    58024, 71190, 3298, 84461, 26753,
]


def main():
    os.makedirs("data", exist_ok=True)

    try:
        import gymnasium as gym
    except ImportError as e:
        print(f"prepare: ERROR — {e}", file=sys.stderr)
        print("prepare: install with: pip install gymnasium", file=sys.stderr)
        sys.exit(1)

    # Probe the env once to record obs/act dims (and confirm it's registered).
    env = gym.make(ENV_ID)
    obs_dim = int(env.observation_space.shape[0])
    act_dim = int(env.action_space.shape[0])
    env.close()

    with open("data/env_id.txt", "w") as f:
        f.write(ENV_ID + "\n")

    with open("data/validation_seeds.txt", "w") as f:
        f.write("\n".join(str(s) for s in VALIDATION_SEEDS) + "\n")

    with open("data/obs_dim.txt", "w") as f:
        f.write(str(obs_dim) + "\n")

    with open("data/act_dim.txt", "w") as f:
        f.write(str(act_dim) + "\n")

    print(f"prepare: env_id={ENV_ID}, obs_dim={obs_dim}, act_dim={act_dim}")
    print(f"prepare: {len(VALIDATION_SEEDS)} validation seeds written")
    print(f"prepare: data/ contents: {sorted(os.listdir('data'))}")


if __name__ == "__main__":
    main()
