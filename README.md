# Actor-Critic Smoothness

A compact TD3 method for jointly pursuing return and temporally smooth control on `Pendulum-v1`.

The method combines the standard TD3 return objective with one adjacent-state action-consistency objective. Both actor gradients are normalized, and when they conflict only the temporal gradient is projected away from the return direction. This gives return priority without a hand-tuned smoothness weight, reward shaping, auxiliary critic losses, or test-time action filtering.

## Method

Let `g_R` be the actor gradient of the TD3 return loss and `g_T` the gradient of the temporal consistency loss

`L_T = ||pi(s_next) - pi(s)||^2`.

The update uses unit directions `u_R` and `u_T`. If `u_R dot u_T < 0`, only `u_T` is projected onto the normal plane of `u_R`; the combined direction is then rescaled by the return-gradient norm. The implementation is in [`train.py`](train.py).

## Files

- `train.py`: canonical ReLU method, training seed `20260717`.
- `experiments/train_relu_seed_20260718.py`: matching ReLU replication.
- `experiments/train_silu_seed_20260717.py`: actor-and-critic SiLU ablation.
- `experiments/train_silu_seed_20260718.py`: matching SiLU replication.
- `prepare.py`: creates the public Pendulum metadata and fixed validation seeds.
- `metric.py`: public reward, FFT spectral-smoothness, and joint score definitions.
- `RESULTS.md`: paired ReLU/SiLU measurements and interpretation.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python prepare.py
```

Run the canonical method for 100,000 environment steps:

```bash
python train.py --max_minutes 60 --run_name relu_seed_20260717
```

Run an exact SiLU ablation:

```bash
python experiments/train_silu_seed_20260717.py --max_minutes 60 --run_name silu_seed_20260717
```

Each run writes `runs/<run_name>/results.json` and evaluates one deterministic 200-step episode for each of the ten fixed validation seeds.

## Main result

Replacing every actor and critic hidden ReLU with SiLU improved reward on both training seeds, but worsened FFT action smoothness. The two-seed mean score changed from `-4.6874` with ReLU to `-32.8162` with SiLU, so SiLU is retained as a negative ablation rather than the default method. See [`RESULTS.md`](RESULTS.md).

## License

MIT
