# MARLana One

[![MARLana One](web/assets/social_card.jpg)](https://marlana-one.github.io/)

**An open benchmark and leaderboard for multi-agent reinforcement learning (MARL).** Every method runs on the same tasks and the same evaluation seeds in pinned environments, and every entry comes with a video and a downloadable policy.

[Leaderboard](https://marlana-one.github.io/) · [Results by task](https://marlana-one.github.io/tasks/) · [Methods explained](https://marlana-one.github.io/methods/) · [Robot Arena: vote on blind matchups](https://marlana-one.github.io/#arena) · [Methodology](https://marlana-one.github.io/#methodology)

## Results

<!-- RESULTS_START -->
| Task | Agents | Entries | Top entry | IQM (95% CI) |
|---|---|---|---|---|
| [HalfCheetah 2x3](https://marlana-one.github.io/tasks/halfcheetah-2x3/) | 2 | 14 | HARL-HASAC-1M | 5,880 (4,967 to 6,475) |
| [HalfCheetah 6x1](https://marlana-one.github.io/tasks/halfcheetah-6x1/) | 6 | 3 | HAPPO-500k | 1,409 (1,074 to 1,652) |
| [Ant 4x2](https://marlana-one.github.io/tasks/ant-4x2/) | 4 | 3 | IPPO-500k | 1,251 (1,080 to 1,531) |
| [Ant 2x4](https://marlana-one.github.io/tasks/ant-2x4/) | 2 | 1 | HARL-HASAC-500k | 2,504 (1,874 to 2,614) |
| [Walker2d 2x3](https://marlana-one.github.io/tasks/walker2d-2x3/) | 2 | 4 | HARL-HASAC-500k | 4,366 (3,890 to 4,568) |
| [MPE Simple Spread](https://marlana-one.github.io/tasks/mpe-simple-spread/) | 3 | 5 | HAPPO-200k | -38.6 (-42.4 to -34.8) |
| [MPE Simple Reference](https://marlana-one.github.io/tasks/mpe-simple-reference/) | 2 | 2 | IPPO-200k | -39.0 (-42.4 to -35.8) |
| [VMAS Balance](https://marlana-one.github.io/tasks/vmas-balance/) | 3 | 6 | MAPPO-Shared-200k | 38.3 (34.3 to 41.8) |
| [VMAS Transport](https://marlana-one.github.io/tasks/vmas-transport/) | 4 | 2 | None yet | 0 (0 to 0) |
| [Level-Based Foraging 8x8-2p-2f-coop](https://marlana-one.github.io/tasks/lbf-8x8-2p-2f-coop/) | 2 | 6 | MAPPO-Shared-4M | 1.00 (1.00 to 1.00) |
| [Level-Based Foraging 8x8-3p-3f](https://marlana-one.github.io/tasks/lbf-8x8-3p-3f/) | 3 | 6 | MAPPO-Shared-4M | 0.73 (0.45 to 0.96) |
<!-- RESULTS_END -->

IQM is the average of the middle half of the episode scores. Scores can't be compared between tasks, and training budgets differ between entries, so check the task page before you draw conclusions.

Methods tested so far include MAPPO, IPPO, HAPPO, HASAC, MASAC, MATD3, FACMAC and QMIX, on MaMuJoCo, MPE, VMAS and Level-Based Foraging.

## Submit a policy

Export your agents to ONNX, then use **Submit Run** on the [leaderboard](https://marlana-one.github.io/). It opens a pre-filled GitHub issue, and we evaluate your policy on the same seeds as everyone else's.

## Quickstart

The Python package and command are called `marl-arena`.

```bash
# 1. Install dependencies
uv sync

# 2. List registered tasks
uv run marl-arena tasks

# 3. Train a minimal PyTorch IPPO baseline (exports ONNX + meta.yaml + training_curve.json)
uv run python examples/train_ippo.py --task halfcheetah-2x3 --total-steps 60000 --out policies_local/ippo_60k

# 4. Validate on public seeds (same code path as evaluation)
uv run marl-arena check policies_local/ippo_60k --task halfcheetah-2x3

# 5. Evaluate, render a median-episode MP4 rollout, attach training_curve.json, and publish
uv run marl-arena record policies_local/ippo_60k --task halfcheetah-2x3 --meta policies_local/ippo_60k/meta.yaml --fast

# 6. View the local static leaderboard (curves + rollout video player)
python3 -m http.server -d web 8000
# Open http://localhost:8000
```

## Adding a New or Custom Environment

Any environment that implements the 4-method `ArenaEnv` protocol (`reset(seed)`, `step(actions)`, `render()`, `close()`) can be plugged into MARLana One with `register_task()` in `src/marl_arena/tasks.py`:

```python
from marl_arena.tasks import TaskSpec, register_task

register_task(
    TaskSpec(
        task_id="my-custom-env",
        family="custom",
        description="My custom 2-agent cooperative task",
        max_episode_steps=200,
        agents=("agent_0", "agent_1"),
        obs_dims={"agent_0": 10, "agent_1": 10},
        action_dims={"agent_0": 2, "agent_1": 2},
        global_state_dim=20,
        factory=lambda spec, render: MyCustomEnv(spec, render=render),
        version_fn=lambda: "my-custom-env==0.1.0",
        supports_render=True,
    )
)
```

Once registered, the task automatically works with `marl-arena tasks`, `check`, `eval`, `record` (including rollout video capture), `publish`, and the static leaderboard UI (including automatic env-family tabs).

## Logging Sample-Efficiency Curves

Drop `TrainingCurveLogger` into any training script:

```python
from marl_arena.curves import TrainingCurveLogger

curve = TrainingCurveLogger()
curve.log(step=0, return_mean=-2.0, return_std=0.5)
curve.log(step=50_000, return_mean=320.0, return_std=25.0)
curve.save(out_dir / "training_curve.json")
```

`marl-arena record` auto-detects `training_curve.json` (or `.csv`) inside the policy directory, computes the normalized Curve AUC, and plots it in `web/index.html`.

## Cite

```bibtex
@misc{marlanaone2026,
  title  = {MARLana One: Reproducible ONNX-Verified Benchmarks for Multi-Agent Reinforcement Learning},
  author = {{MARLana One}},
  year   = {2026},
  url    = {https://marlana-one.github.io/}
}
```

## License

The code is released under the [MIT License](LICENSE).
