"""Single-agent baselines on the same MaMuJoCo bodies (not part of the benchmark suite).

`walker2d-1x6`: one agent drives all 6 Walker2d joints and observes the full 17-dim state
(gymnasium-robotics mamujoco_v1 with agent_conf=None). Used to compare against `walker2d-2x3`.
Loaded by examples/run_harl.py when MARLANA_EXTRA_TASKS=single_agent_tasks.
"""
from marl_arena.tasks import register_mamujoco_task

register_mamujoco_task(
    task_id="walker2d-1x6",
    scenario="Walker2d",
    agent_conf=None,
    obs_dims={"agent_0": 17},
    action_dims={"agent_0": 6},
    global_state_dim=17,
)
