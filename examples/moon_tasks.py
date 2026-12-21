"""Walker2d-2x3 on other worlds (not part of the benchmark suite; used for the "robot on every planet" Shorts).

Same robot, observations, actions and reward as `walker2d-2x3`; only gravity changes. Registers
walker2d-2x3-moon (1.62 m/s^2), walker2d-2x3-mars (3.71), walker2d-2x3-jupiter (24.79).
Loaded by examples/run_harl.py when MARLANA_EXTRA_TASKS=moon_tasks.
"""
import dataclasses

from marl_arena.tasks import get_task, register_task

GRAVITY = {"moon": 1.62, "mars": 3.71, "jupiter": 24.79}
MOON_G = GRAVITY["moon"]


def _factory(g):
    def make(spec, render):
        base = get_task("walker2d-2x3")
        env = base.factory(base, render)
        env._env.unwrapped.single_agent_env.unwrapped.model.opt.gravity[2] = -g
        return env
    return make


for _world, _g in GRAVITY.items():
    register_task(dataclasses.replace(get_task("walker2d-2x3"), task_id=f"walker2d-2x3-{_world}",
                                      description=f"MaMuJoCo Walker2d (2x3, obsk=1) on {_world} (g = {_g} m/s^2)",
                                      factory=_factory(_g)), overwrite=True)
