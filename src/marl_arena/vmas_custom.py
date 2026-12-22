"""Custom VMAS scenarios built on top of the stock ones.

`give_way_riley`: VMAS Give Way with a reward idea from a YouTube viewer (@RileyCummings-gv9xp):
punish the robots while they block each other nose-to-nose, and give a one-time bonus the moment
they get past each other (Orange slips by Blue). Everything else is the stock scenario.
"""

from __future__ import annotations

import torch
from vmas.scenarios.give_way import Scenario as GiveWay


class GiveWayRiley(GiveWay):
    def make_world(self, batch_dim: int, device: torch.device, **kwargs):
        self.block_penalty = kwargs.pop("block_penalty", 0.02)   # per step while stuck nose-to-nose
        self.pass_bonus = kwargs.pop("pass_bonus", 1.0)          # once, when the two get past each other
        world = super().make_world(batch_dim, device, **kwargs)
        self.passed = torch.zeros(batch_dim, dtype=torch.bool, device=device)
        self.riley_rew = torch.zeros(batch_dim, device=device)
        return world

    def reset_world_at(self, env_index: int = None):
        super().reset_world_at(env_index)
        if env_index is None:
            self.passed[:] = False
        else:
            self.passed[env_index] = False

    def reward(self, agent):
        base = super().reward(agent)
        if agent == self.world.agents[0]:
            blue, orange = self.world.agents[0], self.world.agents[-1]
            # Blue starts on the left heading right, Orange on the right heading left.
            gap = orange.state.pos[:, 0] - blue.state.pos[:, 0]
            near = torch.linalg.vector_norm(orange.state.pos - blue.state.pos, dim=1) < 2 * self.agent_radius + 0.08
            blocking = near & (gap > 0) & ~self.passed
            just_passed = (gap < 0) & ~self.passed
            self.passed |= just_passed
            self.riley_rew = -self.block_penalty * blocking.float() + self.pass_bonus * just_passed.float()
        return base + self.riley_rew


CUSTOM = {"give_way_riley": GiveWayRiley}


def resolve(name):
    """Scenario name -> what vmas.make_env accepts (a fresh instance for our own scenarios)."""
    cls = CUSTOM.get(name) if isinstance(name, str) else None
    return cls() if cls else name
