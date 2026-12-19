"""MARL 101 #2 tutorial: one robot, two brains. Two REINFORCE policies on Walker2d 2x3, one per leg.

Each policy sees only its own observation o_i (12 of the 17 numbers) and both get the same team reward.
Compare with 01_reinforce.py: the only changes are marked "NEW".

    pip install gymnasium-robotics pettingzoo "gymnasium[mujoco]" torch
    python 02_two_brains.py            # optional: seed, minutes (default 0, 120: about 40 million steps)
"""
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from gymnasium_robotics import mamujoco_v1

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
minutes = float(sys.argv[2]) if len(sys.argv) > 2 else 120
torch.manual_seed(seed)
torch.set_num_threads(1)

# --- 1. NEW: the same walker, split into two agents -----------------------------------------
# agent_0 drives the right leg (3 motors), agent_1 the left leg (3 motors).
# agent_obsk=1: each agent sees its own joints, the joints next to them, and the torso. 12 numbers.
env = mamujoco_v1.parallel_env("Walker2d", "2x3", agent_obsk=1)
agents = env.possible_agents                                  # ["agent_0", "agent_1"]


# --- 2. The policy, unchanged. NEW: one copy per agent ----------------------------------------
class Policy(nn.Module):
    def __init__(self, obs_dim, act_dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(obs_dim, 64), nn.Tanh(),
                                 nn.Linear(64, 64), nn.Tanh(),
                                 nn.Linear(64, act_dim))
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.5))

    def dist(self, o):
        return torch.distributions.Normal(self.net(o), self.log_std.exp())


pi = {ag: Policy(env.observation_space(ag).shape[0], env.action_space(ag).shape[0]) for ag in agents}
opt = {ag: torch.optim.Adam(pi[ag].parameters(), lr=3e-4) for ag in agents}


# --- 3. One try. NEW: each agent acts on its own o_i; both get the same reward r -------------
def run_one_try(env, pi, off=None):
    obs = {ag: [] for ag in agents}
    acts = {ag: [] for ag in agents}
    rewards = []
    o, _ = env.reset(seed=int(np.random.randint(1_000_000)))
    while True:
        a = {}
        for ag in agents:
            o_t = torch.as_tensor(o[ag], dtype=torch.float32)
            with torch.no_grad():
                a[ag] = pi[ag].dist(o_t).sample()                     # a_i = pi_i(o_i)
            if ag == off:
                a[ag] = torch.zeros_like(a[ag])                       # switch this agent's motors off
            obs[ag].append(o_t), acts[ag].append(a[ag])
        o, r, terminated, truncated, _ = env.step({ag: a[ag].numpy() for ag in agents})
        rewards.append(r[agents[0]])                                  # the team reward, same for both
        if terminated[agents[0]] or truncated[agents[0]]:
            return obs, acts, rewards


# --- 4. Learning: REINFORCE, unchanged. NEW: each agent updates its own policy ---------------
def rewards_to_go(rewards, gamma=0.99):
    out, running = [], 0.0
    for r in reversed(rewards):
        running = r + gamma * running
        out.append(running)
    return out[::-1]


np.random.seed(seed)
start, update = time.time(), 0
while time.time() - start < minutes * 60:
    O = {ag: [] for ag in agents}
    A = {ag: [] for ag in agents}
    R2G, scores = [], []
    while len(R2G) < 4000:
        o, a, r = run_one_try(env, pi)
        for ag in agents:
            O[ag] += o[ag]; A[ag] += a[ag]
        R2G += rewards_to_go(r); scores.append(sum(r))
    adv = torch.as_tensor(R2G, dtype=torch.float32)
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)          # same advantage for both: one shared G

    for ag in agents:                                       # two separate updates, no shared weights
        log_prob = pi[ag].dist(torch.stack(O[ag])).log_prob(torch.stack(A[ag])).sum(-1)
        loss = -(log_prob * adv).mean()
        opt[ag].zero_grad(); loss.backward(); opt[ag].step()

    update += 1
    if update % 10 == 0:
        print(f"{(time.time() - start) / 60:5.1f} min  update {update:4d}  "
              f"average score G = {np.mean(scores):7.1f}  steps per try = {len(R2G) / len(scores):6.1f}", flush=True)


# --- 5. NEW: the switch-off test from the video ------------------------------------------------
for off in [None, "agent_0", "agent_1"]:
    tries = [run_one_try(env, pi, off=off)[2] for _ in range(20)]
    label = {None: "both on", "agent_0": "right leg (blue) off", "agent_1": "left leg (orange) off"}[off]
    print(f"{label:22s} average G = {np.mean([sum(t) for t in tries]):7.1f}  "
          f"steps per try = {np.mean([len(t) for t in tries]):6.1f}")

torch.save({ag: pi[ag].state_dict() for ag in agents}, f"two_brains_seed{seed}.pt")   # keep the trained pair
