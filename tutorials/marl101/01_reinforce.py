"""MARL 101 #1 tutorial: the RL loop on Walker2d, and the simplest learning rule (REINFORCE) in PyTorch.

    pip install "gymnasium[mujoco]" torch
    python 01_reinforce.py            # optional: seed, minutes (default 0, 10)
"""
import sys
import time

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
minutes = float(sys.argv[2]) if len(sys.argv) > 2 else 10
torch.manual_seed(seed)
torch.set_num_threads(1)

# --- 1. The environment: 17 numbers in, 6 motor commands out -----------------------------
env = gym.make("Walker2d-v5")
obs_dim = env.observation_space.shape[0]   # 17
act_dim = env.action_space.shape[0]        # 6


# --- 2. The policy pi(a | s): a small neural network -----------------------------------
class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(obs_dim, 64), nn.Tanh(),
                                 nn.Linear(64, 64), nn.Tanh(),
                                 nn.Linear(64, act_dim))
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.5))

    def dist(self, s):
        # The network outputs the *average* action; we add a bit of noise so the robot explores.
        return torch.distributions.Normal(self.net(s), self.log_std.exp())


pi = Policy()
opt = torch.optim.Adam(pi.parameters(), lr=3e-4)


# --- 3. One try: the loop observe -> act -> physics -> reward -----------------------------
def run_one_try(env, pi):
    states, actions, rewards = [], [], []
    s, _ = env.reset(seed=int(np.random.randint(1_000_000)))
    while True:
        s_t = torch.as_tensor(s, dtype=torch.float32)
        with torch.no_grad():
            a = pi.dist(s_t).sample()                                  # 2. the policy picks an action
        s_next, r, terminated, truncated, _ = env.step(a.numpy())     # 3. physics, 4. reward
        states.append(s_t), actions.append(a), rewards.append(r)
        s = s_next                                                     # 1. observe the new state
        if terminated or truncated:                                    # fell over, or 1,000 steps
            return states, actions, rewards


# --- 4. Learning: make actions that led to high reward more likely (REINFORCE) ------------
def rewards_to_go(rewards, gamma=0.99):
    out, running = [], 0.0
    for r in reversed(rewards):
        running = r + gamma * running
        out.append(running)
    return out[::-1]


np.random.seed(seed)
start, update = time.time(), 0
while time.time() - start < minutes * 60:
    S, A, R2G, scores = [], [], [], []
    while len(S) < 4000:                       # collect about 4,000 steps of experience
        s, a, r = run_one_try(env, pi)
        S += s; A += a; R2G += rewards_to_go(r); scores.append(sum(r))
    S, A = torch.stack(S), torch.stack(A)
    adv = torch.as_tensor(R2G, dtype=torch.float32)
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)          # better than average -> positive

    log_prob = pi.dist(S).log_prob(A).sum(-1)               # log pi(a | s)
    loss = -(log_prob * adv).mean()                         # push up good actions, push down bad ones
    opt.zero_grad(); loss.backward(); opt.step()

    update += 1
    if update % 10 == 0:
        print(f"{(time.time() - start) / 60:5.1f} min  update {update:4d}  "
              f"average score G = {np.mean(scores):7.1f}  steps per try = {len(S) / len(scores):6.1f}", flush=True)
