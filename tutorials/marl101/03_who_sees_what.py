"""MARL 101 #3 tutorial: who sees what? CTCE vs DTDE vs CTDE on HalfCheetah 2x3.

One actor-critic script, three ways to wire it. Two agents share one robot (agent_0: back leg, agent_1: front
leg) and one team reward. The only thing that changes between the modes is what each network gets to see:

    mode   actors (used to act)                 critic (used only while learning)
    ctce   one actor sees the full state s      V(s)
    dtde   actor i sees only its o_i            V_i(o_i), one per agent
    ctde   actor i sees only its o_i            one V(s) that sees everything

    pip install gymnasium-robotics pettingzoo "gymnasium[mujoco]" torch
    python 03_who_sees_what.py ctde                          # 30 minutes, seed 0
    python 03_who_sees_what.py dtde --obsk 0 --minutes 60    # agents see only their own leg
    python 03_who_sees_what.py ctde --split 6x1              # six agents, one joint each
    python 03_who_sees_what.py ctde --resume --minutes 30    # keep training a saved run
"""
import argparse
import os
import time

import numpy as np
import torch
import torch.nn as nn
from gymnasium_robotics import mamujoco_v1

ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=["ctce", "dtde", "ctde"])
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--minutes", type=float, default=30, help="training time for this session")
ap.add_argument("--split", default="2x3", help="2x3: two agents, 3 joints each; 6x1: six agents, 1 joint each")
ap.add_argument("--obsk", type=int, default=1, help="how far each agent sees: 0 = only its own joints")
ap.add_argument("--resume", action="store_true", help="continue from the saved checkpoint")
args = ap.parse_args()
mode, seed, minutes = args.mode, args.seed, args.minutes
tag = f"{mode}_{args.split}_obsk{args.obsk}_seed{seed}"
torch.manual_seed(seed)
np.random.seed(seed)
torch.set_num_threads(1)

# --- 1. The robot: HalfCheetah split into two agents ------------------------------------------
# env.state() is the full state s (17 numbers). Each agent's own view o_i has 12 of them.
env = mamujoco_v1.parallel_env("HalfCheetah", args.split, agent_obsk=args.obsk)
agents = env.possible_agents
env.reset(seed=seed)
S_DIM = env.state().shape[0]                               # 17
O_DIM = {ag: env.observation_space(ag).shape[0] for ag in agents}
A_DIM = {ag: env.action_space(ag).shape[0] for ag in agents}


def mlp(n_in, n_out):
    return nn.Sequential(nn.Linear(n_in, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, n_out))


class Actor(nn.Module):                                    # the policy from Episodes 1 and 2
    def __init__(self, n_in, n_out):
        super().__init__()
        self.net = mlp(n_in, n_out)
        self.log_std = nn.Parameter(torch.full((n_out,), -0.5))

    def dist(self, x):
        return torch.distributions.Normal(self.net(x), self.log_std.exp())


# --- 2. Wiring: the whole difference between the three modes is in these lines ---------------
if mode == "ctce":   # one brain: sees s, moves all 6 motors. Needs s at test time too.
    actors = {"team": Actor(S_DIM, sum(A_DIM.values()))}
    critics = {"team": mlp(S_DIM, 1)}
elif mode == "dtde":  # each agent alone: own actor on o_i, own critic on o_i
    actors = {ag: Actor(O_DIM[ag], A_DIM[ag]) for ag in agents}
    critics = {ag: mlp(O_DIM[ag], 1) for ag in agents}
else:                 # ctde: own actor on o_i, but one shared critic that sees s
    actors = {ag: Actor(O_DIM[ag], A_DIM[ag]) for ag in agents}
    critics = {"team": mlp(S_DIM, 1)}

params = [p for m in list(actors.values()) + list(critics.values()) for p in m.parameters()]
opt = torch.optim.Adam(params, lr=3e-4)


def actor_input(name, o, s):
    return s if name == "team" else o[name]


def critic_input(name, o, s):
    return s if name == "team" else o[name]


# --- 3. One try: act from what each actor may see, record what each critic may see -----------
def run_one_try():
    o, _ = env.reset(seed=int(np.random.randint(1_000_000)))
    rec = {"x": {n: [] for n in actors}, "a": {n: [] for n in actors}, "c": {n: [] for n in critics}, "r": []}
    while True:
        s = torch.as_tensor(env.state(), dtype=torch.float32)
        ot = {ag: torch.as_tensor(o[ag], dtype=torch.float32) for ag in agents}
        act = {}
        for n, pi in actors.items():
            x = actor_input(n, ot, s)
            with torch.no_grad():
                a = pi.dist(x).sample()
            rec["x"][n].append(x), rec["a"][n].append(a)
            if n == "team":                                # split the 6 motors back into the two legs
                act = {ag: part.numpy() for ag, part in zip(agents, torch.split(a, list(A_DIM.values())))}
            else:
                act[n] = a.numpy()
        for n in critics:
            rec["c"][n].append(critic_input(n, ot, s))
        o, r, terminated, truncated, _ = env.step(act)
        rec["r"].append(r[agents[0]])                      # one team reward
        if terminated[agents[0]] or truncated[agents[0]]:
            return rec


# --- 4. Learning: the critic's guess V turns the score into an advantage A_t ---------------------
def advantages(rewards, values, gamma=0.99, lam=0.95):
    """GAE: A_t = sum_k (gamma*lam)^k * delta_{t+k}, delta_t = r_t + gamma*V(t+1) - V(t)."""
    adv, running = np.zeros(len(rewards)), 0.0
    for t in reversed(range(len(rewards))):
        nxt = values[t + 1] if t + 1 < len(values) else 0.0
        running = rewards[t] + gamma * nxt - values[t] + gamma * lam * running
        adv[t] = running
    return adv


start, update, steps, log = time.time(), 0, 0, []
CKPT = f"ckpt_{tag}.pt"


def save():
    torch.save({"actors": {n: m.state_dict() for n, m in actors.items()},
                "critics": {n: m.state_dict() for n, m in critics.items()},
                "opt": opt.state_dict(), "update": update, "steps": steps, "log": log}, CKPT)
    np.save(f"curve_{tag}.npy", np.array(log))


if args.resume and os.path.exists(CKPT):
    ck = torch.load(CKPT)
    for n, m in actors.items():
        m.load_state_dict(ck["actors"][n])
    for n, m in critics.items():
        m.load_state_dict(ck["critics"][n])
    opt.load_state_dict(ck["opt"])
    update, steps, log = ck["update"], ck["steps"], ck["log"]
    print(f"resumed {tag} at {steps / 1e6:.2f}M steps", flush=True)
    np.random.seed(seed + update)
last_save = time.time()
while time.time() - start < minutes * 60:
    tries = [run_one_try() for _ in range(4)]                       # 4 tries x 1,000 steps
    loss = 0.0
    for c_name, V in critics.items():
        X, ADV, RET = [], [], []
        for tr in tries:
            x = torch.stack(tr["c"][c_name])
            with torch.no_grad():
                v = V(x).squeeze(-1).numpy()
            adv = advantages(tr["r"], v)
            X.append(x), ADV.append(adv), RET.append(adv + v)
        X, RET = torch.cat(X), torch.as_tensor(np.concatenate(RET), dtype=torch.float32)
        loss = loss + 0.5 * ((V(X).squeeze(-1) - RET) ** 2).mean()  # critic: learn to predict the return
        ADV = torch.as_tensor(np.concatenate(ADV), dtype=torch.float32)
        ADV = (ADV - ADV.mean()) / (ADV.std() + 1e-8)
        # which actors learn from this critic: in dtde each agent from its own, otherwise all from the team critic
        for a_name in (actors if c_name == "team" else [c_name]):
            X_a = torch.cat([torch.stack(tr["x"][a_name]) for tr in tries])
            A_a = torch.cat([torch.stack(tr["a"][a_name]) for tr in tries])
            log_prob = actors[a_name].dist(X_a).log_prob(A_a).sum(-1)
            loss = loss - (log_prob * ADV).mean()               # actor: more of what beat the critic's guess
    opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(params, 0.5); opt.step()

    update += 1
    steps += sum(len(tr["r"]) for tr in tries)
    score = np.mean([sum(tr["r"]) for tr in tries])
    log.append((int(steps), float(score)))
    if update % 25 == 0:
        print(f"{tag}  {(time.time() - start) / 60:5.1f} min  {steps / 1e6:5.2f}M steps  score G = {score:8.1f}",
              flush=True)
    if time.time() - last_save > 300:                       # checkpoint every 5 minutes
        save(); last_save = time.time()

save()
