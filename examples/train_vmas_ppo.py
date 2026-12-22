"""Batched IPPO / MAPPO for VMAS tasks: hundreds of VMAS worlds stepped as one torch batch.

VMAS is built to be vectorized, so this is far faster than train_ppo.py's one-world-per-process runner.
Networks, observation normalization, ONNX export and meta.yaml match train_ppo.py, so the output goes
through the usual `marl-arena check` / `marl-arena record` pipeline unchanged.

    uv run python examples/train_vmas_ppo.py --algo mappo --task vmas-transport --total-steps 30000000 --seeds 0,1,2 --out policies_local/vmas_transport_mappo_30M
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_ppo import ActorNet, CriticNet, ExportableNormalizedActor, ValueNorm  # noqa: E402

from marl_arena.curves import TrainingCurveLogger  # noqa: E402
from marl_arena.export import export_per_agent_onnx  # noqa: E402
from marl_arena.tasks import get_task  # noqa: E402


class TorchRMS:
    """Running mean/variance of observations (batched, torch). Frozen into the exported actor."""

    def __init__(self, dim: int) -> None:
        self.mean = torch.zeros(dim, dtype=torch.float64)
        self.var = torch.ones(dim, dtype=torch.float64)
        self.count = 1e-4

    def update(self, x: torch.Tensor) -> None:
        x = x.reshape(-1, x.shape[-1]).double()
        bm, bv, bc = x.mean(0), x.var(0, unbiased=False), x.shape[0]
        delta, tot = bm - self.mean, self.count + bc
        self.mean = self.mean + delta * bc / tot
        self.var = (self.var * self.count + bv * bc + delta ** 2 * self.count * bc / tot) / tot
        self.count = tot

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return torch.clamp((x - self.mean.float()) / torch.sqrt(self.var.float() + 1e-8), -10.0, 10.0)


def make_vmas(spec, num_envs: int, seed: int):
    import vmas

    from marl_arena.vmas_custom import resolve

    return vmas.make_env(resolve(spec.metadata["scenario"]), num_envs=num_envs, device="cpu", continuous_actions=True,
                         max_steps=None, seed=seed, **spec.metadata.get("scenario_kwargs", {}))


@torch.no_grad()
def evaluate(spec, actors, rms, episodes: int, seed: int) -> tuple[float, float]:
    """Deterministic (mean-action) team return over `episodes` parallel worlds, same as the arena's scoring."""
    env = make_vmas(spec, episodes, seed)
    obs = env.reset()
    ret = torch.zeros(episodes)
    alive = torch.ones(episodes, dtype=torch.bool)
    for _ in range(spec.max_episode_steps):
        acts = [torch.clamp(actors[i].mean(rms[i](obs[i])), spec.action_low, spec.action_high) for i in range(len(actors))]
        obs, rews, dones, _ = env.step(acts)
        ret += torch.stack(rews).mean(0) * alive
        alive &= ~dones
        if not alive.any():
            break
    return float(ret.mean()), float(ret.std())


def train_seed(args, spec, seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(args.threads)
    n, E, T = len(spec.agents), args.num_envs, args.rollout_len
    od, ad = spec.obs_dims[spec.agents[0]], spec.action_dims[spec.agents[0]]
    central = args.algo == "mappo"

    actors = [ActorNet(od, ad, args.hidden_dim) for _ in range(n)]
    for a in actors:
        a.log_std.data.fill_(args.init_log_std)
    critics = [CriticNet(od * n if central else od, args.hidden_dim) for _ in range(1 if central else n)]
    rms = [TorchRMS(od) for _ in range(n)]
    vnorm = ValueNorm()
    opt_a = [torch.optim.Adam(a.parameters(), lr=args.lr, eps=1e-5) for a in actors]
    opt_c = [torch.optim.Adam(c.parameters(), lr=args.lr, eps=1e-5) for c in critics]

    def values(nobs: torch.Tensor) -> torch.Tensor:          # nobs: (n, B, od) normalized -> (n, B) denormalized V
        if central:
            v = critics[0](nobs.permute(1, 0, 2).reshape(nobs.shape[1], -1))
            v = v.unsqueeze(0).expand(n, -1)
        else:
            v = torch.stack([critics[i](nobs[i]) for i in range(n)])
        return torch.as_tensor(vnorm.denormalize(v.numpy()))

    env = make_vmas(spec, E, seed)
    obs = torch.stack(env.reset())                             # (n, E, od)
    ep_len = torch.zeros(E, dtype=torch.long)
    steps, curve, t0 = 0, [], time.time()
    next_eval = next_snap = 0
    while True:
        if steps >= next_eval:
            m, s = evaluate(spec, actors, rms, args.eval_episodes, 10_000 + seed)
            curve.append((steps, m, s))
            print(f"  [seed={seed}] step={steps:,}/{args.total_steps:,} "
                  f"({steps / max(time.time() - t0, 1e-9):,.0f} sps)  eval_return={m:.2f} ± {s:.2f}", flush=True)
            next_eval += args.eval_every
            if args.snapshot_every and steps >= next_snap:                 # keep policies along the way for videos
                next_snap += args.snapshot_every
                snap = {ag: ExportableNormalizedActor(actors[i], rms[i].mean.numpy().copy(), rms[i].var.numpy().copy())
                        for i, ag in enumerate(spec.agents)}
                export_per_agent_onnx(snap, task_id=args.task, copy_idx=0,
                                      out_dir=args.out / "snapshots" / f"seed{seed}_step{steps:09d}")
        if steps >= args.total_steps:
            break

        buf_o = torch.zeros(T, n, E, od); buf_a = torch.zeros(T, n, E, ad); buf_lp = torch.zeros(T, n, E)
        buf_r = torch.zeros(T, n, E); buf_d = torch.zeros(T, E); buf_v = torch.zeros(T, n, E)
        for i in range(n):
            rms[i].update(obs[i])
        with torch.no_grad():
            for t in range(T):
                nobs = torch.stack([rms[i](obs[i]) for i in range(n)])
                acts, lps = zip(*[actors[i].act(nobs[i]) for i in range(n)])
                acts, lps = torch.stack(acts), torch.stack(lps)
                v = values(nobs)
                nxt, rews, dones, _ = env.step([torch.clamp(acts[i], spec.action_low, spec.action_high) for i in range(n)])
                nxt = torch.stack(nxt)
                r = torch.stack(rews).mean(0).unsqueeze(0).repeat(n, 1)   # shared team reward, one row per agent
                ep_len += 1
                trunc = (ep_len >= spec.max_episode_steps) & ~dones
                if trunc.any():                                # timeout: bootstrap from the final observation
                    fin = torch.stack([rms[i](nxt[i]) for i in range(n)])
                    r = r + args.gamma * values(fin) * trunc
                done = dones | trunc
                buf_o[t], buf_a[t], buf_lp[t], buf_v[t], buf_r[t], buf_d[t] = nobs, acts, lps, v, r, done.float()
                if done.any():
                    for k in torch.nonzero(done).flatten().tolist():
                        fresh = env.reset_at(k)                # observations of the whole batch
                    nxt = torch.stack(fresh)
                    ep_len[done] = 0
                obs = nxt
            last_v = values(torch.stack([rms[i](obs[i]) for i in range(n)]))
        steps += T * E

        # GAE on the shared team reward, per agent value head
        adv = torch.zeros(T, n, E)
        gae = torch.zeros(n, E)
        for t in reversed(range(T)):
            nv = last_v if t == T - 1 else buf_v[t + 1]
            nonterm = 1.0 - buf_d[t]
            delta = buf_r[t] + args.gamma * nv * nonterm - buf_v[t]
            gae = delta + args.gamma * args.gae_lambda * nonterm * gae
            adv[t] = gae
        ret = adv + buf_v
        vnorm.update(ret.numpy())
        ret_n = torch.as_tensor(vnorm.normalize(ret.numpy()))

        B = T * E
        idx_all = torch.randperm(B)
        mb = B // args.num_minibatches
        flat = lambda x: x.permute(1, 0, 2, *range(3, x.dim())).reshape(n, B, *x.shape[3:])  # noqa: E731
        fo, fa, flp, fadv, fret = flat(buf_o), flat(buf_a), flat(buf_lp), flat(adv), flat(ret_n)
        for _ in range(args.ppo_epochs):
            idx_all = torch.randperm(B)
            for k in range(args.num_minibatches):
                idx = idx_all[k * mb:(k + 1) * mb]
                for i in range(n):
                    a_ = fadv[i, idx]
                    a_ = (a_ - a_.mean()) / (a_.std() + 1e-8)
                    lp, ent = actors[i].evaluate(fo[i, idx], fa[i, idx])
                    ratio = torch.exp(lp - flp[i, idx])
                    loss = -torch.min(ratio * a_, torch.clamp(ratio, 1 - args.clip_eps, 1 + args.clip_eps) * a_).mean() \
                        - args.entropy_coef * ent.mean()
                    opt_a[i].zero_grad(); loss.backward()
                    torch.nn.utils.clip_grad_norm_(actors[i].parameters(), 10.0); opt_a[i].step()
                if central:
                    x = fo[:, idx].permute(1, 0, 2).reshape(len(idx), -1)
                    closs = torch.nn.functional.huber_loss(critics[0](x), fret[0, idx], delta=10.0)
                    opt_c[0].zero_grad(); closs.backward()
                    torch.nn.utils.clip_grad_norm_(critics[0].parameters(), 10.0); opt_c[0].step()
                else:
                    for i in range(n):
                        closs = torch.nn.functional.huber_loss(critics[i](fo[i, idx]), fret[i, idx], delta=10.0)
                        opt_c[i].zero_grad(); closs.backward()
                        torch.nn.utils.clip_grad_norm_(critics[i].parameters(), 10.0); opt_c[i].step()

    exportable = {ag: ExportableNormalizedActor(actors[i], rms[i].mean.numpy(), rms[i].var.numpy())
                  for i, ag in enumerate(spec.agents)}
    return exportable, curve


def main() -> None:
    p = argparse.ArgumentParser(description="Batched IPPO / MAPPO for VMAS tasks")
    p.add_argument("--algo", choices=["ippo", "mappo"], required=True)
    p.add_argument("--task", default="vmas-transport")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--total-steps", type=int, default=30_000_000)
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--num-envs", type=int, default=600)
    p.add_argument("--rollout-len", type=int, default=100)
    p.add_argument("--hidden-dim", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.9)
    p.add_argument("--clip-eps", type=float, default=0.2)
    p.add_argument("--ppo-epochs", type=int, default=4)
    p.add_argument("--num-minibatches", type=int, default=10)
    p.add_argument("--entropy-coef", type=float, default=0.0)
    p.add_argument("--init-log-std", type=float, default=0.0)
    p.add_argument("--eval-every", type=int, default=1_000_000)
    p.add_argument("--eval-episodes", type=int, default=32)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--snapshot-every", type=int, default=0,
                   help="also export ONNX policies every N steps (a multiple of --eval-every) to <out>/snapshots")
    p.add_argument("--name", default=None)
    args = p.parse_args()

    spec = get_task(args.task)
    assert spec.family == "vmas", "this trainer is for VMAS tasks"
    assert spec.is_homogeneous
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    policies = args.out / "policies"
    policies.mkdir(parents=True, exist_ok=True)
    print(f"Training {args.algo.upper()} (batched VMAS) on {args.task} | steps={args.total_steps:,} | "
          f"seeds={seeds} | num_envs={args.num_envs}", flush=True)

    curves = []
    for ci, seed in enumerate(seeds):
        exportable, c = train_seed(args, spec, seed)
        export_per_agent_onnx(exportable, task_id=args.task, out_dir=policies, copy_idx=ci)
        curves.append(c)

    log = TrainingCurveLogger()
    for k in range(min(len(c) for c in curves)):
        ms = [c[k][1] for c in curves]
        log.log(step=curves[0][k][0], return_mean=float(np.mean(ms)),
                return_std=float(np.std(ms)) if len(ms) > 1 else curves[0][k][2])
    log.save(policies / "training_curve.json")

    total = args.total_steps
    label = f"{total // 1_000_000}M" if total >= 1_000_000 else f"{total // 1000}k"
    central = args.algo == "mappo"
    meta = {
        "method_name": args.name or f"{args.algo.upper()}-{label}",
        "info_class": "CTDE" if central else "IL",
        "parameter_sharing": False,
        "declared_training_steps": total,
        "privileged_obs": "global_state" if central else "none",
        "privileged_reward": "centralized",
        "critic_type": "centralized_asym_ac" if central else "independent",
        "communication": "none",
        "regime": "on_policy",
        "tuning_mode": "fixed_suite",
        "hyperparams": {k: getattr(args, k) for k in ("lr", "hidden_dim", "num_envs", "rollout_len", "ppo_epochs",
                                                     "num_minibatches", "clip_eps", "entropy_coef", "gamma",
                                                     "gae_lambda", "init_log_std")},
        "code_link": "examples/train_vmas_ppo.py",
        "track": "track1",
        "notes": ("Batched-VMAS MAPPO: centralized critic on all observations." if central
                  else "Batched-VMAS IPPO: independent critics on own observation."),
    }
    (args.out / "meta.yaml").write_text(yaml.safe_dump(meta, sort_keys=False), encoding="utf-8")
    print(f"\nDone. Exported {len(seeds)} copies to {policies}")
    print(f"Validate: uv run marl-arena check {policies} --task {args.task}")


if __name__ == "__main__":
    main()
