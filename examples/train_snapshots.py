"""Train an official HARL algorithm and save an ONNX policy snapshot at every evaluation.

Used for "watch it learn" videos: each snapshot is a real checkpoint from one training run,
so rendering them side by side (or as overlaid ghosts) shows genuine learning progress.

Usage:
    uv run python examples/train_snapshots.py --algo hasac --task walker2d-2x3 \
        --total-steps 500000 --snapshot-every 20000 --seed 0 --out policies_local/walker_snapshots
Output:
    <out>/snapshots/copy_<step>/agent_*.onnx   (step 0 = untrained network)
    <out>/snapshots/index.json                 [{step, eval_return}, ...]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).parent))
import run_harl  # noqa: E402  (reuses the env adapter, hooks and ONNX wrappers)

from marl_arena.export import export_per_agent_onnx  # noqa: E402
from marl_arena.tasks import get_task  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", default="hasac", choices=["hasac", "hatd3", "haddpg", "matd3"])
    ap.add_argument("--task", default="walker2d-2x3")
    ap.add_argument("--total-steps", type=int, default=500_000)
    ap.add_argument("--snapshot-every", type=int, default=20_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--eval-episodes", type=int, default=2)
    ap.add_argument("--config", type=Path, default=None, help="HARL .yaml or tuned .json (default: harl_configs/<algo>.yaml)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    run_harl._register_harl_hooks()
    from harl.runners import RUNNER_REGISTRY

    spec = get_task(args.task)
    snap_dir = args.out / "snapshots"
    snap_dir.mkdir(parents=True, exist_ok=True)
    index: list[dict] = []

    cfg_path = args.config or (Path(__file__).parent / "harl_configs" / f"{args.algo}.yaml")
    cfg = json.loads(cfg_path.read_text()) if cfg_path.suffix == ".json" else yaml.safe_load(cfg_path.read_text())
    a = cfg["algo_args"] if "algo_args" in cfg else cfg
    a["seed"]["seed_specify"] = True
    a["seed"]["seed"] = args.seed
    a["device"]["cuda"] = torch.cuda.is_available()
    a["logger"]["log_dir"] = str(args.out / "harl_logs")
    a["train"]["num_env_steps"] = args.total_steps
    a["train"]["n_rollout_threads"] = args.threads
    a["train"]["warmup_steps"] = 5_000
    a["train"]["eval_interval"] = max(1, args.snapshot_every // args.threads)
    a["eval"]["use_eval"] = True
    a["eval"]["n_eval_rollout_threads"] = 1
    a["eval"]["eval_episodes"] = args.eval_episodes

    runner = RUNNER_REGISTRY[args.algo](
        {"algo": args.algo, "env": "marl_arena", "exp_name": f"snapshots_{args.task}"},
        a, {"task_id": args.task, "state_type": "EP"},
    )

    def snapshot(step: int) -> None:
        models = {
            name: run_harl._wrap_harl_actor_for_onnx(runner.actor[i], spec.action_low, spec.action_high)
            for i, name in enumerate(spec.agents)
        }
        export_per_agent_onnx(models, task_id=args.task, out_dir=snap_dir, copy_idx=step)
        for i in range(len(spec.agents)):       # export moved the actor to CPU/eval: restore for training
            runner.actor[i].actor.to(runner.device).train()

    progress = Path(runner.run_dir) / "progress.txt"

    def last_eval() -> float | None:
        if not progress.is_file():
            return None
        lines = [ln for ln in progress.read_text().splitlines() if ln.strip()]
        return float(lines[-1].split(",")[1]) if lines else None

    orig_eval = runner.eval

    def eval_and_snapshot(step):
        orig_eval(step)
        snapshot(int(step))
        index.append({"step": int(step), "eval_return": last_eval()})
        (snap_dir / "index.json").write_text(json.dumps(index, indent=1))
        print(f"[snapshot] step={int(step):,} eval_return={index[-1]['eval_return']}", flush=True)

    runner.eval = eval_and_snapshot
    snapshot(0)
    index.append({"step": 0, "eval_return": None})
    runner.run()
    runner.close()
    print(f"Done: {len(index)} snapshots in {snap_dir}")


if __name__ == "__main__":
    main()
