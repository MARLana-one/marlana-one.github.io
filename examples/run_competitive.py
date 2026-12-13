"""Seed or run a VMAS Football 2v2 Competitive Round-Robin Elo Tournament.

Usage:
    uv run python examples/run_competitive.py
    uv run python examples/run_competitive.py --matches-per-side 4 --onnx-team "MyTeam=path/to/policies"
"""

from __future__ import annotations

import argparse
from pathlib import Path

from marl_arena.competitive import (
    HeuristicTeam,
    ONNXCompetitiveTeam,
    TeamPolicy,
    VMASBuiltinAITeam,
    run_round_robin_tournament,
)


def default_reference_teams() -> list[TeamPolicy]:
    return [
        VMASBuiltinAITeam(
            team_id="vmas_ai_pro",
            name="VMAS-AI-Pro",
            speed_strength=1.0,
            decision_strength=1.0,
            precision_strength=1.0,
            notes="Official VMAS Football AgentPolicy (speed=1.0, decision=1.0, precision=1.0).",
        ),
        VMASBuiltinAITeam(
            team_id="vmas_ai_med",
            name="VMAS-AI-Medium",
            speed_strength=0.65,
            decision_strength=0.65,
            precision_strength=0.65,
            notes="Official VMAS Football AgentPolicy (strength=0.65 calibrated anchor).",
        ),
        VMASBuiltinAITeam(
            team_id="vmas_ai_easy",
            name="VMAS-AI-Easy",
            speed_strength=0.35,
            decision_strength=0.35,
            precision_strength=0.35,
            notes="Official VMAS Football AgentPolicy (strength=0.35 calibrated anchor).",
        ),
        HeuristicTeam(
            team_id="ball_chaser",
            name="BallChaser-2v2",
            mode="chaser",
            notes="Greedy direct ball-chaser heuristic (both agents sprint toward ball).",
        ),
        HeuristicTeam(
            team_id="random_2v2",
            name="Random-2v2",
            mode="random",
            notes="Uniform random continuous actions in [-1, 1]^2 (lower-bound anchor).",
        ),
    ]


def main() -> None:
    p = argparse.ArgumentParser(description="Run VMAS Football 2v2 Round-Robin Elo Tournament.")
    p.add_argument("--matches-per-side", type=int, default=4, help="Matches per pair per side (total per pair = 2x).")
    p.add_argument("--max-steps", type=int, default=300, help="Steps per match.")
    p.add_argument(
        "--onnx-team",
        action="append",
        default=[],
        help="Optional ONNX team as 'Name=path/to/policies' (repeatable).",
    )
    p.add_argument("--out", type=Path, default=Path("web/competitive.json"))
    args = p.parse_args()

    teams: list[TeamPolicy] = default_reference_teams()
    for item in args.onnx_team:
        name, path_str = item.split("=", 1)
        tid = name.lower().replace(" ", "_").replace("-", "_")
        teams.append(
            ONNXCompetitiveTeam(
                team_id=tid,
                name=name,
                policy_path=Path(path_str),
                impl="ONNX-Verified",
                info_class="CTDE",
                notes="ONNX-verified 2-agent neural team (strict 40-dim local obs).",
            )
        )

    payload = run_round_robin_tournament(
        teams,
        matches_per_side=args.matches_per_side,
        max_steps=args.max_steps,
        output_path=args.out,
    )
    print(f"Published {args.out} ({len(payload['leaderboard'])} teams)")
    for row in payload["leaderboard"]:
        print(
            f"  #{row['rank']} {row['name']:18s} Elo={row['elo']:6.1f} "
            f"W-D-L={row['wins']}-{row['draws']}-{row['losses']} "
            f"GF/GA={row['goals_for']}/{row['goals_against']} ({row['win_rate']}%)"
        )
    print(f"Featured match: {payload['featured_label']} -> {payload['featured_video']}")


if __name__ == "__main__":
    main()
