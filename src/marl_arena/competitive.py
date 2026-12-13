"""Competitive Team-vs-Team Arena, Round-Robin Elo Tournament, and Pitch Renderer.

Supports symmetric 2v2 team-vs-team evaluation on VMAS Football (`vmas-football-2v2`)
between ONNX policy bundles (strict per-agent CTDE/DTDE contract) and built-in
reference teams, with deterministic side-swapped matches, Elo ratings, head-to-head
win-rate matrices, and retro warm-ivory match videos.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch
from PIL import Image, ImageDraw

from marl_arena.policy import ONNXPolicyTeam, load_policy_copies
from marl_arena.tasks import TaskSpec, register_task


# ---------------------------------------------------------------------------
# Competitive task spec (for ONNX validation of a single 2-agent team)
# ---------------------------------------------------------------------------

def _dummy_comp_factory(spec: TaskSpec, render: bool):
    raise RuntimeError("Competitive tasks are evaluated via run_competitive_match().")


def _vmas_version() -> str:
    try:
        import vmas
        return f"vmas=={getattr(vmas, '__version__', 'installed')}"
    except Exception:
        return "vmas==unknown"


FOOTBALL_2V2_SPEC = TaskSpec(
    task_id="vmas-football-2v2",
    family="competitive",
    description="VMAS 2v2 Continuous Physics Soccer (Team vs. Team, symmetric obs=40, act=2)",
    max_episode_steps=300,
    agents=("agent_0", "agent_1"),
    obs_dims={"agent_0": 40, "agent_1": 40},
    action_dims={"agent_0": 2, "agent_1": 2},
    global_state_dim=80,
    factory=_dummy_comp_factory,
    version_fn=_vmas_version,
    action_low=-1.0,
    action_high=1.0,
    supports_render=True,
    metadata={"scenario": "football", "n_blue_agents": 2, "n_red_agents": 2},
)


class TeamPolicy(Protocol):
    """Unified interface for a 2-agent team playing either Blue or Red."""

    team_id: str
    name: str
    impl: str
    info_class: str
    notes: str

    def reset(self, seed: int) -> None: ...

    def act(
        self,
        obs_list: list[np.ndarray],
        *,
        is_blue: bool,
        env_state: dict[str, Any],
    ) -> list[np.ndarray]: ...


class ONNXCompetitiveTeam:
    """Wraps a validated 2-agent ONNXPolicyTeam for competitive play."""

    def __init__(
        self,
        team_id: str,
        name: str,
        policy_path: Path,
        impl: str = "Community",
        info_class: str = "CTDE",
        notes: str = "",
    ) -> None:
        copies = load_policy_copies(policy_path, FOOTBALL_2V2_SPEC)
        self._team: ONNXPolicyTeam = copies[0]
        self.team_id = team_id
        self.name = name
        self.impl = impl
        self.info_class = info_class
        self.notes = notes

    def reset(self, seed: int) -> None:
        self._team.reset(seed=seed)

    def act(
        self,
        obs_list: list[np.ndarray],
        *,
        is_blue: bool,
        env_state: dict[str, Any],
    ) -> list[np.ndarray]:
        obs_dict = {f"agent_{i}": np.asarray(obs_list[i], dtype=np.float32) for i in range(2)}
        acts_dict, _ = self._team.act(obs_dict)
        return [np.clip(acts_dict[f"agent_{i}"], -1.0, 1.0) for i in range(2)]


class VMASBuiltinAITeam:
    """Official VMAS Football scripted AI (vmas.scenarios.football.AgentPolicy) at calibrated strength."""

    def __init__(
        self,
        team_id: str,
        name: str,
        *,
        speed_strength: float = 1.0,
        decision_strength: float = 1.0,
        precision_strength: float = 1.0,
        notes: str = "",
    ) -> None:
        self.team_id = team_id
        self.name = name
        self.speed_strength = float(speed_strength)
        self.decision_strength = float(decision_strength)
        self.precision_strength = float(precision_strength)
        self.impl = "VMAS-Official"
        self.info_class = "Scripted AI"
        self.notes = notes
        self._policy = None
        self._env = None
        self._is_blue = True

    def bind_env(self, env: Any, *, is_blue: bool) -> None:
        from vmas.scenarios.football import AgentPolicy

        self._env = env
        self._is_blue = is_blue
        pol = AgentPolicy(
            team="Blue" if is_blue else "Red",
            speed_strength=self.speed_strength,
            decision_strength=self.decision_strength,
            precision_strength=self.precision_strength,
        )
        pol.plot_traj = lambda *args, **kwargs: None  # type: ignore[method-assign]
        pol.init(env.world)
        pol.reset()
        self._policy = pol

    def reset(self, seed: int) -> None:
        if self._policy is not None:
            self._policy.reset()

    def act(
        self,
        obs_list: list[np.ndarray],
        *,
        is_blue: bool,
        env_state: dict[str, Any],
    ) -> list[np.ndarray]:
        assert self._policy is not None and self._env is not None
        sc = self._env.scenario
        agents = sc.blue_agents if is_blue else sc.red_agents
        out: list[np.ndarray] = []
        for a in agents:
            self._policy.run(a, self._env.world)
            u = (a.action.u / a.action.u_multiplier_tensor.unsqueeze(0))[0]
            out.append(np.clip(u.detach().cpu().numpy().astype(np.float32), -1.0, 1.0))
        return out


class HeuristicTeam:
    """Built-in deterministic heuristic reference teams for seeding the Elo ladder."""

    def __init__(self, team_id: str, name: str, mode: str, notes: str = "") -> None:
        self.team_id = team_id
        self.name = name
        self.mode = mode
        self.impl = "Built-in"
        self.info_class = "Heuristic"
        self.notes = notes
        self._rng = np.random.default_rng(0)

    def reset(self, seed: int) -> None:
        self._rng = np.random.default_rng(int(seed))

    def act(
        self,
        obs_list: list[np.ndarray],
        *,
        is_blue: bool,
        env_state: dict[str, Any],
    ) -> list[np.ndarray]:
        if self.mode == "random":
            return [self._rng.uniform(-1.0, 1.0, size=2).astype(np.float32) for _ in range(2)]

        ball = env_state["ball"]
        my_pos = env_state["blue"] if is_blue else env_state["red"]
        goal_x = 1.5 if is_blue else -1.5
        own_goal_x = -1.5 if is_blue else 1.5
        attack_dir = 1.0 if is_blue else -1.0
        out: list[np.ndarray] = []

        for i in range(2):
            pos = my_pos[i]
            if self.mode == "chaser":
                vec = ball - pos
            elif self.mode == "striker":
                # Approach slightly behind ball relative to opponent goal, then push through
                target_goal = np.array([goal_x, 0.0], dtype=np.float32)
                to_goal = target_goal - ball
                to_goal_norm = to_goal / (np.linalg.norm(to_goal) + 1e-6)
                behind_ball = ball - to_goal_norm * 0.14
                if np.linalg.norm(pos - ball) < 0.22 and (ball[0] - pos[0]) * attack_dir > -0.02:
                    vec = target_goal - pos
                else:
                    vec = behind_ball - pos
            elif self.mode == "role_split":
                # Agent 0 = striker, Agent 1 = sweeper/defender guarding own half
                if i == 0:
                    target_goal = np.array([goal_x, 0.0], dtype=np.float32)
                    to_goal = target_goal - ball
                    to_goal_norm = to_goal / (np.linalg.norm(to_goal) + 1e-6)
                    behind_ball = ball - to_goal_norm * 0.14
                    if np.linalg.norm(pos - ball) < 0.24 and (ball[0] - pos[0]) * attack_dir > -0.02:
                        vec = target_goal - pos
                    else:
                        vec = behind_ball - pos
                else:
                    defend_pt = np.array(
                        [0.55 * own_goal_x + 0.45 * ball[0], np.clip(ball[1] * 0.75, -0.45, 0.45)],
                        dtype=np.float32,
                    )
                    if (ball[0] - own_goal_x) * attack_dir < 1.1:
                        vec = ball - pos
                    else:
                        vec = defend_pt - pos
            else:
                vec = ball - pos

            norm = float(np.linalg.norm(vec))
            cmd = (vec / max(norm, 1e-4)).astype(np.float32)
            out.append(np.clip(cmd, -1.0, 1.0))
        return out


# ---------------------------------------------------------------------------
# Retro Warm-Ivory Pitch Renderer
# ---------------------------------------------------------------------------

def render_football_frame(
    env_state: dict[str, Any],
    *,
    blue_name: str,
    red_name: str,
    blue_goals: int,
    red_goals: int,
    step: int,
    max_steps: int,
    width: int = 640,
    height: int = 368,
) -> np.ndarray:
    """Render a crisp editorial warm-ivory 2v2 soccer frame matching MARLana One."""
    img = Image.new("RGB", (width, height), (247, 246, 241))
    draw = ImageDraw.Draw(img)

    # Top HUD bar
    hud_h = 34
    draw.rectangle([0, 0, width, hud_h], fill=(238, 236, 228))
    draw.line([(0, hud_h), (width, hud_h)], fill=(208, 204, 192), width=1)
    draw.text((14, 11), f"BLUE: {blue_name}", fill=(34, 74, 74))
    score_txt = f"{blue_goals}  –  {red_goals}"
    draw.text((width // 2 - 22, 11), score_txt, fill=(8, 8, 8))
    draw.text((width - 230, 11), f"RED: {red_name}", fill=(191, 57, 40))
    draw.text((width - 72, 11), f"{step:03d}/{max_steps}", fill=(110, 108, 100))

    # Pitch mapping: x in [-1.5, 1.5], y in [-0.75, 0.75]
    pad_x, pad_y = 44, 24
    px0, py0 = pad_x, hud_h + pad_y
    px1, py1 = width - pad_x, height - pad_y
    pw, ph = px1 - px0, py1 - py0

    def to_px(pt: np.ndarray) -> tuple[int, int]:
        u = (float(pt[0]) + 1.5) / 3.0
        v = 1.0 - (float(pt[1]) + 0.75) / 1.5
        return int(px0 + u * pw), int(py0 + v * ph)

    # Pitch background & stripes
    draw.rectangle([px0, py0, px1, py1], fill=(234, 237, 226), outline=(55, 62, 58), width=2)
    n_stripes = 6
    for i in range(0, n_stripes, 2):
        sx0 = px0 + int(i * pw / n_stripes)
        sx1 = px0 + int((i + 1) * pw / n_stripes)
        draw.rectangle([sx0 + 1, py0 + 1, sx1, py1 - 1], fill=(228, 232, 220))

    # Halfway line & center circle
    cx, cy = (px0 + px1) // 2, (py0 + py1) // 2
    draw.line([(cx, py0), (cx, py1)], fill=(140, 146, 138), width=1)
    r_c = int(ph * 0.22)
    draw.ellipse([cx - r_c, cy - r_c, cx + r_c, cy + r_c], outline=(140, 146, 138), width=1)

    # Left (Blue defends) and Right (Red defends) goals
    goal_half_px = int((0.35 / 1.5) * ph * 0.5)
    draw.rectangle([px0 - 16, cy - goal_half_px, px0, cy + goal_half_px], fill=(214, 228, 226), outline=(50, 104, 104), width=2)
    draw.rectangle([px1, cy - goal_half_px, px1 + 16, cy + goal_half_px], fill=(242, 220, 215), outline=(191, 57, 40), width=2)

    # Agents (sharp square retro markers with agent index)
    r_ag = 10
    for idx, pos in enumerate(env_state["blue"]):
        x, y = to_px(pos)
        draw.rectangle([x - r_ag, y - r_ag, x + r_ag, y + r_ag], fill=(50, 104, 104), outline=(18, 42, 42), width=2)
        draw.text((x - 3, y - 5), str(idx), fill=(255, 255, 255))
    for idx, pos in enumerate(env_state["red"]):
        x, y = to_px(pos)
        draw.rectangle([x - r_ag, y - r_ag, x + r_ag, y + r_ag], fill=(191, 57, 40), outline=(92, 22, 14), width=2)
        draw.text((x - 3, y - 5), str(idx), fill=(255, 255, 255))

    # Ball
    bx, by = to_px(env_state["ball"])
    r_b = 6
    draw.rectangle([bx - r_b, by - r_b, bx + r_b, by + r_b], fill=(20, 20, 20), outline=(247, 246, 241), width=1)

    return np.asarray(img, dtype=np.uint8)


# ---------------------------------------------------------------------------
# Match Runner & Round-Robin Elo Tournament
# ---------------------------------------------------------------------------

def _extract_state(env) -> dict[str, Any]:
    sc = env.scenario
    return {
        "ball": sc.ball.state.pos[0].detach().cpu().numpy().astype(np.float32),
        "blue": [a.state.pos[0].detach().cpu().numpy().astype(np.float32) for a in sc.blue_agents],
        "red": [a.state.pos[0].detach().cpu().numpy().astype(np.float32) for a in sc.red_agents],
    }


def run_football_match(
    blue_team: TeamPolicy,
    red_team: TeamPolicy,
    *,
    seed: int = 20000,
    max_steps: int = 300,
    record_video_path: Path | None = None,
) -> dict[str, Any]:
    """Run one deterministic 2v2 VMAS Football match (full clock, kickoff reset on goal)."""
    import vmas

    torch.manual_seed(seed)
    np.random.seed(seed)
    env = vmas.make_env(
        scenario="football",
        num_envs=1,
        device="cpu",
        continuous_actions=True,
        n_blue_agents=2,
        n_red_agents=2,
        ai_red_agents=False,
        ai_blue_agents=False,
        max_steps=max_steps,
    )
    obs = env.reset()
    if hasattr(blue_team, "bind_env"):
        blue_team.bind_env(env, is_blue=True)
    if hasattr(red_team, "bind_env"):
        red_team.bind_env(env, is_blue=False)
    blue_team.reset(seed)
    red_team.reset(seed + 10_000)

    sc = env.scenario
    blue_goals = 0
    red_goals = 0
    frames: list[np.ndarray] = []

    for step in range(1, max_steps + 1):
        state = _extract_state(env)
        if record_video_path is not None:
            frames.append(
                render_football_frame(
                    state,
                    blue_name=blue_team.name,
                    red_name=red_team.name,
                    blue_goals=blue_goals,
                    red_goals=red_goals,
                    step=step,
                    max_steps=max_steps,
                )
            )

        obs_np = [o[0].detach().cpu().numpy().astype(np.float32) for o in obs]
        blue_acts = blue_team.act(obs_np[:2], is_blue=True, env_state=state)
        red_acts = red_team.act(obs_np[2:], is_blue=False, env_state=state)
        acts_t = [torch.from_numpy(np.asarray(a, dtype=np.float32)).unsqueeze(0) for a in (blue_acts + red_acts)]

        obs, rews, dones, _ = env.step(acts_t)
        sb = float(sc._sparse_reward_blue[0])
        scored = False
        if sb > 0.0:
            blue_goals += 1
            scored = True
        elif sb < 0.0:
            red_goals += 1
            scored = True

        if scored and step < max_steps:
            obs = env.reset()
            blue_team.reset(seed + step)
            red_team.reset(seed + 10_000 + step)

    if record_video_path is not None and frames:
        import imageio.v2 as imageio

        record_video_path.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(str(record_video_path), frames, fps=20, codec="libx264")

    return {
        "blue": blue_team.team_id,
        "red": red_team.team_id,
        "blue_goals": blue_goals,
        "red_goals": red_goals,
        "seed": seed,
    }


def run_round_robin_tournament(
    teams: list[TeamPolicy],
    *,
    matches_per_side: int = 4,
    max_steps: int = 300,
    video_dir: Path = Path("web/videos"),
    output_path: Path = Path("web/competitive.json"),
) -> dict[str, Any]:
    """Run a side-swapped round-robin tournament, compute Elo, and publish web/competitive.json."""
    ratings: dict[str, float] = {t.team_id: 1000.0 for t in teams}
    stats: dict[str, dict[str, Any]] = {
        t.team_id: {
            "team_id": t.team_id,
            "name": t.name,
            "impl": t.impl,
            "info_class": t.info_class,
            "notes": t.notes,
            "wins": 0,
            "draws": 0,
            "losses": 0,
            "goals_for": 0,
            "goals_against": 0,
        }
        for t in teams
    }
    h2h: dict[str, dict[str, dict[str, int]]] = {
        t.team_id: {
            o.team_id: {"wins": 0, "draws": 0, "losses": 0}
            for o in teams
            if o.team_id != t.team_id
        }
        for t in teams
    }

    match_records: list[dict[str, Any]] = []
    seed_cursor = 30000

    for i in range(len(teams)):
        for j in range(i + 1, len(teams)):
            t_a, t_b = teams[i], teams[j]
            for side_swap in (False, True):
                blue, red = (t_b, t_a) if side_swap else (t_a, t_b)
                for m_idx in range(matches_per_side):
                    res = run_football_match(blue, red, seed=seed_cursor, max_steps=max_steps)
                    seed_cursor += 1
                    bg, rg = res["blue_goals"], res["red_goals"]

                    stats[blue.team_id]["goals_for"] += bg
                    stats[blue.team_id]["goals_against"] += rg
                    stats[red.team_id]["goals_for"] += rg
                    stats[red.team_id]["goals_against"] += bg

                    if bg > rg:
                        s_blue, s_red = 1.0, 0.0
                        stats[blue.team_id]["wins"] += 1
                        stats[red.team_id]["losses"] += 1
                        h2h[blue.team_id][red.team_id]["wins"] += 1
                        h2h[red.team_id][blue.team_id]["losses"] += 1
                    elif rg > bg:
                        s_blue, s_red = 0.0, 1.0
                        stats[red.team_id]["wins"] += 1
                        stats[blue.team_id]["losses"] += 1
                        h2h[red.team_id][blue.team_id]["wins"] += 1
                        h2h[blue.team_id][red.team_id]["losses"] += 1
                    else:
                        s_blue, s_red = 0.5, 0.5
                        stats[blue.team_id]["draws"] += 1
                        stats[red.team_id]["draws"] += 1
                        h2h[blue.team_id][red.team_id]["draws"] += 1
                        h2h[red.team_id][blue.team_id]["draws"] += 1

                    # Elo update (K=32)
                    ra, rb = ratings[blue.team_id], ratings[red.team_id]
                    ea = 1.0 / (1.0 + math.pow(10.0, (rb - ra) / 400.0))
                    eb = 1.0 - ea
                    ratings[blue.team_id] = ra + 32.0 * (s_blue - ea)
                    ratings[red.team_id] = rb + 32.0 * (s_red - eb)
                    match_records.append(res)

    # Sort leaderboard by Elo
    entries: list[dict[str, Any]] = []
    for tid, st in stats.items():
        total = st["wins"] + st["draws"] + st["losses"]
        win_rate = (st["wins"] + 0.5 * st["draws"]) / max(total, 1)
        entries.append(
            {
                **st,
                "elo": round(ratings[tid], 1),
                "matches": total,
                "win_rate": round(win_rate * 100.0, 1),
                "goal_diff": st["goals_for"] - st["goals_against"],
            }
        )
    entries.sort(key=lambda e: (e["elo"], e["goal_diff"]), reverse=True)
    for rank, e in enumerate(entries, start=1):
        e["rank"] = rank

    # Record a featured match video between #1 and #2
    featured_video = None
    featured_label = None
    if len(entries) >= 2:
        by_id = {t.team_id: t for t in teams}
        top1, top2 = by_id[entries[0]["team_id"]], by_id[entries[1]["team_id"]]
        vid_rel = "videos/comp_football_featured.mp4"
        vid_path = video_dir.parent / vid_rel
        res_f = run_football_match(top1, top2, seed=31337, max_steps=max_steps, record_video_path=vid_path)
        featured_video = vid_rel
        featured_label = f"{top1.name} (Blue) {res_f['blue_goals']} – {res_f['red_goals']} {top2.name} (Red)"

    payload = {
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "task": {
            "task_id": FOOTBALL_2V2_SPEC.task_id,
            "description": FOOTBALL_2V2_SPEC.description,
            "agents_per_team": 2,
            "obs_dim": 40,
            "action_dim": 2,
            "matches_per_pair": matches_per_side * 2,
            "env_spec_version": _vmas_version(),
        },
        "featured_video": featured_video,
        "featured_label": featured_label,
        "leaderboard": entries,
        "head_to_head": h2h,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
