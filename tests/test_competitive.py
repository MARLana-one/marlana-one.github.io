"""Unit tests for the Competitive Team-vs-Team arena (VMAS Football 2v2)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from marl_arena.competitive import (
    FOOTBALL_2V2_SPEC,
    HeuristicTeam,
    ONNXCompetitiveTeam,
    VMASBuiltinAITeam,
    render_football_frame,
    run_football_match,
    run_round_robin_tournament,
)


class _DummyFootballActor(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(40, 16), nn.Tanh(), nn.Linear(16, 2), nn.Tanh())

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


def test_onnx_competitive_team_and_match(tmp_path: Path) -> None:
    policy_dir = tmp_path / "policies" / "copy_0"
    policy_dir.mkdir(parents=True)
    actor = _DummyFootballActor().eval()
    dummy = torch.zeros(1, 40, dtype=torch.float32)
    for aid in FOOTBALL_2V2_SPEC.agents:
        torch.onnx.export(
            actor,
            (dummy,),
            str(policy_dir / f"{aid}.onnx"),
            input_names=["obs"],
            output_names=["action"],
            dynamic_axes={"obs": {0: "batch"}, "action": {0: "batch"}},
            opset_version=17,
            dynamo=False,
        )

    onnx_team = ONNXCompetitiveTeam("onnx_test", "ONNX-Test", tmp_path / "policies")
    ai_team = VMASBuiltinAITeam("ai_easy", "VMAS-AI-Easy", speed_strength=0.4, decision_strength=0.4, precision_strength=0.4)
    res = run_football_match(onnx_team, ai_team, seed=42, max_steps=30)
    assert res["blue"] == "onnx_test"
    assert res["red"] == "ai_easy"
    assert isinstance(res["blue_goals"], int)
    assert isinstance(res["red_goals"], int)


def test_render_football_frame_and_tournament(tmp_path: Path) -> None:
    frame = render_football_frame(
        {
            "ball": np.array([0.0, 0.0], dtype=np.float32),
            "blue": [np.array([-0.5, 0.2], dtype=np.float32), np.array([-0.8, -0.2], dtype=np.float32)],
            "red": [np.array([0.5, 0.1], dtype=np.float32), np.array([0.8, -0.1], dtype=np.float32)],
        },
        blue_name="Blue",
        red_name="Red",
        blue_goals=1,
        red_goals=0,
        step=10,
        max_steps=300,
    )
    assert frame.shape == (368, 640, 3)
    assert frame.dtype == np.uint8

    teams = [
        HeuristicTeam("chaser", "BallChaser", "chaser"),
        HeuristicTeam("rand", "Random", "random"),
    ]
    out_json = tmp_path / "competitive.json"
    vid_dir = tmp_path / "videos"
    payload = run_round_robin_tournament(
        teams,
        matches_per_side=1,
        max_steps=20,
        video_dir=vid_dir,
        output_path=out_json,
    )
    assert out_json.exists()
    assert len(payload["leaderboard"]) == 2
    assert payload["task"]["task_id"] == "vmas-football-2v2"
    assert (tmp_path / payload["featured_video"]).exists()
