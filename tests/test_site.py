"""Tests for the generated task pages, sitemap and homepage/README injection."""

import json
import re
from pathlib import Path

from marl_arena.site import SITE_URL, build_site, takeaway


def _row(name, iqm, lo, hi, steps=500_000, **kw):
    return {
        "rank": 1, "method_name": name, "info_class": "CTDE", "iqm": iqm, "iqm_ci_low": lo, "iqm_ci_high": hi,
        "mean": iqm, "declared_training_steps": steps, "num_copies": 3, "episodes_per_copy": 16,
        "created_at": "2026-12-13T20:29:18+00:00", "code_link": "", "video_url": None, "checkpoint_url": None, **kw,
    }


def _payload(rows):
    meta = {"description": "d", "num_agents": 2, "max_episode_steps": 1000}
    return {"tasks": {"ant-2x4": meta, "hopper-3x1": meta}, "leaderboard": {"ant-2x4": rows, "hopper-3x1": []}}


def test_takeaway_matches_the_evidence():
    clear = takeaway("T", [_row("A", 500, 450, 550), _row("B", 200, 150, 250)])
    assert "A has the highest score" in clear and "overlap" not in clear and "budgets" not in clear
    close = takeaway("T", [_row("A", 500, 400, 550), _row("B", 480, 390, 560, steps=100_000)])
    assert "overlap" in close and "budgets differ" in close
    assert "No method has solved" in takeaway("T", [_row("A", 0, 0, 0), _row("B", -0.0, 0, 0)])
    assert "A and B share" in takeaway("T", [_row("A", 1, 1, 1), _row("B", 1, 1, 1), _row("C", 0.5, 0, 1)])
    assert "only method" in takeaway("T", [_row("A", 5, 4, 6)])


def test_build_site_writes_only_tasks_with_results(tmp_path: Path):
    web = tmp_path / "web"
    web.mkdir()
    (web / "index.html").write_text("<head><!-- SEO_START --><!-- SEO_END --></head><!-- TASK_LINKS_START --><!-- TASK_LINKS_END -->")
    readme = tmp_path / "README.md"
    readme.write_text("a\n<!-- RESULTS_START -->\n<!-- RESULTS_END -->\nb")
    payload = _payload([_row("A", 5, 4, 6)])
    assert build_site(payload, web, readme) == ["ant-2x4"]
    assert not (web / "tasks/hopper-3x1").exists()
    assert f"{SITE_URL}tasks/ant-2x4/" in (web / "sitemap.xml").read_text()
    assert "hopper-3x1" not in (web / "sitemap.xml").read_text()
    assert 'rel="canonical"' in (web / "index.html").read_text()
    assert "tasks/ant-2x4/" in readme.read_text()
    first = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    build_site(payload, web, readme)
    assert first == {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}


def test_submitted_text_cannot_inject_html(tmp_path: Path):
    evil = '</script><script>alert(1)</script>'
    for link in ("javascript:alert(1)", 'https://x.y/"onclick="z', "examples/../../secret"):
        build_site(_payload([_row(evil, 5, 4, 6, code_link=link)]), tmp_path)
        page = (tmp_path / "tasks/ant-2x4/index.html").read_text()
        assert "<script>alert" not in page and ">Code</a>" not in page
    for block in re.findall(r'<script type="application/ld\+json">(.*?)</script>', page, re.S):
        json.loads(block)
