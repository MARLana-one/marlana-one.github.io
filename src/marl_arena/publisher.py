"""Static leaderboard JSON publisher (aggregates, curves, and video links)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from marl_arena.site import build_site
from marl_arena.store import LocalRunStore
from marl_arena.tasks import TASKS


def build_leaderboard_payload(store: LocalRunStore) -> dict[str, Any]:
    """Assemble the static leaderboard JSON payload from stored runs."""
    runs = store.list_runs()
    entries_by_task: dict[str, list[dict[str, Any]]] = {tid: [] for tid in TASKS}

    for run in runs:
        ev = run.evaluation
        task_id = ev["task_id"]
        summary = ev["summary"]
        copies = ev.get("copies", [])
        max_p95_ms = max((c.get("bench_p95_ms", 0.0) for c in copies), default=0.0)
        is_recurrent = any(c.get("is_recurrent", False) for c in copies)
        curve = run.training_curve

        entry = {
            "run_id": run.run_id,
            "created_at": run.created_at,
            "task_id": task_id,
            "method_name": run.meta.method_name,
            "info_class": "DTDE" if (run.meta.info_class or "DTDE") == "IL" else (run.meta.info_class or "DTDE"),
            "model_based": bool(getattr(run.meta, "model_based", False)),
            "parameter_sharing": bool(
                any(c.get("is_shared", False) for c in copies)
                if copies
                else (run.meta.parameter_sharing or False)
            ),
            "declared_training_steps": int(
                run.meta.declared_training_steps
                if run.meta.declared_training_steps is not None
                else (curve.get("max_step", 0) if isinstance(curve, dict) else 0)
            ),
            "privileged_obs": run.meta.privileged_obs,
            "privileged_reward": run.meta.privileged_reward,
            "critic_type": run.meta.critic_type,
            "communication": run.meta.communication,
            "regime": run.meta.regime,
            "tuning_mode": run.meta.tuning_mode,
            "hyperparams": run.meta.hyperparams,
            "train_wall_time_s": getattr(run.meta, "train_wall_time_s", None),
            "train_hardware": getattr(run.meta, "train_hardware", None),
            "track": run.meta.track,
            "code_link": run.meta.code_link,
            "notes": run.meta.notes,
            "is_recurrent": is_recurrent,
            "env_spec_version": ev.get("env_spec_version", ""),
            "bench_p95_ms": round(max_p95_ms, 3),
            # Public aggregates only (no per-episode returns)
            "iqm": round(float(summary["iqm"]), 3),
            "iqm_ci_low": round(float(summary["iqm_ci_low"]), 3),
            "iqm_ci_high": round(float(summary["iqm_ci_high"]), 3),
            "mean": round(float(summary["mean"]), 3),
            "median": round(float(summary["median"]), 3),
            "std": round(float(summary["std"]), 3),
            "num_copies": int(summary["num_copies"]),
            "episodes_per_copy": int(summary["episodes_per_copy"]),
            "total_episodes": int(summary["total_episodes"]),
            # Optional visuals, checkpoint bundle & sample efficiency
            "video_url": run.video_relpath,
            "checkpoint_url": run.checkpoint_relpath,
            "curve_auc": curve.get("auc") if isinstance(curve, dict) else None,
            "training_curve": curve,
        }
        entries_by_task.setdefault(task_id, []).append(entry)

    for task_id, entries in entries_by_task.items():
        entries.sort(key=lambda e: e["iqm"], reverse=True)
        for rank, entry in enumerate(entries, start=1):
            entry["rank"] = rank

    tasks_meta = {tid: spec.to_public_dict() for tid, spec in TASKS.items()}
    # Ensure any custom task present in stored runs still renders cleanly on the web UI
    for tid in entries_by_task:
        if tid not in tasks_meta:
            tasks_meta[tid] = {
                "task_id": tid,
                "family": "custom",
                "description": tid,
                "num_agents": None,
                "supports_render": False,
            }

    return {
        "schema_version": "1.2",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "tasks": tasks_meta,
        "leaderboard": entries_by_task,
    }


def _fmt_steps(n: int) -> str:
    if not n or n <= 0:
        return "—"
    if n >= 1_000_000:
        v = n / 1_000_000
        return f"{int(v)}M" if v == int(v) else f"{v:.1f}M"
    if n >= 1_000:
        return f"{round(n / 1_000)}k"
    return str(n)


def _prerender_index_html(payload: dict[str, Any], index_path: Path) -> None:
    """Inject static flagship table rows into web/index.html for instant first paint & crawlers."""
    if not index_path.is_file():
        return
    html_text = index_path.read_text(encoding="utf-8")
    start_marker = "<!-- PRERENDER_START -->"
    end_marker = "<!-- PRERENDER_END -->"
    if start_marker not in html_text or end_marker not in html_text:
        return

    import html as _html

    lb = payload.get("leaderboard", {})
    flagship = "halfcheetah-2x3" if lb.get("halfcheetah-2x3") else next(
        (tid for tid, rows in lb.items() if rows), None
    )
    rows = lb.get(flagship, []) if flagship else []
    rendered_rows: list[str] = []
    for r in rows[:15]:
        badges = []
        if r.get("is_recurrent"):
            badges.append('<span class="badge">RNN</span>')
        if r.get("model_based"):
            badges.append('<span class="badge">Model-Based</span>')
        if r.get("track") == "track2":
            badges.append('<span class="badge">Verified</span>')
        link = str(r.get("code_link") or "")
        if "run_harl.py" in link or "pku-marl/harl" in link.lower():
            impl = "PKU-HARL"
        elif link.startswith("examples/"):
            impl = "Built-in"
        else:
            impl = "Community"
        rendered_rows.append(
            f'<tr class="run-row">'
            f'<td class="col-rank">#{r["rank"]}</td>'
            f'<td><span class="method-name">{_html.escape(str(r["method_name"]))}</span> {" ".join(badges)}</td>'
            f'<td class="mono-cell col-hide-sm" style="font-size:11.5px;color:var(--ink-muted);">{_html.escape(impl)}</td>'
            f'<td class="col-hide-sm">{_html.escape(str(r["info_class"]))}</td>'
            f'<td class="col-hide-sm">{"Shared" if r.get("parameter_sharing") else "Per-Agent"}</td>'
            f'<td><span class="iqm-val">{r["iqm"]:.1f}</span><span class="iqm-ci">[{r["iqm_ci_low"]:.1f}, {r["iqm_ci_high"]:.1f}]</span></td>'
            f'<td class="mono-cell col-hide-sm">{r["mean"]:.1f}</td>'
            f'<td class="mono-cell">{_fmt_steps(int(r.get("declared_training_steps") or 0))}</td>'
            f'<td class="mono-cell col-hide-sm">{r["num_copies"]} × {r["episodes_per_copy"]}</td>'
            f"</tr>"
        )
    inner = "\n            ".join(rendered_rows) if rendered_rows else (
        '<tr><td colspan="8" class="empty-state">No runs recorded yet.</td></tr>'
    )
    pre, rest = html_text.split(start_marker, 1)
    _, post = rest.split(end_marker, 1)
    updated = f"{pre}{start_marker}\n            {inner}\n            {end_marker}{post}"
    index_path.write_text(updated, encoding="utf-8")


def publish_leaderboard(
    store_dir: Path = Path("data/runs"),
    output_path: Path = Path("web/leaderboard.json"),
) -> dict[str, Any]:
    """Publish stored runs to a static leaderboard JSON file."""
    store = LocalRunStore(store_dir)
    payload = build_leaderboard_payload(store)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    web_dir = output_path.parent
    _prerender_index_html(payload, web_dir / "index.html")
    build_site(payload, web_dir, readme=web_dir.parent / "README.md")
    return payload
