"""Hand-drawn (original) "Figure 1" style SVG diagrams for the method tutorials.

Shared visual grammar: blue/orange/purple = agents, green = anything centralized, grey = environment and data,
dashed region = exists only during training.
"""

from __future__ import annotations

from html import escape

INK, SOFT, RULE = "#111", "#55554f", "#8a8a80"
BLUE, ORANGE, GREEN, GREY, PURPLE = (
    ("#dce8f5", "#2f5f8f"), ("#fbe5d3", "#b3591a"), ("#d8ebe3", "#35695c"), ("#eeeee2", "#77776d"), ("#ebe3f3", "#6f4a8e")
)
RED = "#b63c2e"
W, H = 960, 430


def _t(x: float, y: float, s: str, size: float = 14, anchor: str = "middle", color: str = INK, weight: int = 400, italic: bool = False) -> str:
    """Text; ``_{..}`` in ``s`` is rendered as a subscript."""
    out, rest = "", s
    while "_{" in rest:
        pre, rest = rest.split("_{", 1)
        sub, rest = rest.split("}", 1)
        out += f'{escape(pre)}<tspan dy="4" font-size="{size * 0.72:.1f}">{escape(sub)}</tspan><tspan dy="-4">&#8203;</tspan>'
    out += escape(rest)
    style = ' font-style="italic"' if italic else ""
    return f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" fill="{color}" font-weight="{weight}"{style}>{out}</text>'


def _box(x: float, y: float, w: float, h: float, pal: tuple[str, str], *lines: str, size: float = 14) -> str:
    gap = size * 1.25
    top = y + h / 2 - gap * (len(lines) - 1) / 2 + size * 0.35
    txt = "".join(
        _t(x + w / 2, top + i * gap, ln, size if i == 0 else size - 1.5, weight=600 if i == 0 else 400) for i, ln in enumerate(lines)
    )
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="5" fill="{pal[0]}" stroke="{pal[1]}" stroke-width="1.5"/>{txt}'


def _line(pts: list[tuple[float, float]], color: str = INK, dash: bool = False, arrow: bool = True, width: float = 1.6) -> str:
    marker = {INK: "ink", GREEN[1]: "green", RED: "red", BLUE[1]: "blue", ORANGE[1]: "orange", RULE: "rule"}[color]
    d = "M" + " L".join(f"{x} {y}" for x, y in pts)
    return (
        f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}"'
        + (' stroke-dasharray="5 4"' if dash else "")
        + (f' marker-end="url(#a-{marker})"' if arrow else "")
        + "/>"
    )


def _panel(x: float, w: float, letter: str, title: str) -> str:
    return _t(x, 22, f"({letter})", 15, "start", weight=700) + _t(x + 28, 22, title, 15, "start", weight=600)


def _svg(title: str, desc: str, *parts: str) -> str:
    markers = "".join(
        f'<marker id="a-{n}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="{c}"/></marker>'
        for n, c in (("ink", INK), ("green", GREEN[1]), ("red", RED), ("blue", BLUE[1]), ("orange", ORANGE[1]), ("rule", RULE))
    )
    sep = f'<path d="M640 8V{H - 10}" stroke="#ddd" stroke-width="1"/>'
    return (
        f'<svg viewBox="0 0 {W} {H}" role="img" aria-labelledby="ft fd" font-family="Arial,Helvetica,sans-serif" xmlns="http://www.w3.org/2000/svg">'
        f'<title id="ft">{escape(title)}</title><desc id="fd">{escape(desc)}</desc><defs>{markers}</defs>{sep}{"".join(parts)}</svg>'
    )


def _training(title: str, critic: str, data: tuple[str, ...], actors: tuple[str, str] = ("Actor", "π"), *, state: bool, signal: str = "advantage", per_agent: bool = False) -> str:
    """Left panel: environment -> actors, data store -> critic, critic signal -> actors."""
    kind, sym = actors
    p = [_panel(10, 600, "a", title)]
    p.append(f'<rect x="20" y="42" width="430" height="128" rx="6" fill="#fafaf3" stroke="{RULE}" stroke-dasharray="6 5"/>')
    p.append(_t(32, 60, "only during training", 12, "start", SOFT, italic=True))
    p.append(critic)
    # actors
    for x, pal, i in ((60, BLUE, "1"), (290, ORANGE, "n")):
        arg = f"{sym}_{{{i}}}" + ("(o_{" + i + "})" if sym != "Q" else "(o_{" + i + "}, ·)")
        p.append(_box(x, 222, 130, 54, pal, f"{kind} {i}", arg))
        p.append(_line([(x + 40, 356), (x + 40, 278)]))
        p.append(_t(x + 30, 322, f"o_{{{i}}}", 14, "end"))
        p.append(_line([(x + 92, 276), (x + 92, 354)]))
        p.append(_t(x + 102, 322, f"a_{{{i}}}", 14, "start"))
        p.append(_line([(x + 65, 150), (x + 65, 220)], GREEN[1], dash=True))
        lab = signal + (f" {i}" if per_agent else "")
        p.append(_t(x + 73, 196, lab, 12.5, "start", GREEN[1]))
    p.append(_t(240, 254, "· · ·", 20, color=SOFT))
    p.append(_box(20, 358, 430, 44, GREY, "Environment (shared team reward r)"))
    # data path
    p.append(_line([(450, 380), (540, 380), (540, 278)], RULE))
    p.append(_box(478, 214, 140, 62, GREY, *data, size=13))
    p.append(_line([(540, 214), (540, 112), (438, 112)], RULE))
    p.append(_t(548, 160, "s, a, r" if state else "o, a, r", 13, "start", SOFT))
    return "".join(p)


ON_POLICY = ("Fresh rollouts", "used, then thrown away")
REPLAY = ("Replay buffer", "old steps reused")


def _two(l1: tuple[str, ...], l2: tuple[str, ...]) -> str:
    return _box(50, 82, 160, 66, BLUE, *l1) + _box(270, 82, 160, 66, ORANGE, *l2)


def _one(*lines: str) -> str:
    return _box(50, 82, 380, 66, GREEN, *lines)


def _axes(x: float, y: float, w: float, h: float, xl: str, yl: str) -> str:
    return _line([(x, y), (x + w, y)], INK) + _line([(x, y), (x, y - h)], INK) + _t(x + w, y + 20, xl, 12.5, "end", SOFT) + _t(x + 8, y - h + 4, yl, 12.5, "start", SOFT)


def ippo() -> str:
    b = [_panel(660, 280, "b", "Key idea: small, safe steps")]
    b.append(_axes(690, 300, 240, 200, "", "objective"))
    b.append(_line([(700, 285), (835, 165)], BLUE[1], arrow=False, width=2.6))
    b.append(_line([(835, 165), (925, 165)], BLUE[1], arrow=False, width=2.6))
    b.append(_line([(835, 165), (915, 94)], RULE, dash=True, arrow=False))
    b.append(_line([(835, 165), (835, 300)], RULE, dash=True, arrow=False))
    b.append(_t(835, 320, "1 + ε", 13) + _t(700, 320, "new policy ÷ old", 12.5, "start", SOFT))
    b.append(_t(880, 188, "clipped: no gain", 12.5, color=BLUE[1]))
    b.append(_t(800, 362, "Past 1 + ε, a good action earns no extra", 13, color=SOFT) + _t(800, 380, "credit, so the policy can't jump too far.", 13, color=SOFT))
    c = _two(("Critic 1", "V_{1}(o_{1})"), ("Critic n", "V_{n}(o_{n})"))
    return _svg("IPPO architecture", "Each agent has its own actor and its own critic. Both see only that agent's observation.", _training("Every agent learns alone", c, ON_POLICY, state=False, per_agent=True), *b)


def mappo() -> str:
    b = [_panel(660, 280, "b", "Key idea: a better-informed critic")]
    for y, name, src, crit, pal in (
        (70, "IPPO", "o_{1}", "V_{1}(o_{1})", BLUE),
        (220, "MAPPO", "s", "V(s)", GREEN),
    ):
        b.append(_t(670, y, name, 14, "start", weight=700))
        b.append(_box(670, y + 14, 92, 54, pal, "sees " + src, size=13))
        b.append(_line([(762, y + 41), (812, y + 41)]))
        b.append(_box(814, y + 14, 116, 54, pal, "Critic", crit))
    b.append(_t(670, 160, "Judges from one agent's partial view", 13, "start", SOFT))
    b.append(_t(670, 310, "Judges from the whole situation", 13, "start", SOFT))
    b.append(_t(800, 362, "The actor is the same in both. It never", 13, color=SOFT) + _t(800, 380, "sees s, so agents still act on their own.", 13, color=SOFT))
    return _svg("MAPPO architecture", "Each agent acts on its own observation, while one centralized critic sees the global state during training.", _training("One critic sees everything", _one("Centralized critic", "V(s)"), ON_POLICY, state=True), *b)


def _chain(y: float, labels: tuple[str, str, str], notes: tuple[str, str], x0: float = 664) -> str:
    p = []
    for i, (lab, pal) in enumerate(zip(labels, (BLUE, ORANGE, PURPLE))):
        x = x0 + i * 100
        p.append(_box(x, y, 76, 50, pal, *lab.split("|"), size=12.5))
        if i < 2:
            p.append(_line([(x + 76, y + 25), (x + 99, y + 25)]))
            p.append(_t(x + 88, y - 10, notes[i], 12.5, color=GREEN[1]))
    return "".join(p)


def happo() -> str:
    b = [_panel(660, 290, "b", "Key idea: update one at a time")]
    b.append(_chain(98, ("Agent i_{1}|updates", "Agent i_{2}|updates", "Agent i_{3}|updates"), ("M_{2}", "M_{3}")))
    b.append(_t(800, 182, "in a new random order each round", 12.5, color=SOFT, italic=True))
    b.append(_box(680, 214, 240, 62, GREEN, "M = advantage × the changes", "earlier agents just made", size=13.5))
    b.append(_t(800, 318, "Each agent takes into account how its", 13, color=SOFT) + _t(800, 336, "teammates have already changed, instead of", 13, color=SOFT) + _t(800, 354, "everyone changing at once and clashing.", 13, color=SOFT))
    return _svg("HAPPO architecture", "A centralized critic gives one advantage. Agents update one after another, each correcting for the updates made before it.", _training("One critic, separate actors", _one("Centralized critic", "V(s)"), ON_POLICY, state=True), *b)


def _curve(x0: float, base: float) -> str:
    """Two-peaked value curve with a narrow policy and a spread-out (max-entropy) policy."""
    q = f'<path d="M{x0} {base - 8} C{x0 + 35} {base - 10} {x0 + 40} {base - 100} {x0 + 68} {base - 100} S{x0 + 100} {base - 22} {x0 + 125} {base - 22} S{x0 + 160} {base - 112} {x0 + 186} {base - 112} S{x0 + 225} {base - 10} {x0 + 245} {base - 8}" fill="none" stroke="{INK}" stroke-width="1.8"/>'
    ent = f'<path d="M{x0} {base} C{x0 + 35} {base} {x0 + 45} {base - 48} {x0 + 68} {base - 48} S{x0 + 105} {base - 12} {x0 + 125} {base - 12} S{x0 + 165} {base - 56} {x0 + 186} {base - 56} S{x0 + 225} {base} {x0 + 245} {base} Z" fill="{GREEN[0]}" stroke="{GREEN[1]}" stroke-width="1.5"/>'
    return ent + q


def _soft_panel() -> str:
    b = [_panel(660, 290, "b", "Key idea: keep options open")]
    b.append(_curve(678, 262) + _axes(678, 262, 252, 160, "action", "value"))
    b.append(_t(746, 152, "good", 12.5) + _t(864, 140, "also good", 12.5))
    b.append(_t(803, 296, "shaded = how often the policy tries it", 12.5, color=GREEN[1]))
    b.append(_t(800, 338, "The entropy bonus α·H rewards staying", 13, color=SOFT) + _t(800, 356, "unpredictable, so agents keep exploring", 13, color=SOFT) + _t(800, 374, "both peaks instead of locking onto one.", 13, color=SOFT))
    return "".join(b)


def masac() -> str:
    return _svg("MASAC architecture", "Random (stochastic) actors act on local observations. Twin centralized critics see the state and every action, and an entropy bonus keeps the policies exploring.", _training("SAC actors, centralized critic", _one("Twin critics Q_{1}, Q_{2}", "Q(s, a_{1} … a_{n})"), REPLAY, state=True, signal="Q + entropy"), _soft_panel())


def isac() -> str:
    b = [_panel(660, 290, "b", "The catch: a moving target")]
    b.append(_box(664, 130, 92, 60, BLUE, "Agent 1", "same o_{1}, a_{1}", size=13))
    b.append(_line([(756, 148), (812, 104)]) + _line([(756, 172), (812, 228)]))
    b.append(_box(814, 70, 130, 62, GREY, "Early teammate", "reward is high", size=13))
    b.append(_box(814, 200, 130, 62, ORANGE, "Later teammate", "reward is low", size=13))
    b.append(_t(800, 318, "As teammates learn, the same action gets", 13, color=SOFT) + _t(800, 336, "different results. Replayed old steps can", 13, color=SOFT) + _t(800, 354, "mislead an agent that can't see why.", 13, color=SOFT))
    c = _two(("Twin critics 1", "Q_{1}(o_{1}, a_{1})"), ("Twin critics n", "Q_{n}(o_{n}, a_{n})"))
    return _svg("ISAC architecture", "Every agent runs its own soft actor-critic: its own actor and its own twin critics, using only its own observation and action.", _training("A separate SAC for every agent", c, REPLAY, state=False, signal="Q + entropy"), *b)


def hasac() -> str:
    b = [_panel(660, 290, "b", "Key idea: explore, in sequence")]
    b.append(_chain(66, ("Agent i_{1}|updates", "Agent i_{2}|updates", "Agent i_{3}|updates"), ("new π", "new π")))
    b.append(_t(800, 136, "in a new random order each time", 12.5, color=SOFT, italic=True))
    b.append(_curve(678, 296) + _axes(678, 296, 252, 138, "action", "value"))
    b.append(_t(800, 344, "Each agent plans around its teammates' new", 13, color=SOFT) + _t(800, 362, "policies, and the entropy bonus keeps more", 13, color=SOFT) + _t(800, 380, "than one good option alive.", 13, color=SOFT))
    return _svg("HASAC architecture", "Stochastic actors with a centralized soft Q critic and replay. Agents update one after another, and an entropy bonus keeps exploration alive.", _training("Soft critic plus replay", _one("Centralized soft critic", "Q(s, a_{1} … a_{n})"), REPLAY, state=True, signal="Q + entropy"), *b)


def matd3() -> str:
    b = [_panel(660, 290, "b", "Key idea: trust the lower guess")]
    base = 262
    for x, h, pal, lab in ((690, 92, GREY, "true value"), (775, 152, GREEN, "Q_{1}"), (860, 112, GREEN, "Q_{2}")):
        b.append(f'<rect x="{x}" y="{base - h}" width="56" height="{h}" fill="{pal[0]}" stroke="{pal[1]}" stroke-width="1.5"/>')
        b.append(_t(x + 28, base + 20, lab, 13))
    b.append(_line([(680, base), (930, base)], INK, arrow=False))
    b.append(_t(803, base - 162, "too optimistic", 12.5, color=RED))
    b.append(_t(888, base - 122, "use this one", 12.5, color=GREEN[1], weight=600))
    b.append(_t(800, 318, "Critics tend to guess too high, and actors", 13, color=SOFT) + _t(800, 336, "chase those mistakes. Taking the minimum", 13, color=SOFT) + _t(800, 354, "of two critics keeps the target cautious.", 13, color=SOFT))
    return _svg("MATD3 architecture", "Deterministic actors with two centralized critics. The learning target uses the smaller of the two critic estimates.", _training("Two centralized critics", _one("Critic Q_{1}  and  critic Q_{2}", "Q(s, a_{1} … a_{n})"), REPLAY, ("Actor", "μ"), state=True, signal="gradient of Q_{1}"), *b)


def _mixer(q1: str, qn: str) -> str:
    return (
        _box(50, 112, 150, 42, BLUE, q1, size=13.5) + _box(280, 112, 150, 42, ORANGE, qn, size=13.5)
        + _box(165, 66, 150, 34, GREEN, "Mixer(s) → Q_{tot}", size=13.5)
        + _line([(125, 112), (125, 83), (163, 83)]) + _line([(355, 112), (355, 83), (317, 83)])
    )


def facmac() -> str:
    b = [_panel(660, 290, "b", "Key idea: move all actions together")]
    cx, cy = 806, 178
    for rx, ry in ((118, 46), (84, 31), (48, 16)):
        b.append(f'<ellipse cx="{cx}" cy="{cy}" rx="{rx}" ry="{ry}" transform="rotate(-38 {cx} {cy})" fill="none" stroke="{GREEN[1]}" stroke-width="1.2" opacity=".65"/>')
    b.append(_t(cx + 6, cy - 4, "★", 17, color=GREEN[1]))
    b.append(_axes(690, 290, 242, 226, "action of agent 1", "action of agent 2"))
    b.append(f'<circle cx="724" cy="252" r="4" fill="{INK}"/>')
    b.append(_line([(728, 248), (792, 190)], GREEN[1], width=2.6))
    b.append(_t(776, 244, "joint step", 12.5, "start", GREEN[1], 600))
    b.append(_line([(728, 256), (790, 256)], RED, dash=True) + _t(796, 262, "one agent at a time", 12.5, "start", RED))
    b.append(_t(800, 338, "When good actions depend on each other,", 13, color=SOFT) + _t(800, 356, "changing all of them at once finds the", 13, color=SOFT) + _t(800, 374, "peak that single changes can miss.", 13, color=SOFT))
    return _svg("FACMAC architecture", "Each agent has a utility network. A mixing network that sees the state combines them into one team value, and its gradient updates all actors together.", _training("A critic built from per-agent parts", _mixer("Q_{1}(o_{1}, a_{1})", "Q_{n}(o_{n}, a_{n})"), REPLAY, ("Actor", "μ"), state=True, signal="joint gradient"), *b)


def _grid(x: float, y: float, cells: tuple[tuple[int, int], tuple[int, int]], best: set[tuple[int, int]]) -> str:
    mx, my = x - 26, y + 36
    p = [f'<g transform="rotate(-90 {mx} {my})">' + _t(mx, my, "agent 1", 12, color=SOFT) + "</g>", _t(x + 60, y - 22, "agent 2", 12, color=SOFT), _t(x + 30, y - 6, "A", 12.5), _t(x + 90, y - 6, "B", 12.5)]
    for r in range(2):
        p.append(_t(x - 10, y + 24 + r * 36, "AB"[r], 12.5))
        for c in range(2):
            hit = (r, c) in best
            p.append(f'<rect x="{x + c * 60}" y="{y + r * 36}" width="60" height="36" fill="{GREEN[0] if hit else "#fff"}" stroke="{RULE}"/>')
            p.append(_t(x + c * 60 + 30, y + r * 36 + 23, str(cells[r][c]), 14, weight=700 if hit else 400))
    return "".join(p)


def qmix() -> str:
    b = [_panel(660, 290, "b", "Key idea: a monotonic mix")]
    b.append(_t(670, 60, "Fits QMIX", 14, "start", GREEN[1], 700) + _grid(698, 98, ((1, 3), (2, 6)), {(1, 1)}))
    b.append(_t(832, 118, "B is always best", 12.5, "start", SOFT) + _t(832, 136, "for both agents,", 12.5, "start", SOFT) + _t(832, 154, "so each can pick", 12.5, "start", SOFT) + _t(832, 172, "it alone.", 12.5, "start", SOFT))
    b.append(_t(670, 218, "Doesn't fit", 14, "start", RED, 700) + _grid(698, 256, ((5, 0), (0, 5)), {(0, 0), (1, 1)}))
    b.append(_t(832, 276, "The best pick", 12.5, "start", SOFT) + _t(832, 294, "depends on what", 12.5, "start", SOFT) + _t(832, 312, "the other does.", 12.5, "start", SOFT))
    b.append(_t(800, 362, "If one agent's value goes up, the team", 13, color=SOFT) + _t(800, 380, "value must never go down.", 13, color=SOFT))
    c = _box(80, 82, 320, 66, GREEN, "Mixing network → Q_{tot}", "weights ≥ 0, produced from the state s")
    return _svg("QMIX architecture", "Each agent has a Q-network over its own actions. A mixing network with non-negative weights, produced from the global state, combines the chosen values into a team value.", _training("Per-agent values, mixed into one", c, REPLAY, ("Q-network", "Q"), state=True, signal="team TD error"), *b)


def mb_masac() -> str:
    a = [_panel(10, 600, "a", "Learn a simulator, then practice in it")]
    a.append(_box(20, 330, 150, 60, GREY, "Environment", "real steps (slow)"))
    a.append(_line([(170, 360), (236, 360)]) + _box(238, 330, 150, 60, GREY, "Real buffer"))
    a.append(_line([(313, 330), (313, 268)]) + _t(322, 303, "fit", 13, "start", SOFT))
    a.append(_box(238, 206, 150, 60, GREEN, "World model", "5 neural networks"))
    a.append(_line([(313, 206), (313, 144)]) + _t(322, 180, "imagine 2 steps", 13, "start", SOFT))
    a.append(_box(238, 82, 150, 60, GREEN, "Imagined buffer"))
    a.append(_box(462, 206, 150, 60, GREEN, "MASAC update", "critics + actors"))
    a.append(_line([(388, 112), (537, 112), (537, 204)]) + _t(462, 104, "80%", 13, color=GREEN[1], weight=600))
    a.append(_line([(388, 360), (537, 360), (537, 268)]) + _t(462, 352, "20%", 13, color=GREEN[1], weight=600))
    a.append(_box(20, 206, 150, 60, BLUE, "Actors", "each sees only o_{i}"))
    a.append(_line([(537, 206), (537, 206)], arrow=False) + _line([(95, 266), (95, 328)]) + _t(104, 303, "act", 13, "start", SOFT))
    a.append(_line([(612, 236), (626, 236), (626, 56), (95, 56), (95, 204)], BLUE[1]) + _t(170, 48, "improved policies", 13, color=BLUE[1]))
    b = [_panel(660, 290, "b", "Key idea: short imagined steps")]
    pts = [(680, 250), (728, 222), (776, 206), (824, 176), (872, 160), (920, 128)]
    b.append(_line(pts, INK, arrow=False, width=2.2) + "".join(f'<circle cx="{x}" cy="{y}" r="4.5" fill="{INK}"/>' for x, y in pts))
    for x, y in pts[:5]:
        b.append(_line([(x, y), (x + 14, y - 26), (x + 34, y - 46)], GREEN[1], dash=True))
    b.append(_t(700, 284, "real path", 13, "start") + _t(676, 168, "imagined", 13, "start", GREEN[1]))
    b.append(_t(800, 322, "A learned simulator drifts if you run it", 13, color=SOFT) + _t(800, 340, "for long. Starting from real states and", 13, color=SOFT) + _t(800, 358, "stopping early keeps its errors small.", 13, color=SOFT))
    return _svg("MB-MASAC architecture", "Real steps train a world model. Short imagined rollouts that start from real states supply most of the data for MASAC updates.", *a, *b)


FIGURES = {f.__name__: f for f in (ippo, mappo, happo, hasac, masac, isac, matd3, facmac, qmix, mb_masac)}
