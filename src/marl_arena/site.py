"""Static, crawlable pages: one per task and one per method, plus sitemap and README table."""

from __future__ import annotations

import html
import json
import re
from pathlib import Path
from typing import Any

from .learn import LESSONS, PLAYLIST, lesson_html
from .method_figures import FIGURES
from .methods import CAST, METHODS, method_slug

# The public address. Everything that needs an absolute URL reads it from here.
SITE_URL = "https://marlana-one.github.io/"
REPO_URL = "https://github.com/marlana-one/marlana-one.github.io"

SOCIAL_LINKS = [
    ("YouTube", "https://www.youtube.com/@MARLana_1"),
    ("X", "https://x.com/MARLana_one"),
    ("Medium", "https://medium.com/@Marlana-one"),
    ("Dev.to", "https://dev.to/marlana-one"),
    ("GitHub", REPO_URL),
]

SITE_DESCRIPTION = (
    "Free, open leaderboard for multi-agent reinforcement learning. Compare MAPPO, HAPPO, HASAC, IPPO, "
    "MATD3, FACMAC and QMIX on the same tasks, seeds and ONNX evaluation, with video of every run."
)

IDLE_ANT = (
    "Standing still is a strong baseline here. The Ant earns points for every step it stays healthy, so an agent "
    "that outputs zero on every joint gets an IQM of 991 over our 16 evaluation seeds. A score near 1,000 "
    "can therefore come from staying upright alone, without walking."
)

# Plain-language copy per task: (page name, what the agents do, how to read the score, optional caveat).
TASK_COPY: dict[str, tuple[str, str, str, str]] = {
    "halfcheetah-2x3": (
        "HalfCheetah 2x3",
        "Two agents share one running robot. Each controls three of its six joints, and together they have to run "
        "forward as fast as possible.",
        "Return over 1,000 steps: forward speed minus a small cost for effort. Higher is better.",
        "",
    ),
    "halfcheetah-6x1": (
        "HalfCheetah 6x1",
        "Six agents share one running robot, with one joint each. It is the same body as HalfCheetah 2x3, but split "
        "into six parts that have to coordinate.",
        "Return over 1,000 steps: forward speed minus a small cost for effort. Higher is better.",
        "",
    ),
    "ant-4x2": (
        "Ant 4x2",
        "Four agents share one four-legged robot. Each controls the two joints of one leg, and together they have to "
        "walk forward without flipping over.",
        "Return over up to 1,000 steps: forward speed plus a bonus for staying healthy, minus costs for effort. "
        "Higher is better.",
        IDLE_ANT,
    ),
    "ant-2x4": (
        "Ant 2x4",
        "Two agents share one four-legged robot. Each controls two legs (four joints), and together they have to walk "
        "forward without flipping over.",
        "Return over up to 1,000 steps: forward speed plus a bonus for staying healthy, minus costs for effort. "
        "Higher is better.",
        IDLE_ANT,
    ),
    "walker2d-2x3": (
        "Walker2d 2x3",
        "Two agents share one two-legged robot. Each controls three joints, and together they have to walk forward "
        "without falling.",
        "Return over up to 1,000 steps: forward speed plus a bonus for staying upright, minus a small cost for "
        "effort. Falling ends the episode. Higher is better.",
        "",
    ),
    "hopper-3x1": (
        "Hopper 3x1",
        "Three agents share one single-legged robot, with one joint each, and have to hop forward without falling.",
        "Return over up to 1,000 steps. Higher is better.",
        "",
    ),
    "mpe-simple-spread": (
        "MPE Simple Spread",
        "Three agents have to spread out and cover three landmarks while avoiding collisions with each other.",
        "Return over 50 steps. It is a penalty for distance and collisions, so scores are negative and closer to "
        "zero is better.",
        "",
    ),
    "mpe-simple-reference": (
        "MPE Simple Reference",
        "Two agents each have to reach a landmark that only their partner knows, so they have to communicate.",
        "Return over 50 steps. It is a distance penalty, so scores are negative and closer to zero is better.",
        "",
    ),
    "vmas-balance": (
        "VMAS Balance",
        "Three agents carry a package on a beam to a goal without dropping it.",
        "Return over up to 100 steps. Higher is better.",
        "",
    ),
    "vmas-transport": (
        "VMAS Transport",
        "Four agents have to push a heavy box to a goal, which takes them working together.",
        "Return over up to 100 steps. Higher is better.",
        "",
    ),
    "lbf-8x8-2p-2f-coop": (
        "Level-Based Foraging 8x8-2p-2f-coop",
        "Two agents collect two food items on an 8x8 grid. Every item needs both agents to pick it up together.",
        "Share of the available food reward collected in 50 steps, from 0 to 1. Higher is better.",
        "",
    ),
    "lbf-8x8-3p-3f": (
        "Level-Based Foraging 8x8-3p-3f",
        "Three agents collect three food items on an 8x8 grid. Some items need several agents to lift them together.",
        "Share of the available food reward collected in 50 steps, from 0 to 1. Higher is better.",
        "",
    ),
}

_CSS = """:root{--paper:#fff;--bar:#eff1f4;--ink:#17181a;--soft:#4b4f57;--rule:#d9dce1;--sage:#1f62bd}
*{box-sizing:border-box;margin:0}
body{background:var(--paper);color:var(--ink);font:16px/1.6 Archivo,Arial,sans-serif;-webkit-font-smoothing:antialiased}
a{color:var(--sage);text-underline-offset:3px}
.wrap{max-width:960px;margin:0 auto;padding:0 20px}
.top .wrap{display:flex;flex-wrap:wrap;gap:6px 20px;align-items:center;padding-top:16px;padding-bottom:16px;font-size:14px}
.top a{color:var(--ink);text-decoration:none}.top a:hover{text-decoration:underline}
.top .brand{font-size:19px;font-weight:750;letter-spacing:-.02em;margin-right:auto}
main.wrap{padding-top:30px;padding-bottom:50px}
.crumbs{font-size:13px;color:var(--soft);margin-bottom:12px}
h1,h2{font-weight:750;line-height:1.12;letter-spacing:-.02em}
h1{font-size:42px;font-stretch:108%;margin-bottom:12px}h2{font-size:23px;margin:34px 0 10px}
p{max-width:70ch;margin-bottom:12px}.lead{font-size:19px;line-height:1.45}
.note{border:1px solid var(--rule);background:var(--bar);padding:12px 16px;max-width:none}
.scroll{overflow-x:auto;border-top:3px solid var(--ink);border-bottom:1px solid var(--rule)}
table{border-collapse:collapse;width:100%;font-size:14.5px}
th,td{padding:9px 12px;text-align:left;border-bottom:1px solid var(--rule);white-space:nowrap}
th{font-weight:500;color:var(--soft)}tr:last-child td{border-bottom:0}
.num{text-align:right;font-variant-numeric:tabular-nums}.ci{color:var(--soft);font-size:12.5px}
video{display:block;width:100%;max-width:640px;border:1px solid var(--rule);background:#080b09}
figcaption{font-size:13px;color:var(--soft);margin-top:6px}
.soft{color:var(--soft)}
.lesson pre{background:#f6f7f9;border:1px solid var(--rule);border-radius:6px;padding:14px 16px;overflow-x:auto;font-size:14px;line-height:1.5}
.lesson code{font-family:"Roboto Mono",ui-monospace,Menlo,monospace;font-size:.92em}
.lesson figure{margin:22px 0}.lesson figure img{display:block;max-width:min(100%,720px);height:auto;border:1px solid var(--rule)}
.lesson figcaption{color:var(--soft);font-size:14px;margin-top:6px}
.lesson .video iframe{display:block;width:100%;max-width:360px;aspect-ratio:9/16;border:0}
.fig{border-top:3px solid var(--ink);border-bottom:1px solid var(--rule);padding:16px 0;margin:22px 0}
.fig svg{display:block;width:100%;min-width:760px;height:auto}.fig .pan{overflow-x:auto}
.swipe{display:none}@media(max-width:820px){.swipe{display:block;font-size:12.5px;color:var(--soft);margin:0 0 8px}}
.cast{display:grid;grid-template-columns:minmax(0,1fr) 300px;gap:32px;align-items:center;margin-bottom:26px}.cast img{display:block;width:100%;height:auto}
.cast .who{font-weight:700;margin-bottom:2px}.cast .motto{color:var(--soft);margin:0}
@media(max-width:700px){.cast{grid-template-columns:1fr}}
.eq{font:19px/1.7 'Times New Roman',Times,serif;font-style:italic;background:var(--bar);border-left:4px solid #f58c29;padding:12px 16px;margin:0 0 12px;max-width:none;overflow-x:auto;white-space:nowrap}
.eq sub,.eq sup{font-size:.68em;line-height:0}
.facts{max-width:620px}.facts th{width:150px}.facts td{white-space:normal}
ol{padding-left:22px;max-width:70ch}ul{padding-left:20px}li{margin-bottom:6px}
footer{border-top:1px solid var(--rule);padding:18px 0 40px;font-size:13px;color:var(--soft)}
"""

_esc = html.escape


def _json_ld(data: Any) -> str:
    # "<" is escaped so a submitted method name can never close the script tag
    return '<script type="application/ld+json">' + json.dumps(data, ensure_ascii=False).replace("<", "\\u003c") + "</script>"


def _num(v: float) -> str:
    v = float(v)
    if abs(v) < 0.0005:
        return "0"
    return f"{v:,.0f}" if abs(v) >= 100 else (f"{v:.1f}" if abs(v) >= 10 else f"{v:.2f}")


def _steps(n: int) -> str:
    if not n:
        return "untrained"
    return f"{n / 1_000_000:g}M" if n >= 1_000_000 else f"{n / 1_000:g}k"


def _ci(r: dict[str, Any]) -> str:
    lo, hi = _num(r["iqm_ci_low"]), _num(r["iqm_ci_high"])
    return f"{lo} to {hi}"


def _updated(rows: list[dict[str, Any]]) -> str:
    return max(str(r["created_at"]) for r in rows)[:10]


def task_name(task_id: str, meta: dict[str, Any]) -> str:
    return TASK_COPY[task_id][0] if task_id in TASK_COPY else str(meta.get("description") or task_id)


def takeaway(name: str, rows: list[dict[str, Any]]) -> str:
    """A plain-text summary of a ranked table that never claims more than the intervals support."""
    top = rows[0]
    trained = [r for r in rows if r["declared_training_steps"]]
    if len(rows) > 1 and all(abs(r["iqm"]) < 0.0005 for r in rows):
        return f"No method has solved {name} yet. All {len(rows)} methods tested score 0."
    lead = (
        f"{top['method_name']} has the highest score on {name}, with an IQM of {_num(top['iqm'])} "
        f"(95% CI {_ci(top)}) after {_steps(top['declared_training_steps'])} training steps."
    )
    if len(rows) == 1:
        return lead + " It is the only method tested on this task so far."
    second = rows[1]
    if _num(top["iqm"]) == _num(second["iqm"]):
        tied = [r["method_name"] for r in rows if _num(r["iqm"]) == _num(top["iqm"])]
        lead = (
            f"{' and '.join(tied)} share the highest score on {name}, with an IQM of {_num(top['iqm'])}."
        )
    else:
        lead += f" {second['method_name']} is next with {_num(second['iqm'])} (95% CI {_ci(second)})."
        if second["iqm_ci_high"] >= top["iqm_ci_low"]:
            lead += " Their confidence intervals overlap, so the order of those two is not settled."
    if len({r["declared_training_steps"] for r in trained}) > 1:
        lead += " Training budgets differ between methods, so compare the steps column too."
    return lead


def _code_href(link: str) -> str | None:
    """Only link to https pages or our own example scripts (submissions control this field)."""
    if re.fullmatch(r"https://[^\s\"'<>]+", link):
        return link
    if re.fullmatch(r"examples/[\w./-]+", link) and ".." not in link:
        return f"{REPO_URL}/blob/main/{link}"
    return None


def _dataset(name: str, description: str, url: str, updated: str) -> dict[str, Any]:
    return {
        "@context": "https://schema.org",
        "@type": "Dataset",
        "name": name,
        "description": description,
        "url": url,
        "dateModified": updated,
        "isAccessibleForFree": True,
        "license": "https://opensource.org/licenses/MIT",
        "keywords": ["multi-agent reinforcement learning", "MARL", "benchmark", "leaderboard"],
        "creator": {"@type": "Organization", "name": "MARLana One", "url": SITE_URL},
        "distribution": [
            {
                "@type": "DataDownload",
                "encodingFormat": "application/json",
                "contentUrl": SITE_URL + "leaderboard.json",
            }
        ],
    }


def _social_links() -> str:
    return " · ".join(f'<a href="{_esc(u)}" target="_blank" rel="me noopener">{_esc(n)}</a>' for n, u in SOCIAL_LINKS)


def head_tags(title: str, description: str, url: str) -> str:
    t, d, u, img = _esc(title), _esc(description), _esc(url), SITE_URL + "assets/social_card.jpg"
    return "\n".join(
        [
            f'<meta name="description" content="{d}">',
            f'<link rel="canonical" href="{u}">',
            '<meta property="og:type" content="website">',
            '<meta property="og:site_name" content="MARLana One">',
            f'<meta property="og:title" content="{t}">',
            f'<meta property="og:description" content="{d}">',
            f'<meta property="og:url" content="{u}">',
            f'<meta property="og:image" content="{img}">',
            '<meta property="og:image:width" content="1200">',
            '<meta property="og:image:height" content="630">',
            '<meta property="og:image:alt" content="MARLana One: bring balance to the benchmarks">',
            '<meta name="twitter:card" content="summary_large_image">',
        ]
    )


def _page(root: str, title: str, description: str, url: str, ld: list[Any], body: str) -> str:
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{_esc(title)}</title>
{head_tags(title, description, url)}
<link rel="icon" type="image/png" href="{root}assets/marlana_one_logo.png">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Archivo:wdth,wght@75..125,400..800&display=swap">
<link rel="stylesheet" href="{root}tasks/tasks.css">
{chr(10).join(_json_ld(x) for x in ld)}
</head>
<body>
<header class="top"><nav class="wrap" aria-label="Site">
<a class="brand" href="{root}">MARLana One</a>
<a href="{root}">Leaderboard</a><a href="{root}tasks/">Tasks</a><a href="{root}methods/">Methods</a><a href="{root}learn/">MARL 101</a><a href="{root}#methodology">Methodology</a><a href="{root}#arena">Robot Arena</a><a href="{_esc(REPO_URL)}">GitHub</a>
</nav></header>
<main class="wrap">
{body}
</main>
<footer><div class="wrap">MARLana One, an open leaderboard for multi-agent reinforcement learning. <a href="{root}leaderboard.json">Download all results (JSON)</a><br>Follow us: {_social_links()}</div></footer>
</body>
</html>
"""


def _method_link(name: str, root: str) -> str:
    slug = method_slug(name)
    return f'<a href="{root}methods/{slug}/">{_esc(name)}</a>' if slug else _esc(name)


def _crumbs(*parts: tuple[str, str]) -> dict[str, Any]:
    return {
        "@context": "https://schema.org",
        "@type": "BreadcrumbList",
        "itemListElement": [{"@type": "ListItem", "position": i, "name": n, "item": u} for i, (n, u) in enumerate(parts, 1)],
    }


def _method_results(slug: str, payload: dict[str, Any], live: list[str]) -> str:
    trs = []
    for t in live:
        rows = payload["leaderboard"][t]
        for r in rows:
            if method_slug(str(r["method_name"])) != slug:
                continue
            trs.append(
                f'<tr><td><a href="../../tasks/{_esc(t)}/">{_esc(task_name(t, payload["tasks"][t]))}</a></td><td>{_esc(str(r["method_name"]))}</td>'
                f'<td class="num">{_num(r["iqm"])}</td><td class="num ci">{_ci(r)}</td><td class="num">{_steps(r["declared_training_steps"])}</td>'
                f'<td class="num">{r["rank"]} of {len(rows)}</td><td class="num">{_num(rows[0]["iqm"])}</td></tr>'
            )
    if not trs:
        return "<p>No entries on the leaderboard yet.</p>"
    return f"""<div class="scroll"><table>
<thead><tr><th>Task</th><th>Entry</th><th class="num">IQM</th><th class="num">95% CI</th><th class="num">Train steps</th><th class="num">Rank</th><th class="num">Top IQM</th></tr></thead>
<tbody>
{chr(10).join(trs)}
</tbody></table></div>
<p style="margin-top:12px">Scores can't be compared between tasks, and training steps differ between entries. Ranks include entries with more or less training. <a href="../../#methodology">How we score</a></p>"""


# The characters are for social media; the site stays plain.
SHOW_CAST = False


def _intro(slug: str, m: dict[str, Any]) -> str:
    text = f'<h1>What is {m["name"]}?</h1>\n<p class="lead">{m["lead"]}</p>'
    if not SHOW_CAST or slug not in CAST:
        return text
    who, motto = CAST[slug]
    return (
        f'<div class="cast"><div>{text}\n<p class="who">{m["name"]} as a character: {who}</p>\n<p class="motto">{motto}</p></div>\n'
        f'<img src="../../assets/cast/{slug}.jpg" width="600" height="600" alt="{who}, a toy robot character that stands for {m["name"]}"></div>'
    )


def _method_page(slug: str, payload: dict[str, Any], live: list[str]) -> str:
    m = METHODS[slug]
    name, (title, authors, venue, year, link) = m["name"], m["paper"]
    url = f"{SITE_URL}methods/{slug}/"
    kind = "centralized training, decentralized execution" if m["type"] == "CTDE" else "decentralized training and execution"
    paper = f'<a href="{link}">{_esc(title)}</a>, {_esc(authors)}, {_esc(venue)} {year}'
    origin = m.get("origin")
    others = " · ".join(f'<a href="../{s}/">{x["name"]}</a>' for s, x in METHODS.items() if s != slug)
    vs_title, vs_text = m["versus"]
    body = f"""<p class="crumbs"><a href="../../">Home</a> / <a href="../">Methods</a> / {name}</p>
{_intro(slug, m)}
<figure class="fig"><p class="swipe">Swipe the diagram sideways to see part (b) →</p><div class="pan" tabindex="0" role="region" aria-label="{name} diagram">{FIGURES[slug.replace("-", "_")]()}</div>
<figcaption>{m["caption"]} Diagram by MARLana One.</figcaption></figure>
<div class="scroll facts"><table>
<tr><th>Full name</th><td>{m["full"]}</td></tr>
<tr><th>{"Based on" if origin else "Paper"}</th><td>{paper}</td></tr>
<tr><th>Type</th><td>{m["type"]}: {kind}</td></tr>
<tr><th>Data</th><td>{m["data"]}</td></tr>
<tr><th>Critic sees</th><td>{m["critic"]}</td></tr>
<tr><th>Builds on</th><td>{m["builds"]}</td></tr>
</table></div>
{f'<p class="note" style="margin-top:16px">{origin}</p>' if origin else ''}
<h2>The problem</h2>
<p>{m["problem"]}</p>
<h2>How {name} works</h2>
<ol>
{chr(10).join(f"<li>{x}</li>" for x in m["steps"])}
</ol>
<h2>The key {"idea in one line" if slug == "mb-masac" else "equation"}</h2>
<p class="eq">{m["eq"]}</p>
<p>{m["eq_note"]}</p>
<h2>What the paper found</h2>
<p>{m["found"]}</p>
<h2>{name} on our benchmark</h2>
{_method_results(slug, payload, live)}
<p><strong>How our version differs.</strong> {m["ours"]}</p>
<h2>When to use it</h2>
<p><strong>Good for:</strong> {m["good"]}</p>
<p><strong>Watch out for:</strong> {m["watch"]}</p>
<h2>{vs_title}</h2>
<p>{vs_text}</p>
<h2>Other methods</h2>
<p>{others}</p>"""
    plain = html.unescape(re.sub(r"<[^>]+>", "", m["lead"]))
    article = {
        "@context": "https://schema.org",
        "@type": "TechArticle",
        "headline": f"What is {name}?",
        "description": plain,
        "url": url,
        "isAccessibleForFree": True,
        "license": "https://opensource.org/licenses/MIT",
        "author": {"@type": "Organization", "name": "MARLana One", "url": SITE_URL},
        "about": {"@type": "Thing", "name": m["full"]},
        "citation": {"@type": "ScholarlyArticle", "headline": title, "url": link, "datePublished": year},
    }
    ld = [article, _crumbs(("Home", SITE_URL), ("Methods", SITE_URL + "methods/"), (name, url))]
    return _page("../../", f"What is {name}? Tutorial with diagram and results | MARLana One", plain, url, ld, body)


def _lesson_page(slug: str, tutorials: Path) -> str:
    num, src, title, desc, video = LESSONS[slug]
    url = f"{SITE_URL}learn/{slug}/"
    ld = {"@context": "https://schema.org", "@type": "TechArticle", "headline": title, "description": desc, "url": url,
          "author": {"@type": "Organization", "name": "MARLana One"}, "isPartOf": {"@type": "CreativeWorkSeries", "name": "MARL 101"}}
    body = f"""<p class="crumbs"><a href="../../">Home</a> / <a href="../">MARL 101</a> / #{num}</p>
<article class="lesson">
<h1>{_esc(title)}</h1>
{lesson_html(tutorials / src, video)}
</article>"""
    return _page("../../", f"{title} | MARLana One", desc, url, [ld], body)


def _lessons_index() -> str:
    lis = "\n".join(f'<li><a href="{s}/">{_esc(t)}</a><br><span class="soft">{_esc(d)}</span></li>' for s, (_, _, t, d, _) in LESSONS.items())
    desc = "MARL 101: a short course on multi-agent reinforcement learning. Each lesson is a 45-second video, the math behind it, and PyTorch code you can run."
    body = f"""<p class="crumbs"><a href="../">Home</a> / MARL 101</p>
<h1>MARL 101</h1>
<p class="lead">A short course on multi-agent reinforcement learning. Each lesson is a 45-second video, the math behind it, and PyTorch code you can run.</p>
<ol>
{lis}
</ol>
<p>All videos: <a href="{PLAYLIST}">the MARL 101 playlist on YouTube</a>.</p>"""
    return _page("../", "MARL 101: learn multi-agent reinforcement learning | MARLana One", desc, SITE_URL + "learn/", [], body)


def _methods_index() -> str:
    trs = "\n".join(
        f'<tr><td><a href="{s}/">{m["name"]}</a></td><td>{m["line"]}</td><td>{m["type"]}</td><td>{m["data"]}</td><td>{m["critic"]}</td></tr>'
        for s, m in METHODS.items()
    )
    desc = "Short tutorials on IPPO, MAPPO, HAPPO, HASAC, MASAC, ISAC, MATD3, FACMAC, QMIX and MB-MASAC, each with a diagram, the key equation and benchmark results."
    body = f"""<p class="crumbs"><a href="../">Home</a> / Methods</p>
<h1>Multi-agent RL methods, explained</h1>
<p class="lead">A short tutorial for every method on our leaderboard: one diagram, how it works, what the paper found, and how it scored here.</p>
<div class="scroll"><table>
<thead><tr><th>Method</th><th>In one line</th><th>Type</th><th>Data</th><th>Critic sees</th></tr></thead>
<tbody>
{trs}
</tbody></table></div>
<h2>Four terms to know</h2>
<ul>
<li><strong>Actor and critic:</strong> the actor chooses actions. The critic estimates how good the situation or action is, and is only needed during training.</li>
<li><strong>CTDE</strong> (centralized training, decentralized execution): agents share information while learning, then act on their own.</li>
<li><strong>DTDE</strong> (decentralized training and execution): each agent learns and acts on its own.</li>
<li><strong>On-policy or off-policy:</strong> on-policy methods learn only from fresh data. Off-policy methods also reuse old data.</li>
</ul>
<h2>Where to start</h2>
<p>New to this? Read <a href="ippo/">IPPO</a>, then <a href="mappo/">MAPPO</a>, then <a href="happo/">HAPPO</a>. Each one adds a single idea to the one before.</p>"""
    return _page("../", "Multi-agent RL methods explained, with diagrams | MARLana One", desc, SITE_URL + "methods/", [], body)


def _task_page(task_id: str, meta: dict[str, Any], rows: list[dict[str, Any]], others: list[tuple[str, str]]) -> str:
    name = task_name(task_id, meta)
    _, goal, score, caveat = TASK_COPY.get(task_id, (name, str(meta.get("description") or ""), "Higher is better.", ""))
    url = f"{SITE_URL}tasks/{task_id}/"
    summary = takeaway(name, rows)
    description = f"{name} multi-agent RL results for {len(rows)} method{'s' if len(rows) != 1 else ''}. {summary}"
    if len(description) > 300:
        description = description[:297].rsplit(" ", 1)[0] + "..."

    trs = []
    for r in rows:
        href = _code_href(str(r.get("code_link") or ""))
        code = f'<a href="{_esc(href)}">Code</a>' if href else ""
        ckpt = r.get("checkpoint_url")
        weights = f'<a href="../../{_esc(str(ckpt))}">Policy</a>' if ckpt else ""
        trs.append(
            f'<tr><td class="num">{r["rank"]}</td><td>{_method_link(str(r["method_name"]), "../../")}</td>'
            f'<td>{_esc(str(r["info_class"]))}</td><td class="num">{_num(r["iqm"])}</td>'
            f'<td class="num ci">{_ci(r)}</td><td class="num">{_num(r["mean"])}</td>'
            f'<td class="num">{_steps(r["declared_training_steps"])}</td>'
            f'<td class="num">{r["num_copies"]} × {r["episodes_per_copy"]}</td><td>{code} {weights}</td></tr>'
        )

    top = rows[0]
    video = ""
    if top.get("video_url"):
        video = (
            f"<h2>Watch {_esc(str(top['method_name']))}</h2>\n<figure><video controls muted loop playsinline "
            f'preload="metadata" src="../../{_esc(str(top["video_url"]))}"></video>'
            f"<figcaption>One evaluation run of the top-ranked method on {_esc(name)}.</figcaption></figure>"
        )
    steps = meta.get("max_episode_steps")
    size = f" Each episode lasts up to {steps:,} steps." if steps else ""
    body = f"""<p class="crumbs"><a href="../../">Home</a> / <a href="../">Tasks</a> / {_esc(name)}</p>
<h1>{_esc(name)}: multi-agent RL results</h1>
<p class="lead">{_esc(summary)}</p>
{f'<p class="note"><strong>Read this first.</strong> {_esc(caveat)}</p>' if caveat else ''}
<h2>Leaderboard</h2>
<div class="scroll"><table>
<thead><tr><th class="num">Rank</th><th>Method</th><th>Type</th><th class="num">IQM</th><th class="num">95% CI</th><th class="num">Mean</th><th class="num">Train steps</th><th class="num">Seeds × episodes</th><th>Files</th></tr></thead>
<tbody>
{chr(10).join(trs)}
</tbody></table></div>
<h2>What is {_esc(name)}?</h2>
<p>{_esc(goal)}{_esc(size)}</p>
<p><strong>Score:</strong> {_esc(score)}</p>
{video}
<h2>How we test</h2>
<p>We run every exported ONNX policy in the same pinned environment, on the same evaluation seeds. IQM is the average of the middle half of the episode scores, which limits the effect of lucky and unlucky runs. The 95% interval accounts for differences between training seeds as well as between episodes.</p>
<p>CTDE methods use shared information during training but act on their own observations. DTDE methods train and act independently. Training steps are reported by whoever trained the method. <a href="../../#methodology">Full methodology</a></p>
<h2>More tasks</h2>
<ul>
{chr(10).join(f'<li><a href="../{_esc(t)}/">{_esc(n)}</a></li>' for t, n in others)}
</ul>
<p>Have a better policy? <a href="../../">Submit it to the leaderboard</a>.</p>"""
    crumbs = _crumbs(("Home", SITE_URL), ("Tasks", SITE_URL + "tasks/"), (name, url))
    ld = [_dataset(f"{name} multi-agent RL benchmark results", f"{goal} {summary}", url, _updated(rows)), crumbs]
    return _page("../../", f"{name} benchmark: multi-agent RL results | MARLana One", description, url, ld, body)


def _tasks_index(payload: dict[str, Any], live: list[str]) -> str:
    tasks, lb = payload["tasks"], payload["leaderboard"]
    trs = []
    for t in live:
        top = lb[t][0]
        unsolved = abs(top["iqm"]) < 0.0005
        trs.append(
            f'<tr><td><a href="{_esc(t)}/">{_esc(task_name(t, tasks[t]))}</a></td><td class="num">{tasks[t].get("num_agents") or ""}</td>'
            f'<td class="num">{len(lb[t])}</td><td>{"None yet" if unsolved else _esc(str(top["method_name"]))}</td>'
            f'<td class="num">{_num(top["iqm"])}</td></tr>'
        )
    empty = [task_name(t, m) for t, m in tasks.items() if t not in live]
    desc = (
        f"Results for {len(live)} multi-agent RL tasks in MaMuJoCo, MPE, VMAS and Level-Based Foraging: "
        "the top method, its score and the full ranking for each."
    )
    body = f"""<p class="crumbs"><a href="../">Home</a> / Tasks</p>
<h1>Multi-agent RL benchmark results by task</h1>
<p class="lead">Every task has its own ranking, scored on the same seeds in the same pinned environment. Scores can't be compared between tasks.</p>
<div class="scroll"><table>
<thead><tr><th>Task</th><th class="num">Agents</th><th class="num">Entries</th><th>Top entry</th><th class="num">IQM</th></tr></thead>
<tbody>
{chr(10).join(trs)}
</tbody></table></div>
{f'<h2>No results yet</h2><p>{_esc(", ".join(empty))}. <a href="../">Be the first to submit</a>.</p>' if empty else ''}"""
    return _page("../", "Multi-agent RL benchmark results by task | MARLana One", desc, SITE_URL + "tasks/", [], body)


def _between(text: str, name: str, inner: str) -> str:
    start, end = f"<!-- {name}_START -->", f"<!-- {name}_END -->"
    if start not in text or end not in text:
        return text
    pre, rest = text.split(start, 1)
    return f"{pre}{start}\n{inner}\n{end}{rest.split(end, 1)[1]}"


def build_site(payload: dict[str, Any], web_dir: Path, readme: Path | None = None) -> list[str]:
    """Write the task pages, sitemap, homepage tags and README table. Returns the live task ids."""
    tasks, lb = payload["tasks"], payload["leaderboard"]
    live = [t for t, rows in lb.items() if rows and re.fullmatch(r"[\w.-]+", t) and t.strip(".")]
    if not live:
        return []
    names = [(t, task_name(t, tasks[t])) for t in live]
    out = web_dir / "tasks"
    out.mkdir(parents=True, exist_ok=True)
    (out / "tasks.css").write_text(_CSS, encoding="utf-8")
    (out / "index.html").write_text(_tasks_index(payload, live), encoding="utf-8")
    for t in live:
        (out / t).mkdir(exist_ok=True)
        page = _task_page(t, tasks[t], lb[t], [x for x in names if x[0] != t])
        (out / t / "index.html").write_text(page, encoding="utf-8")

    guides = web_dir / "methods"
    guides.mkdir(exist_ok=True)
    (guides / "index.html").write_text(_methods_index(), encoding="utf-8")
    for slug in METHODS:
        (guides / slug).mkdir(exist_ok=True)
        (guides / slug / "index.html").write_text(_method_page(slug, payload, live), encoding="utf-8")

    tutorials = web_dir.parent / "tutorials" / "marl101"
    learn = web_dir / "learn"
    if tutorials.is_dir():
        learn.mkdir(exist_ok=True)
        (learn / "index.html").write_text(_lessons_index(), encoding="utf-8")
        for slug in LESSONS:
            (learn / slug).mkdir(exist_ok=True)
            (learn / slug / "index.html").write_text(_lesson_page(slug, tutorials), encoding="utf-8")

    newest = max(_updated(lb[t]) for t in live)
    urls = [(SITE_URL, newest), (SITE_URL + "tasks/", newest)] + [(f"{SITE_URL}tasks/{t}/", _updated(lb[t])) for t in live]
    urls += [(f"{SITE_URL}methods/{x}", newest) for x in ["", *(f"{s}/" for s in METHODS)]]
    if tutorials.is_dir():
        urls += [(f"{SITE_URL}learn/{x}", newest) for x in ["", *(f"{s}/" for s in LESSONS)]]
    (web_dir / "sitemap.xml").write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
        + "".join(f"  <url><loc>{u}</loc><lastmod>{d}</lastmod></url>\n" for u, d in urls)
        + "</urlset>\n",
        encoding="utf-8",
    )
    (web_dir / "robots.txt").write_text(f"User-agent: *\nAllow: /\n\nSitemap: {SITE_URL}sitemap.xml\n", encoding="utf-8")

    home = web_dir / "index.html"
    if home.is_file():
        text = home.read_text(encoding="utf-8")
        title = "MARLana One: Multi-Agent Reinforcement Learning Benchmark"
        website = {"@context": "https://schema.org", "@type": "WebSite", "name": "MARLana One", "url": SITE_URL}
        org = {
            "@context": "https://schema.org",
            "@type": "Organization",
            "name": "MARLana One",
            "url": SITE_URL,
            "logo": SITE_URL + "assets/marlana_one_logo.png",
            "sameAs": [u for _, u in SOCIAL_LINKS],
        }
        data = _dataset("MARLana One multi-agent RL leaderboard", SITE_DESCRIPTION, SITE_URL, newest)
        text = _between(text, "SEO", "\n".join([head_tags(title, SITE_DESCRIPTION, SITE_URL), _json_ld(website), _json_ld(org), _json_ld(data)]))
        links = "\n".join(f'    <a href="./tasks/{_esc(t)}/">{_esc(n)}</a>' for t, n in names)
        text = _between(text, "TASK_LINKS", links)
        guides_html = "\n".join(f'    <a href="./methods/{s}/">{m["name"]}</a>' for s, m in METHODS.items())
        text = _between(text, "METHOD_LINKS", guides_html)
        text = _between(text, "SOCIAL", _social_links())
        runs = sum(len(lb[t]) for t in live)
        kinds = {method_slug(str(r["method_name"])) for t in live for r in lb[t]} - {None}
        text = _between(text, "HOME_STATS", f"<b>{len(live)}</b> tasks &nbsp;·&nbsp; <b>{runs}</b> evaluated runs &nbsp;·&nbsp; <b>{len(kinds)}</b> methods")
        leaders = []
        for t, n in names:
            top = lb[t][0]
            if abs(top["iqm"]) < 0.0005:
                continue
            leaders.append(
                f'<tr><td><a href="./tasks/{_esc(t)}/">{_esc(n)}</a></td><td>{_method_link(str(top["method_name"]), "./")}</td>'
                f'<td style="text-align:right">{_num(top["iqm"])}</td><td style="text-align:right">{len(lb[t])}</td></tr>'
            )
        text = _between(text, "HOME_LEADERS", "\n".join(leaders))
        home.write_text(text, encoding="utf-8")

    if readme is not None and readme.is_file():
        rows = ["| Task | Agents | Entries | Top entry | IQM (95% CI) |", "|---|---|---|---|---|"]
        for t, n in names:
            top = lb[t][0]
            who = "None yet" if abs(top["iqm"]) < 0.0005 else re.sub(r"([\\|\[\]<>`*_])", r"\\\1", str(top["method_name"]))
            rows.append(f"| [{n}]({SITE_URL}tasks/{t}/) | {tasks[t].get('num_agents') or ''} | {len(lb[t])} | {who} | {_num(top['iqm'])} ({_ci(top)}) |")
        readme.write_text(_between(readme.read_text(encoding="utf-8"), "RESULTS", "\n".join(rows)), encoding="utf-8")
    return live
