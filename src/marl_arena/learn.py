"""MARL 101 lessons: one Markdown file per episode in tutorials/marl101/, rendered as plain pages on the site.

The same Markdown is published on dev.to. The site page is deliberately simple HTML (img, pre, iframe) so that
Medium's "import a story" keeps the images, code and video.
"""

from __future__ import annotations

import re
from pathlib import Path

import markdown

PLAYLIST = "https://www.youtube.com/playlist?list=PLfAYxirwjCIM"

# slug -> (episode number, source file, title, one-line description, YouTube video id)
LESSONS: dict[str, tuple[int, str, str, str, str]] = {
    "how-does-an-ai-learn-to-walk": (
        1, "01.md", "MARL 101 #1: How does an AI learn to walk? (with PyTorch code)",
        "A robot learns to walk from scratch: the loop, the reward, the score, and a 60-line PyTorch REINFORCE you can run yourself.",
        "ulNvBaxuSfQ",
    ),
    "what-if-two-ais-share-one-body": (
        2, "02.md", "MARL 101 #2: What if two AIs share one body? (with PyTorch code)",
        "The walker is two agents, one per leg, each seeing only part of the robot and sharing one reward. "
        "Partial observations, the switch-off test, and two REINFORCE policies in PyTorch.",
        "9Y13QXy8yqc",
    ),
    "ctce-dtde-ctde-who-sees-what": (
        3, "03.md", "MARL 101 #3: CTCE vs DTDE vs CTDE, who sees what? (with PyTorch code)",
        "Actor and critic, and the three ways to wire a team: one brain, every agent alone, or a shared critic "
        "during training only. Our leaderboard numbers and one PyTorch script with all three.",
        "aRDm9qJrIFk",
    ),
}


def _video(vid: str) -> str:
    return (f'<figure class="video"><iframe src="https://www.youtube.com/embed/{vid}" title="MARL 101 video" '
            f'allowfullscreen loading="lazy"></iframe></figure>\n\n'
            f'<p>Watch on YouTube: <a href="https://youtube.com/shorts/{vid}">youtube.com/shorts/{vid}</a></p>')


def lesson_html(source: Path, video: str) -> str:
    """Markdown -> HTML. dev.to's {% youtube id %} tag becomes an iframe plus a plain link."""
    text = re.sub(r"\{%\s*youtube\s+([\w-]+)\s*%\}", lambda m: _video(m.group(1)), source.read_text(encoding="utf-8"))
    body = markdown.markdown(text, extensions=["fenced_code", "tables"], output_format="html")
    # Images get a caption from their alt text, which Medium imports as the image caption.
    return re.sub(r'<p><img alt="([^"]*)" src="([^"]+)" ?/?></p>',
                  r'<figure><img src="\2" alt="\1" loading="lazy"><figcaption>\1</figcaption></figure>', body)
