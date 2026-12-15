"""Deploy the Robot Arena vote API to Cloudflare (Worker + SQLite Durable Object, free tier)
using only the REST API (no Node / wrangler needed).

Needs CF_ACCOUNT_ID and CF_ARENA_TOKEN in .env.marketing. The token needs the Account
permission "Workers Scripts: Edit". Idempotent: re-running updates the Worker code; the
Durable Object (and every vote in it) is kept.

    uv run python arena/deploy.py
"""

from __future__ import annotations

import json
import secrets
import sys
import urllib.error
import urllib.request
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ENV = ROOT.parent / ".env.marketing"
STATE = ROOT / ".deploy_state.json"  # untracked: holds D1 id + signing key
SCRIPT = "marlana-arena"
LEADERBOARD_URL = "https://marlana-one.github.io/leaderboard.json"


def env() -> dict[str, str]:
    out = {}
    for line in ENV.read_text().splitlines():
        if "=" in line and not line.strip().startswith("#"):
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def api(method: str, path: str, token: str, body=None, raw: bytes | None = None, ctype: str | None = None,
        allow_404: bool = False) -> dict:
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    headers = {"Authorization": f"Bearer {token}"}
    if ctype or body is not None:
        headers["Content-Type"] = ctype or "application/json"
    req = urllib.request.Request(f"https://api.cloudflare.com/client/v4{path}", data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        if allow_404 and e.code == 404:
            return {}
        raise SystemExit(f"{method} {path} -> HTTP {e.code}: {e.read().decode()[:400]}")


def multipart(parts: list[tuple[str, str, str, bytes]]) -> tuple[bytes, str]:
    boundary = uuid.uuid4().hex
    out = b""
    for name, filename, ctype, content in parts:
        out += f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"; filename=\"{filename}\"\r\n".encode()
        out += f"Content-Type: {ctype}\r\n\r\n".encode() + content + b"\r\n"
    out += f"--{boundary}--\r\n".encode()
    return out, f"multipart/form-data; boundary={boundary}"


def main() -> None:
    e = env()
    acct, token = e.get("CF_ACCOUNT_ID"), e.get("CF_ARENA_TOKEN")
    if not (acct and token):
        sys.exit("Add CF_ARENA_TOKEN (Workers Scripts:Edit + D1:Edit) to .env.marketing")
    state = json.loads(STATE.read_text()) if STATE.exists() else {}

    state.setdefault("signing_key", secrets.token_urlsafe(32))
    STATE.write_text(json.dumps(state, indent=2))
    STATE.chmod(0o600)

    # account needs a <name>.workers.dev subdomain before the first upload
    sub = api("GET", f"/accounts/{acct}/workers/subdomain", token, allow_404=True).get("result") or {}
    if not sub.get("subdomain"):
        sub = api("PUT", f"/accounts/{acct}/workers/subdomain", token, {"subdomain": "marlana-one"})["result"]
        print("created workers.dev subdomain", sub["subdomain"])

    # worker upload (ES module) with Durable Object + secret bindings
    meta = {
        "main_module": "worker.js",
        "compatibility_date": "2024-09-23",
        "bindings": [
            {"type": "durable_object_namespace", "name": "STORE", "class_name": "ArenaStore"},
            {"type": "secret_text", "name": "SIGNING_KEY", "text": state["signing_key"]},
            {"type": "plain_text", "name": "LEADERBOARD_URL", "text": LEADERBOARD_URL},
        ],
    }
    if not state.get("migrated"):
        meta["migrations"] = {"new_tag": "v1", "new_sqlite_classes": ["ArenaStore"]}
    body, ctype = multipart([
        ("metadata", "metadata.json", "application/json", json.dumps(meta).encode()),
        ("worker.js", "worker.js", "application/javascript+module", (ROOT / "worker.js").read_bytes()),
    ])
    api("PUT", f"/accounts/{acct}/workers/scripts/{SCRIPT}", token, raw=body, ctype=ctype)
    state["migrated"] = True
    STATE.write_text(json.dumps(state, indent=2))
    print("worker uploaded")

    # expose on <subdomain>.workers.dev
    api("POST", f"/accounts/{acct}/workers/scripts/{SCRIPT}/subdomain", token, {"enabled": True, "previews_enabled": False})
    url = f"https://{SCRIPT}.{sub['subdomain']}.workers.dev"
    print("live at", url)
    state["url"] = url
    STATE.write_text(json.dumps(state, indent=2))


if __name__ == "__main__":
    main()
