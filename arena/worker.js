// MARLana One — Robot Arena vote API (Cloudflare Worker + SQLite Durable Object, free tier).
//
// GET  /match        -> a blind A/B matchup (two runs of the same task) + signed one-time token
// POST /vote         -> {token, result: "a" | "b" | "tie"} ; returns the reveal (method names, IQM)
// GET  /leaderboard  -> human-preference Elo per task, replayed from all votes
//
// The run pool comes from the public leaderboard.json on GitHub Pages, so nothing here needs
// updating when new runs are added. Votes are tied to a server-signed matchup (no picking your
// favourite pair), single-use, need >= MIN_VIEW_MS of viewing, and are rate-limited per hashed IP.
// Each vote may carry `voter`: a random id the browser makes once and keeps in localStorage. It holds no
// personal data; it only lets /leaderboard report how many different people voted.

const START_ELO = 1000;
const K = 24;
const MIN_VIEW_MS = 2500;
const TOKEN_TTL_MS = 30 * 60 * 1000;
const MAX_VOTES_PER_HOUR = 120;

import { DurableObject } from "cloudflare:workers";

const SCHEMA = `CREATE TABLE IF NOT EXISTS votes (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  nonce TEXT NOT NULL UNIQUE,
  task TEXT NOT NULL,
  a TEXT NOT NULL,
  b TEXT NOT NULL,
  result TEXT NOT NULL CHECK (result IN ('a', 'b', 'tie')),
  ip_hash TEXT NOT NULL,
  created_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS votes_ip_time ON votes (ip_hash, created_at);`;

// One global instance owns all votes: writes are serialized, so no lost updates.
export class ArenaStore extends DurableObject {
  constructor(ctx, env) {
    super(ctx, env);
    this.sql = ctx.storage.sql;
    this.sql.exec(SCHEMA);
    const cols = this.sql.exec("PRAGMA table_info(votes)").toArray().map((c) => c.name);
    if (!cols.includes("voter")) this.sql.exec("ALTER TABLE votes ADD COLUMN voter TEXT NOT NULL DEFAULT ''");
  }

  addVote(v, maxPerHour) {
    const since = Date.now() - 3600_000;
    const n = this.sql.exec("SELECT COUNT(*) AS n FROM votes WHERE ip_hash = ? AND created_at > ?", v.ip, since).one().n;
    if (n >= maxPerHour) return { error: "vote limit reached, try later", status: 429 };
    const dup = this.sql.exec("SELECT 1 FROM votes WHERE nonce = ?", v.nonce).toArray().length;
    if (dup) return { error: "already voted on this matchup", status: 409 };
    this.sql.exec(
      "INSERT INTO votes (nonce, task, a, b, result, ip_hash, created_at, voter) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
      v.nonce, v.task, v.a, v.b, v.result, v.ip, Date.now(), v.voter || "",
    );
    return { ok: true, total: this.sql.exec("SELECT COUNT(*) AS n FROM votes").one().n };
  }

  // moderation: remove votes from one hashed IP, or by nonce; returns rows deleted
  purge({ ip, nonce }) {
    if (ip) return this.sql.exec("DELETE FROM votes WHERE ip_hash = ?", ip).rowsWritten;
    if (nonce) return this.sql.exec("DELETE FROM votes WHERE nonce = ?", nonce).rowsWritten;
    return 0;
  }

  recentIps() {
    return this.sql
      .exec("SELECT ip_hash, COUNT(*) AS n, MAX(created_at) AS last FROM votes GROUP BY ip_hash ORDER BY n DESC LIMIT 50")
      .toArray();
  }

  // how many different people voted: browser ids where we have them, else hashed IP per day (older votes)
  voterStats() {
    return this.sql
      .exec(
        `SELECT COUNT(DISTINCT CASE WHEN voter != '' THEN voter ELSE 'ip:' || ip_hash END) AS unique_voters,
                COUNT(DISTINCT CASE WHEN voter != '' THEN voter END) AS browsers,
                SUM(CASE WHEN voter = '' THEN 1 ELSE 0 END) AS untracked_votes,
                MAX(created_at) AS last_vote_at
           FROM votes`,
      )
      .one();
  }

  voterList() {
    return this.sql
      .exec(
        `SELECT CASE WHEN voter != '' THEN substr(voter, 1, 8) ELSE 'ip-day:' || substr(ip_hash, 1, 6) END AS who,
                COUNT(*) AS n, MIN(created_at) AS first, MAX(created_at) AS last
           FROM votes GROUP BY who ORDER BY last DESC`,
      )
      .toArray();
  }

  listVotes() {
    return this.sql.exec("SELECT task, a, b, result FROM votes ORDER BY id").toArray();
  }
}

const store = (env) => env.STORE.get(env.STORE.idFromName("global"));

const CORS = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
  "Access-Control-Allow-Headers": "Content-Type",
};

const json = (body, status = 200, extra = {}) =>
  new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json", ...CORS, ...extra },
  });

// ---------------------------------------------------------------- run pool
async function loadPool(env) {
  const res = await fetch(env.LEADERBOARD_URL, { cf: { cacheTtl: 600, cacheEverything: true } });
  if (!res.ok) throw new Error(`leaderboard fetch ${res.status}`);
  const data = await res.json();
  const tasks = {};
  for (const [task, runs] of Object.entries(data.leaderboard || {})) {
    const withVideo = runs.filter((r) => r.video_url);
    if (withVideo.length < 2) continue;
    tasks[task] = {
      description: (data.tasks?.[task] || {}).description || task,
      runs: Object.fromEntries(
        withVideo.map((r) => [
          r.run_id,
          {
            run_id: r.run_id,
            method: r.method_name,
            iqm: r.iqm,
            rank: r.rank,
            steps: r.declared_training_steps,
            video_url: r.video_url,
          },
        ]),
      ),
    };
  }
  return tasks;
}

// ---------------------------------------------------------------- signing
const enc = new TextEncoder();
const b64u = (buf) =>
  btoa(String.fromCharCode(...new Uint8Array(buf))).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
const b64uStr = (s) => b64u(enc.encode(s));
const fromB64u = (s) => {
  const t = s.replace(/-/g, "+").replace(/_/g, "/");
  return atob(t + "=".repeat((4 - (t.length % 4)) % 4));
};

async function hmacKey(env) {
  return crypto.subtle.importKey("raw", enc.encode(env.SIGNING_KEY), { name: "HMAC", hash: "SHA-256" }, false, [
    "sign",
    "verify",
  ]);
}

async function sign(env, payload) {
  const body = b64uStr(JSON.stringify(payload));
  const sig = await crypto.subtle.sign("HMAC", await hmacKey(env), enc.encode(body));
  return `${body}.${b64u(sig)}`;
}

async function verify(env, token) {
  const [body, sig] = String(token || "").split(".");
  if (!body || !sig || !/^[\w-]+$/.test(body) || !/^[\w-]+$/.test(sig)) return null;
  const raw = Uint8Array.from(fromB64u(sig), (c) => c.charCodeAt(0));
  const ok = await crypto.subtle.verify("HMAC", await hmacKey(env), raw, enc.encode(body));
  if (!ok) return null;
  try {
    return JSON.parse(fromB64u(body));
  } catch {
    return null;
  }
}

async function ipHash(env, request) {
  const ip = request.headers.get("CF-Connecting-IP") || "unknown";
  const day = new Date().toISOString().slice(0, 10);
  const d = await crypto.subtle.digest("SHA-256", enc.encode(`${env.SIGNING_KEY}|${ip}|${day}`));
  return b64u(d).slice(0, 22);
}

// ---------------------------------------------------------------- handlers
function randInt(n) {
  const a = new Uint32Array(1);
  crypto.getRandomValues(a);
  return a[0] % n;
}

async function handleMatch(env, url) {
  const pool = await loadPool(env);
  let taskIds = Object.keys(pool);
  const want = url.searchParams.get("task");
  if (want && pool[want]) taskIds = [want];
  if (!taskIds.length) return json({ error: "no tasks with videos" }, 503);
  // weight tasks by number of possible pairs so every pair is roughly equally likely
  const weights = taskIds.map((t) => {
    const n = Object.keys(pool[t].runs).length;
    return (n * (n - 1)) / 2;
  });
  let pick = randInt(weights.reduce((a, b) => a + b, 0));
  let task = taskIds[0];
  for (let i = 0; i < taskIds.length; i++) {
    if (pick < weights[i]) {
      task = taskIds[i];
      break;
    }
    pick -= weights[i];
  }
  const ids = Object.keys(pool[task].runs);
  const i = randInt(ids.length);
  let j = randInt(ids.length - 1);
  if (j >= i) j += 1;
  const a = pool[task].runs[ids[i]];
  const b = pool[task].runs[ids[j]];
  const nonce = b64u(crypto.getRandomValues(new Uint8Array(12)));
  const token = await sign(env, { task, a: a.run_id, b: b.run_id, ts: Date.now(), n: nonce });
  return json(
    {
      task,
      description: pool[task].description,
      a: { video_url: a.video_url },
      b: { video_url: b.video_url },
      token,
    },
    200,
    { "Cache-Control": "no-store" },
  );
}

async function handleVote(env, request) {
  let body;
  try {
    body = await request.json();
  } catch {
    return json({ error: "bad json" }, 400);
  }
  const result = body.result;
  if (!["a", "b", "tie"].includes(result)) return json({ error: "result must be a, b or tie" }, 400);
  const m = await verify(env, body.token);
  if (!m) return json({ error: "invalid matchup token" }, 400);
  const age = Date.now() - m.ts;
  if (age < MIN_VIEW_MS) return json({ error: "watch the rollouts first" }, 425);
  if (age > TOKEN_TTL_MS) return json({ error: "matchup expired, load a new one" }, 410);

  const ip = await ipHash(env, request);
  const voter = typeof body.voter === "string" && /^[\w-]{8,64}$/.test(body.voter) ? body.voter : "";
  const res = await store(env).addVote({ nonce: m.n, task: m.task, a: m.a, b: m.b, result, ip, voter }, MAX_VOTES_PER_HOUR);
  if (res.error) return json({ error: res.error }, res.status);
  const nonce = m.n;

  const pool = await loadPool(env);
  const runs = pool[m.task]?.runs || {};
  const pub = (r) => (r ? { run_id: r.run_id, method: r.method, iqm: r.iqm, rank: r.rank, steps: r.steps } : null);
  return json({ ok: true, nonce, task: m.task, a: pub(runs[m.a]), b: pub(runs[m.b]), total_votes: res.total });
}

async function handleLeaderboard(env) {
  const pool = await loadPool(env);
  const results = await store(env).listVotes();
  const stats = await store(env).voterStats();
  const ratings = {};
  const get = (task, id) => {
    const key = `${task}|${id}`;
    if (!ratings[key]) ratings[key] = { task, run_id: id, elo: START_ELO, wins: 0, losses: 0, ties: 0, votes: 0 };
    return ratings[key];
  };
  for (const v of results || []) {
    const A = get(v.task, v.a);
    const B = get(v.task, v.b);
    const ea = 1 / (1 + 10 ** ((B.elo - A.elo) / 400));
    const sa = v.result === "a" ? 1 : v.result === "b" ? 0 : 0.5;
    A.elo += K * (sa - ea);
    B.elo += K * (1 - sa - (1 - ea));
    A.votes++;
    B.votes++;
    if (sa === 1) {
      A.wins++;
      B.losses++;
    } else if (sa === 0) {
      B.wins++;
      A.losses++;
    } else {
      A.ties++;
      B.ties++;
    }
  }
  const tasks = {};
  for (const r of Object.values(ratings)) {
    const meta = pool[r.task]?.runs?.[r.run_id];
    if (!meta) continue; // run removed from the leaderboard
    (tasks[r.task] ||= []).push({
      ...r,
      elo: Math.round(r.elo * 10) / 10,
      method: meta.method,
      iqm: meta.iqm,
      benchmark_rank: meta.rank,
    });
  }
  for (const t of Object.keys(tasks)) tasks[t].sort((x, y) => y.elo - x.elo);
  return json(
    {
      total_votes: (results || []).length,
      unique_voters: stats.unique_voters,
      last_vote_at: stats.last_vote_at ? new Date(stats.last_vote_at).toISOString() : null,
      tasks,
    },
    200, { "Cache-Control": "public, max-age=30" });
}

export default {
  async fetch(request, env) {
    if (request.method === "OPTIONS") return new Response(null, { headers: CORS });
    const url = new URL(request.url);
    try {
      if (url.pathname === "/match" && request.method === "GET") return await handleMatch(env, url);
      if (url.pathname === "/vote" && request.method === "POST") return await handleVote(env, request);
      if (url.pathname === "/leaderboard" && request.method === "GET") return await handleLeaderboard(env);
      if (url.pathname.startsWith("/admin/")) {
        if (request.headers.get("X-Admin-Key") !== env.SIGNING_KEY) return json({ error: "forbidden" }, 403);
        if (url.pathname === "/admin/voters") return json(await store(env).recentIps());
        if (url.pathname === "/admin/voter-list") return json(await store(env).voterList());
        if (url.pathname === "/admin/purge" && request.method === "POST") {
          return json({ deleted: await store(env).purge(await request.json()) });
        }
        return json({ error: "not found" }, 404);
      }
      if (url.pathname === "/") return json({ ok: true, service: "marlana-arena" });
      return json({ error: "not found" }, 404);
    } catch (e) {
      return json({ error: String(e?.message || e) }, 500);
    }
  },
};
