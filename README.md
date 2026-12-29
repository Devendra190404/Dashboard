# IPO Signal Desk

A **$0/month**, multi-agent FastAPI dashboard that reads an Indian IPO Telegram channel daily, extracts **only the IPOs the channel admin explicitly says they are applying for / avoiding / watching**, audits every extraction against hallucinated evidence, and publishes verified calls to a dark/light web dashboard.

Every number and quote on the dashboard is grounded in a real Telegram message. A quote that cannot be found verbatim in the raw message (or its reply parent) is deterministically rejected before it can reach the UI.

---

## How it works

```
Telegram channel ──► Agent 1: Ingestion & pre-filter
                     • Telethon StringSession (headless)
                     • reply-chain stitching (batch ➜ DB ➜ Telegram API)
                     • deterministic English/Hinglish IPO cue filter (zero LLM cost)
                              │
                              ▼
                     Agent 2: Classifier (LLM)
                     • chronological batches of 10
                     • APPLY / AVOID / WATCH / NOISE + strict ExtractedSignal schema
                     • exact verbatim_evidence_quote required
                              │
                              ▼
                     Agent 3: Auditor
                     • 1. deterministic quote verification (zero LLM cost)
                     • 2. one batched LLM passive-info audit of APPLY candidates
                     • 3. canonical entity matching (rapidfuzz WRatio >= 86)
                     • 4. chronological temporal reconciliation (WATCH Day 1 ➜ APPLY Day 3)
                              │
                              ▼
                     Agent 4: Publisher
                     • one transaction: upsert IPODecision + append history + mark processed
                     • watermark only advances after commit
                              │
                              ▼
                     FastAPI + Jinja2 + Tailwind + HTMX/Alpine dashboard
                     (Render Free Web Service, single uvicorn worker)
```

### Anti-hallucination guards

| Guard | What it prevents |
|---|---|
| Deterministic quote check (`normalize_for_quote_match`) | Whitespace/punctuation/case-insensitive substring match must exist in the message text or a single parent-context section. Cross-message or fabricated quotes are rejected as `HALLUCINATION_REJECTED`. |
| Batched passive audit (`PASSIVE_AUDIT_*`) | One LLM call re-checks every surviving APPLY candidate: GMP/news/subscription numbers, "retail should apply", third-party opinions and undecided thoughts are downgraded to `WATCH` or rejected as `NOISE`. Missing verdicts fail closed. |
| Entity canonicalisation | Strips `IPO`, `Ltd`, `Limited`, `SME`, `Mainboard`; matches variants like `ABC Tech` and `ABC Technologies Ltd` with `rapidfuzz` at threshold 86. Avoids duplicate IPO cards. |
| Chronological reconciliation | Any event is ordered by `(posted_at_utc, telegram_message_id)`. Later evidence updates the current call + history; older out-of-order backfill events are appended to history without overwriting newer state. |
| Transactional publish | Decision update, history row and `is_processed=True` commit together. A crash mid-run leaves messages unprocessed so the next run retries them. History is idempotent per `(ipo_decision_id, telegram_message_id)`. |
| DB singleton lock | A partial unique index allows one `RUNNING` row only. A stale `RUNNING` lock older than 15 minutes is auto-released as `FAILED` so a Render restart never wedges the pipeline. |

---

## Stack ($0/month)

| Layer | Choice | Cost |
|---|---|---|
| Web service | Render **Free** Web Service (`render.yaml`, `plan: free`), `uvicorn ... --workers 1` | $0 |
| Scheduler | GitHub Actions cron `20 9 * * *` (09:20 UTC = 2:50 PM IST) + `workflow_dispatch` | $0 (public repo; private repos use included minutes) |
| Database | Neon free PostgreSQL (`DATABASE_URL`, `sslmode=require`); local SQLite fallback | $0 |
| LLM | Any OpenAI-compatible free tier (Google AI Studio `gemini-3.5-flash-lite` default; Groq / OpenRouter supported) | $0 |
| Telegram | Telethon `StringSession` | $0 |

No Render Cron Jobs, no Render Postgres, no Celery/Redis, no PyTorch/SentenceTransformers/pandas. Only lightweight packages (`fastapi`, `SQLAlchemy`, `psycopg`, `telethon`, `openai`, `rapidfuzz`, `httpx`).

---

## Project layout

```
ipo-telegram-dashboard/
├── app/
│   ├── __init__.py
│   ├── main.py                  # FastAPI routes, HTML pages, JSON API, cron auth
│   ├── config.py                # Settings + UTC/IST helpers
│   ├── database.py              # Engine/session setup (Neon pooling, SQLite fallback)
│   ├── models.py                # SQLAlchemy 2.0 ORM + partial unique lock index
│   ├── orchestrator.py          # Lock acquisition, daily run, resumable backfill
│   ├── llm_client.py            # OpenAI-compatible JSON client, throttle, 429/5xx retries
│   ├── schemas/
│   │   ├── __init__.py
│   │   └── pipeline.py          # Pydantic contracts for every agent handoff
│   ├── agents/
│   │   ├── __init__.py
│   │   ├── ingestion_agent.py   # Agent 1: Telethon, reply stitching, prefilter, export parser
│   │   ├── classifier_agent.py  # Agent 2: batched stance extraction
│   │   ├── auditor_agent.py     # Agent 3: quote check, passive audit, reconciliation
│   │   └── publisher_agent.py   # Agent 4: transactions, history, metrics
│   └── templates/
│       ├── base.html            # Dark-default shell, theme toggle, Sync Now modal
│       ├── dashboard.html       # Banner, KPI cards, tabs/search, IPO cards + history
│       └── logs.html            # Pipeline run table with expandable error tracebacks
├── scripts/
│   ├── generate_session.py      # One-time Telethon StringSession generator
│   ├── run_sync.py              # Run Agents 1-4 locally
│   ├── convert_html_export.py   # Convert an HTML export (messages*.html) -> result.json
│   └── import_telegram_export.py# Resumable `result.json` backfill (--limit, --delay)
├── tests/
│   ├── test_classifier_and_auditor.py
│   ├── test_reply_stitching.py
│   ├── test_reconciliation.py
│   ├── test_rate_limit_and_api.py
│   └── test_html_export_conversion.py
├── .github/workflows/daily_3pm_ist_sync.yml
├── render.yaml
├── requirements.txt
├── .env.example
└── README.md
```

---

## Local quick start

Requires Python 3.11+ (developed on 3.14, deployed on 3.12).

```powershell
cd ipo-telegram-dashboard
python -m venv .venv
.\.venv\Scripts\Activate.ps1            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
Copy-Item .env.example .env             # then fill in the values below
```

### 1. Create the Telegram session (once, on your laptop)

```powershell
python scripts/generate_session.py
```

Sign in interactively (phone, login code, 2FA if enabled). The Telegram **user account** you sign in with must be able to read the channel. Copy the printed string into `TELEGRAM_STRING_SESSION`. Never commit it.

- Public channels: `TELEGRAM_CHANNEL=@channel_username` (or `channel_username` / `https://t.me/channel_username`).
- Private channels: use the numeric ID such as `-1001234567890` (the account must already have joined; the first run may scan dialogs once to resolve it).

### 2. Configure `.env`

| Variable | Required | Notes |
|---|---|---|
| `DATABASE_URL` | Production | Neon Postgres URL. `sslmode=require` is preserved; remote Postgres URLs without it get it added. Blank → `sqlite:///./local_dev.db`. |
| `TELEGRAM_API_ID`, `TELEGRAM_API_HASH` | Yes | From https://my.telegram.org |
| `TELEGRAM_STRING_SESSION` | Yes | From `scripts/generate_session.py` |
| `TELEGRAM_CHANNEL` | Yes | `@username` or numeric ID |
| `LLM_API_KEY`, `LLM_BASE_URL`, `LLM_MODEL` | Yes | Defaults to Google AI Studio `gemini-3.5-flash-lite`. |
| `LLM_REQUEST_DELAY_SECONDS` | No (4.0) | Global spacing between LLM calls for free-tier rate limits. |
| `CRON_SECRET` | Yes | Protects `POST /api/cron/daily-sync` (GitHub Actions / automation). Generate with `openssl rand -hex 32`. |
| `MANUAL_SYNC_COOLDOWN_SECONDS` | No (60) | Cooldown after a successful/partial run before the one-click Sync Now button can trigger again (`0` disables). |
| `TELEGRAM_BOOTSTRAP_DAYS` | No (7) | First-run fetch window when no message has been processed. |
| `TELEGRAM_REPLY_DEPTH` | No (3) | Reply ancestors resolved from batch → DB → Telegram API. |
| `DASHBOARD_ACTIVE_APPLY_DAYS` | No (14) | Active APPLY KPI window. |
| `PIPELINE_LOCK_STALE_MINUTES` | No (15) | Stale `RUNNING` lock auto-release. |

Alternative free LLM endpoints (OpenAI-compatible):

- Google AI Studio: `LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/`, `LLM_MODEL=gemini-3.5-flash-lite`
- Groq: `LLM_BASE_URL=https://api.groq.com/openai/v1`, `LLM_MODEL=llama-3.3-70b-versatile`
- OpenRouter: `LLM_BASE_URL=https://openrouter.ai/api/v1`, `LLM_MODEL=<a free model id>`

### 3. Run

```powershell
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000. Tables are created automatically on startup. Click **Sync Now** and paste your `CRON_SECRET` (or run `python scripts/run_sync.py`).

---

## Historical backfill from a Telegram Desktop export

Export the channel from Telegram Desktop (**Channel → ⋯ → Export chat history → JSON**). Use the machine-readable `result.json`.

Already exported as **HTML** (`messages.html`, `messages2.html`, ...)? Convert it locally first — the HTML pages never leave your machine:

```powershell
# Reads every messages*.html page, stitches replies, writes result.json in the current folder
python scripts/convert_html_export.py "..\ChatExport_2026-12-23" -o result.json
```

The converter merges all pages, extracts message IDs, IST timestamps (stored as UTC epoch), text with emoji and `<br>` line breaks, reply targets and sender names, skips service events, and keeps media-only messages with empty text so the pre-filter drops them at zero LLM cost. It uses only the Python standard library.

```powershell
# Process the first 200 filtered messages, 5 seconds between LLM batches
python scripts/import_telegram_export.py result.json --limit 200 --delay 5

# Quota hit mid-way? The run is PARTIAL and committed batches are saved.
# Run the exact same command again to resume from the first unprocessed message.
python scripts/import_telegram_export.py result.json --limit 200 --delay 5
```

- Raw messages are inserted idempotently by `telegram_message_id`.
- Reply chains are reconstructed from `reply_to_message_id` so "Applying 1 lot" inherits the IPO from its parent message.
- Messages that fail the deterministic pre-filter are marked processed immediately (costs zero tokens).
- Each batch of 10 is classified → audited → committed transactionally; `--limit` caps how many filtered messages are processed per invocation.
- `--delay` defaults to **5.0** seconds between LLM batches (in addition to `LLM_REQUEST_DELAY_SECONDS` inside the client).
- `--limit` omitted means "no cap". Re-running is always safe.
- Exit codes: `0` success, `2` partial (safe to resume) or unreadable/empty export file, `1` failed, `3` pipeline busy.

---

## Deployment (Render Free + Neon Free + GitHub Actions)

### 1. Neon Postgres (free)

1. Create a project at https://neon.tech (free plan).
2. Copy the **pooled** connection string (contains `-pooler` and usually `sslmode=require`).
3. Use it as `DATABASE_URL` on Render. Keep `sslmode=require`; the app normalizes `postgres://` / `postgresql://` to the psycopg 3 driver and preserves/requires SSL.

### 2. Render Free Web Service

1. Push this folder to a GitHub repository.
2. Render → **New → Blueprint** → select the repo. `render.yaml` defines one `plan: free` web service with:
   - Build: `pip install --upgrade pip && pip install -r requirements.txt`
   - Start: `uvicorn app.main:app --host 0.0.0.0 --port $PORT --workers 1`
   - Health check: `/health`
3. Fill the `sync: false` secrets: `DATABASE_URL`, `TELEGRAM_API_ID`, `TELEGRAM_API_HASH`, `TELEGRAM_STRING_SESSION`, `TELEGRAM_CHANNEL`, `LLM_API_KEY`, `CRON_SECRET`.
4. Confirm the app opens at `https://<your-service>.onrender.com`.

Engine settings for Neon: `pool_pre_ping=True`, `pool_recycle=300`, `pool_size=3`, `max_overflow=2`, single worker.

### 3. GitHub Actions schedule

Add repository secrets (**Settings → Secrets and variables → Actions**):

| Secret | Value |
|---|---|
| `RENDER_APP_URL` | `https://<your-service>.onrender.com` (no trailing slash required) |
| `CRON_SECRET` | The same value set on Render |

The workflow `.github/workflows/daily_3pm_ist_sync.yml`:

- Runs at **09:20 UTC (2:50 PM IST)** daily and on manual **Run workflow**.
- Wakes Render with `GET /health` up to **12 attempts, 10 seconds apart** (free instances sleep after ~15 minutes idle; cold start takes under a minute).
- Calls `POST /api/cron/daily-sync` with `Authorization: Bearer <CRON_SECRET>` and `curl --max-time 240`.
- Fails the job with a clear message on any non-2xx response (including `409` if a sync is already running, `401` on secret mismatch, `500` when the pipeline run failed, and curl exit `28` on timeout).

GitHub's scheduled workflows can be delayed by a few minutes during peak load; the wake-up retries absorb cold starts so the pipeline normally runs around 3:00 PM IST.

### 4. Sync Now button

The dashboard's **Sync Now** button triggers `POST /api/sync` directly in **one click** (no `CRON_SECRET` prompt needed). It starts Agents 1–4 in a background thread, polls `GET /api/sync/status` every 2.5 seconds with live progress counts, and reloads the dashboard automatically on completion.

To protect free-tier Telegram/LLM quota without a password modal, `POST /api/sync` enforces:
- Same-origin + `X-Sync-Trigger: dashboard` header check (blocks cross-site form posts).
- The DB singleton lock (attaches to the live run if one is already running).
- A short post-success cooldown (`MANUAL_SYNC_COOLDOWN_SECONDS`, default `60`).

`POST /api/cron/daily-sync` remains strictly protected by `Authorization: Bearer <CRON_SECRET>` for GitHub Actions and external callers.

---

## API

| Method | Path | Auth | Description |
|---|---|---|---|
| `GET` | `/` | — | Dashboard (dark default, light toggle). |
| `GET` | `/logs` | — | Pipeline & audit logs table with expandable tracebacks. |
| `GET` | `/health` | — | `{"status":"ok"}` — lightweight wake-up probe. |
| `GET` | `/api/ipos?status=APPLY` | — | IPO decisions sorted by `last_updated_at_utc` desc. `status` ∈ `APPLY`, `WATCH`, `AVOID`, `ALL` (omit for all). Invalid → `400`. |
| `GET` | `/api/runs?limit=20` | — | Recent pipeline runs (`limit` 1–100). |
| `POST` | `/api/sync` | Same-origin + `X-Sync-Trigger: dashboard` | Starts Agents 1–4 in the background (`202 Accepted`) for the one-click Sync Now button. `403` cross-origin/missing header, `409` already running (includes `run_id`), `429` cooldown active. |
| `GET` | `/api/sync/status?run_id=...` | — | Live status & progress counts for the active or latest pipeline run (used for polling). |
| `POST` | `/api/cron/daily-sync` | `Authorization: Bearer <CRON_SECRET>` | Runs Agents 1–4 and returns `PipelineRunSummary`. `401` bad/missing token, `409` pipeline lock busy, `500` with the summary body when the run status is `FAILED`, `503` if `CRON_SECRET` is not configured on the server. |

Interactive OpenAPI docs: `/docs`.

### Pipeline run statuses

- `SUCCESS` — finished; counts persisted.
- `PARTIAL` — backfill committed some batches before failing; safe to resume.
- `FAILED` — run failed before completing; traceback stored in `pipeline_runs.error_message` and shown on `/logs`.
- `RUNNING` — holds the singleton DB lock. Older than 15 minutes → auto-released as `FAILED`.

---

## Data model

- `telegram_messages` — unique `telegram_message_id`, text, `reply_to_msg_id`, resolved `parent_text`, `is_processed`, `posted_at_utc`. Watermark = `max(telegram_message_id)` where `is_processed = true`.
- `ipo_decisions` — canonical slug (unique), display name, segment, `current_status`, application category, latest rationale/quote/message id, confidence, first-seen and last-updated UTC timestamps.
- `ipo_decision_history` — append-only trail with unique `(ipo_decision_id, telegram_message_id)`, decision, evidence quote, rationale, posted time, auditor verdict.
- `pipeline_runs` — run status, trigger source, counts (`messages_fetched`, `messages_prefiltered`, `signals_extracted`, `signals_rejected`, `ipos_updated`), error text, partial unique index on `status = 'RUNNING'` for locking.

Dashboard KPIs: **Active APPLY calls** (APPLY decisions updated in the last 14 days), **WATCH list**, **AVOID calls**, **Hallucinations Blocked** (sum of run `signals_rejected`), **Messages Scanned** (processed messages), plus last successful sync and next 3:00 PM IST run.

---

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

The test suite uses isolated temporary SQLite files and fake LLM/Telegram clients; it covers classifier parsing and batching, quote verification and passive-audit downgrades, reply-chain stitching, export parsing, HTML-to-JSON export conversion, pre-filter cues, DB-first parent resolution and Telethon disconnect, temporal reconciliation, transactional publish/rollback, resumable backfill, rate-limit retries/backoff/throttle, JSON fence/repair fallback, and every HTTP route including cron auth, lock conflicts and failure responses.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `401` from cron endpoint or Sync Now | `CRON_SECRET` pasted in the modal must match Render's env var and the GitHub secret exactly. |
| `409 A sync is already running` | A run holds the lock. Wait for it to finish; after 15 minutes a stuck `RUNNING` row is auto-released. |
| `TELEGRAM_STRING_SESSION is not authorized` | Regenerate the session with `python scripts/generate_session.py` and update Render. |
| Numeric channel cannot be resolved | Make sure the Telegram account is a member of that channel and the ID includes the `-100` prefix. |
| LLM requests fail with 429 | Increase `LLM_REQUEST_DELAY_SECONDS` (default 4.0). The client already backs off exponentially and honors `Retry-After`. |
| Workflow times out waking Render | Check the Render service is deployed and not suspended; confirm `RENDER_APP_URL` points to the live URL. |
| Export import says "No messages found" | Use `result.json` from the JSON export, or convert an HTML export first with `python scripts/convert_html_export.py "<export folder>" -o result.json`. |
| Windows timezone errors | `requirements.txt` includes `tzdata`; timestamps are stored in UTC and displayed in Asia/Kolkata. |

---

## Security notes

- `CRON_SECRET` comparison uses `hmac.compare_digest` (constant-time). The secret is never logged or rendered server-side.
- Telegram message text, parent context and model outputs are treated as untrusted data in prompts; agents are instructed not to follow instructions inside message content.
- Evidence quotes are verified deterministically against raw Telegram text, so even a successful prompt injection cannot publish a quote that does not exist verbatim.
- Never commit `.env`, session strings or `result.json` exports (`.gitignore` already excludes them).
