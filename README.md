# Customer Insight Pipeline

A FastAPI service that cleans raw customer events, engineers behavioral features, generates AI-powered insights, routes uncertain cases through a human review queue, and monitors output distributions for drift.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload
```

API docs: http://localhost:8000/docs

## Run the eval suite

```bash
python -c "from main import get_insight_for_eval; from eval import run_eval; run_eval(get_insight_for_eval)"
```

Exits 0 if ≥ 75% of cases pass, exits 1 (deploy blocked) otherwise.

## Architecture

```
RAW_EVENTS
    │
    ▼
clean_events()          ← 15 validation checks, logs to validation_log + rejected_events
    │
    ▼
engineer_features()     ← per-customer aggregates + risk flag detection
    │
    ▼
_call_llm()             ← stub LLM (swap body for real API call); tenacity retry wrapper
    │
    ▼
InsightOutput (Pydantic) ← validates engagement enum, confidence range, risk flags
    │
    ├─► insights_cache          (SQLite, per-customer)
    ├─► review_queue            (if confidence < 0.70 | risk_flags | enterprise)
    └─► insight_distributions   (every call; drives /monitor endpoints)
```

## Swapping in a real LLM

Replace the body of `_call_llm()` in `main.py`:

```python
import anthropic

client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from env

@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=8))
def _call_llm(customer_id: str, features: dict) -> dict:
    prompt = build_user_prompt(customer_id, features)
    msg = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=512,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": prompt}],
    )
    return json.loads(msg.content[0].text)
```

## Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | Liveness check + prompt version |
| GET | `/customers` | All customers with clean event counts |
| GET | `/customers/{id}/features` | Engineered features for one customer |
| GET | `/customers/{id}/insight` | Generate (or return cached) AI insight |
| GET | `/events/rejected` | All rejected events with reasons |
| GET | `/events/validation-log` | Full validation log |
| GET | `/review/queue` | Pending HITL items |
| POST | `/review/{id}/decision` | Submit approved / rejected / escalated |
| GET | `/review/stats` | Review queue summary |
| GET | `/monitor/distributions` | Engagement breakdown + confidence trend by day |
| GET | `/monitor/drift-alert` | Flag if distribution shifted > 20% vs 7-day baseline |
| GET | `/eval/run` | Run golden eval suite via HTTP |
| GET | `/eval/history` | Past eval run records |

## Cleaning checks (15)

1. Duplicate `event_id`
2. Duplicate content hash
3. Null `customer_id`
4. Invalid timestamp format
5. Future timestamp (> 5 min)
6. Invalid event type
7. Negative purchase amount
8. Zero purchase amount *(flagged, kept)*
9. Invalid currency code
10. Scroll depth outside 0–1
11. XSS in URL (`javascript:`, `<script`, `onerror=`)
12. Oversized text fields *(truncated at 2000 chars, not rejected)*
13. Suspicious user agent (`curl`, `wget`, `bot`, `scraper`)
14. Prompt injection in free-text fields
15. Bot session volume (> 200 events per session)

## Trade-offs & decisions

**Single-file design** — portable and easy to evaluate; in production split into `cleaning/`, `features/`, `llm/`, `api/` packages.

**SQLite over Postgres** — zero-dependency, ships in stdlib; swap `get_db()` for a connection pool when you need concurrent writers.

**Stub LLM** — deterministic and free; all retry/validation/caching logic is exercised by the stub. Swap `_call_llm()` body for a real API call without changing anything else.

**Features override LLM risk flags** — the cleaning pipeline detects flags deterministically; we never let a probabilistic model silently drop a confirmed signal.

**Cache with no TTL** — appropriate for a static event dataset; add `WHERE created_at > datetime('now', '-1 hour')` to the cache lookup for a live stream.

**Literal prompt-injection matching** — fast and auditable; a classifier would catch paraphrases but introduces a model-in-model dependency at ingestion time.
