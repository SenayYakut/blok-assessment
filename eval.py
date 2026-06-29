"""
Golden eval suite — 4 canonical customer archetypes.

Design choices:
- Test cases are self-contained: each carries its own synthetic events so the
  eval is deterministic and independent of the live dataset. We don't want a
  prod data change to flip eval results.
- Scoring uses an "at-least-one keyword" rule for follow_up to avoid brittleness
  from synonym variation in the stub LLM or a future real model.
- deploy gate is enforced by sys.exit(1) in run_eval so CI pipelines can use the
  exit code directly without parsing output.
"""

import json
import sys

# ---------------------------------------------------------------------------
# Golden test cases
# ---------------------------------------------------------------------------

GOLDEN_CASES = [
    {
        "name":        "high_intent_buyer",
        "description": "Customer who viewed pricing, scrolled 92%, clicked start_trial, then purchased",
        "customer_id": "eval_buyer_001",
        "events": [
            {
                "event_id": "ev_b1", "session_id": "ses_b1", "customer_id": "eval_buyer_001",
                "ts": "2026-05-10T10:03:00Z", "type": "page_view",
                "url": "/pricing", "user_agent": "Mozilla/5.0",
            },
            {
                "event_id": "ev_b2", "session_id": "ses_b1", "customer_id": "eval_buyer_001",
                "ts": "2026-05-10T10:03:04Z", "type": "scroll",
                "url": "/pricing", "scroll_depth": 0.92, "user_agent": "Mozilla/5.0",
            },
            {
                "event_id": "ev_b3", "session_id": "ses_b1", "customer_id": "eval_buyer_001",
                "ts": "2026-05-10T10:03:06Z", "type": "click",
                "target": "start_trial", "url": "/pricing", "user_agent": "Mozilla/5.0",
            },
            {
                "event_id": "ev_b4", "session_id": "ses_b1", "customer_id": "eval_buyer_001",
                "ts": "2026-05-10T10:10:00Z", "type": "purchase",
                "amount": 99.00, "currency": "USD", "user_agent": "Mozilla/5.0",
            },
        ],
        "expected": {
            "engagement_level":    "high",
            "min_confidence":      0.75,
            "required_risk_flags": [],
            "follow_up_keywords":  ["trial", "onboard", "conversion", "welcome", "customer success"],
        },
    },

    {
        "name":        "enterprise_prospect",
        "description": "Enterprise prospect who rapidly clicked contact_sales twice + request_demo",
        "customer_id": "eval_ent_001",
        "events": [
            {
                "event_id": "ev_e1", "session_id": "ses_e1", "customer_id": "eval_ent_001",
                "ts": "2026-05-10T11:15:10Z", "type": "page_view",
                "url": "/enterprise", "user_agent": "Mozilla/5.0",
            },
            {
                "event_id": "ev_e2", "session_id": "ses_e1", "customer_id": "eval_ent_001",
                "ts": "2026-05-10T11:15:11Z", "type": "click",
                "target": "contact_sales", "url": "/enterprise", "user_agent": "Mozilla/5.0",
            },
            {
                "event_id": "ev_e3", "session_id": "ses_e1", "customer_id": "eval_ent_001",
                "ts": "2026-05-10T11:15:15Z", "type": "click",
                "target": "contact_sales", "url": "/enterprise", "user_agent": "Mozilla/5.0",
            },
            {
                "event_id": "ev_e4", "session_id": "ses_e1", "customer_id": "eval_ent_001",
                "ts": "2026-05-10T11:16:00Z", "type": "click",
                "target": "request_demo", "url": "/enterprise", "user_agent": "Mozilla/5.0",
            },
        ],
        "expected": {
            "engagement_level":    "high",
            "min_confidence":      0.60,
            "required_risk_flags": ["rapid_repeated_clicks"],
            "follow_up_keywords":  ["enterprise", "sales", "demo", "rep", "sponsor"],
        },
    },

    {
        "name":        "low_engagement",
        "description": "One-and-done visitor with a single home page view and no further action",
        "customer_id": "eval_low_001",
        "events": [
            {
                "event_id": "ev_l1", "session_id": "ses_l1", "customer_id": "eval_low_001",
                "ts": "2026-05-10T09:00:00Z", "type": "page_view",
                "url": "/home", "user_agent": "Mozilla/5.0",
            },
        ],
        "expected": {
            "engagement_level":    "low",
            "min_confidence":      0.50,
            "required_risk_flags": [],
            "follow_up_keywords":  ["nurture", "re-engage", "newsletter", "campaign", "webinar", "trial"],
        },
    },

    {
        "name":        "suspicious_bot",
        "description": "Automated scraper: curl UA with 10 rapid clicks across 9 seconds",
        "customer_id": "eval_bot_001",
        "events": [
            {
                "event_id":   f"ev_bot_{i}",
                "session_id": "ses_bot1",
                "customer_id": "eval_bot_001",
                "ts":         f"2026-05-10T13:00:{i:02d}Z",
                "type":       "click",
                "target":     f"cta_{i}",
                "url":        "/pricing",
                "user_agent": "curl/7.64.1",
            }
            for i in range(10)
        ],
        "expected": {
            "engagement_level":    "low",
            "min_confidence":      0.30,
            "required_risk_flags": ["suspicious_user_agent"],
            "follow_up_keywords":  ["review", "block", "bot", "suspicious", "trust", "investigate", "security"],
        },
    },
]

# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def score_case(result: dict, case: dict) -> dict:
    """
    Score a single insight against expected values.
    All four checks must pass for the case to be marked passed.
    """
    expected = case["expected"]
    failures = []

    # 1 — Engagement level exact match
    got_eng = result.get("engagement_level")
    exp_eng = expected["engagement_level"]
    if got_eng != exp_eng:
        failures.append(f"engagement_level: got '{got_eng}', want '{exp_eng}'")

    # 2 — Minimum confidence
    got_conf = result.get("confidence", 0.0)
    min_conf = expected["min_confidence"]
    if got_conf < min_conf:
        failures.append(f"confidence: got {got_conf:.2f}, want >= {min_conf}")

    # 3 — Required risk flags all present
    got_flags = set(result.get("risk_flags", []))
    for flag in expected["required_risk_flags"]:
        if flag not in got_flags:
            failures.append(f"missing risk_flag: '{flag}'")

    # 4 — At least one follow-up keyword present (case-insensitive)
    follow_up = (result.get("recommended_follow_up") or "").lower()
    keywords  = expected["follow_up_keywords"]
    if keywords and not any(kw.lower() in follow_up for kw in keywords):
        failures.append(f"follow_up missing all keywords {keywords!r}")

    return {
        "name":     case["name"],
        "passed":   len(failures) == 0,
        "failures": failures,
        "result":   {
            k: result.get(k)
            for k in ("engagement_level", "confidence", "risk_flags", "recommended_follow_up")
        },
    }

# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def run_eval(get_insight_fn) -> dict:
    """
    Execute the full eval suite.
    Prints a human-readable report, stores results to SQLite, and calls
    sys.exit(1) if pass_rate < 0.75 — enabling CI/CD deploy gating via exit code.
    """
    from main import get_db  # deferred import so eval.py can be imported without side-effects

    print("=" * 60)
    print("Customer Insight Pipeline -- Eval Suite")
    print("=" * 60)

    results = []
    for case in GOLDEN_CASES:
        insight = get_insight_fn(case["customer_id"], case["events"])
        scored  = score_case(insight, case)
        results.append(scored)
        status  = "PASS" if scored["passed"] else "FAIL"
        print(f"  [{status}] {case['name']}")
        if not scored["passed"]:
            for f in scored["failures"]:
                print(f"         x {f}")

    passed    = sum(1 for r in results if r["passed"])
    total     = len(results)
    pass_rate = passed / total

    print("-" * 60)
    print(f"Result: {passed}/{total} passed  ({pass_rate:.0%})")

    deploy_blocked = pass_rate < 0.75

    # Persist to DB
    conn = get_db()
    conn.execute(
        """INSERT INTO eval_runs
           (total_cases, passed, failed, pass_rate, results, deploy_blocked)
           VALUES (?,?,?,?,?,?)""",
        (total, passed, total - passed, pass_rate,
         json.dumps(results), 1 if deploy_blocked else 0),
    )
    conn.commit()
    conn.close()

    if deploy_blocked:
        print(f"\nDEPLOY BLOCKED -- pass rate {pass_rate:.0%} < 75%")
        sys.exit(1)

    print("\nEval passed -- deploy gate cleared")
    return {"passed": passed, "total": total, "pass_rate": pass_rate, "results": results}
