# tests/simulate_traffic.py
#
# Phased simulation — each risk tier runs on its OWN endpoint and in sequence
# so global rates don't cross-contaminate between tiers.
#
# PHASE 1  (t=0–25s)   Normal users     → GET /          → 200 OK    (NORMAL)
# PHASE 2  (t=20–50s)  Medium risk      → GET /api/data  → RATE LIMITED
# PHASE 3  (t=25–50s)  Low risk         → GET /status    → MONITORED
# PHASE 4  (t=45s+)    High risk flood  → GET /login     → BLOCKED
#
# Key design choices that make the tiers work correctly:
#
#   Normal users:   5 users only, each in a DIFFERENT /24 subnet, 4-6s sleep.
#                   Keeps subnet_rate ≈ 0.2/IP and ep_rate ≈ 1 req/sec —
#                   well below any ML or rule threshold.
#
#   Medium risk:    ALL headers removed (anomaly=1.0), 0.5s sleep (2 req/sec).
#                   Signature C fires: confidence=0.55 → MEDIUM → RATE LIMITED.
#                   With the fixed combination logic, the rule's MEDIUM verdict
#                   takes precedence even though ML outputs ~99% confidence.
#
#   Low risk:       FULL browser headers (anomaly=0.0), 0.33s sleep (3 req/sec).
#                   No rule fires (Sig A needs rate≥10, Sig C needs anomaly≥1.0).
#                   ML sees elevated rate + zero entropy + no headers missing:
#                   confidence lands in 0.30–0.49 range → LOW → MONITORED.
#
#   High risk:      Existing flood attackers on /login — unchanged.
#
# Run:
#   python tests/simulate_traffic.py             ← full phased simulation
#   python tests/simulate_traffic.py progressive ← progressive block test only

import requests
import time
import random
import threading
import json

MIDDLEWARE_URL = "http://localhost:8000"


# ── Helper: parse response status ────────────────────────────────────────────

def parse_response(r) -> tuple[int, str]:
    """
    Returns (status_code, label) where label explains what happened.
      200      → forwarded normally (NORMAL or LOW/MONITORED)
      429 block→ blocked (HIGH risk)
      429 rate → rate-limited (MEDIUM risk)
      502      → target app not running (detection still worked)
    """
    code = r.status_code
    if code == 200:
        return code, "✅ PASSED  → forwarded"
    if code == 502:
        return code, "⚠  502  (target app unreachable — detection OK)"
    if code == 429:
        try:
            body = r.json()
            err  = body.get("error", "")
            if "blocked" in err.lower():
                blk = body.get("block_number", "?")
                sec = body.get("seconds_remaining", "?")
                return code, f"🔴 BLOCKED   → offence #{blk}, {sec}s remaining"
            if "rate" in err.lower():
                return code, "⏸  RATE-LIMITED → MEDIUM risk, request throttled"
        except Exception:
            pass
        return code, "429 (blocked or rate-limited)"
    return code, f"— HTTP {code}"


# ══════════════════════════════════════════════════════════════════════════════
# PHASE 1 — NORMAL TRAFFIC  (endpoint: GET /)
# ══════════════════════════════════════════════════════════════════════════════

def normal_user(user_id: int, duration: int = 55):
    """
    Simulates a real human browsing the homepage.

    Key design:
      • DIFFERENT /24 subnet per user  (10.200.<user_id>.1)
        → subnet_rate stays ≈ 0.2 req/sec per subnet  (no subnet flood signal)
      • Only 5 users total
        → endpoint_global_rate ≈ 1 req/sec  (5 × 0.2 req/sec)
      • Full browser headers  →  header_anomaly_score = 0.0
      • 4–6 second sleep     →  request_rate ≈ 0.2 req/sec

    No rule fires.  ML sees anomaly=0, low rate, low global rates → conf < 0.30
    → is_attack=False → request forwarded normally (200 OK or 502 if target down).
    """
    # Spread across completely different /24 subnets to avoid subnet_rate inflation
    fake_ip = f"10.200.{user_id}.1"
    headers = {
        "X-Forwarded-For" : fake_ip,
        "User-Agent"      : "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
        "Accept"          : "text/html",
        "Accept-Language" : "en-US,en;q=0.9",
    }
    end_time = time.time() + duration
    req_num  = 0
    while time.time() < end_time:
        req_num += 1
        try:
            r = requests.get(f"{MIDDLEWARE_URL}/", headers=headers, timeout=10)
            code, label = parse_response(r)
            print(f"  [NORMAL {user_id}] {fake_ip}  req#{req_num}  {label}")
        except Exception as e:
            print(f"  [NORMAL {user_id}] Error: {e}")
        time.sleep(random.uniform(4.0, 6.0))   # ≈ 0.2 req/sec — very low rate


# ══════════════════════════════════════════════════════════════════════════════
# PHASE 2 — MEDIUM RISK  (endpoint: GET /api/data)
# ══════════════════════════════════════════════════════════════════════════════

def medium_risk_bot(bot_id: int):
    """
    Generates MEDIUM risk traffic → RATE LIMITED.

    Detection path:
      - ALL 3 browser headers stripped  →  anomaly_score = 1.0
      - 0.5s sleep  →  2 req/sec
      - After ≈7 requests, rate window shows ≥1.5 req/sec
      → Signature C fires:  anomaly≥1.0 AND rate≥1.5
        confidence = 0.5 + (rate/20)*0.5 = 0.55  →  MEDIUM

    With the fixed combination logic (rule risk_level takes precedence):
      Even though ML gives ~99% confidence (HIGH), the rule's MEDIUM verdict
      is used for mitigation  →  apply_rate_limit() is called, NOT block_ip().

    Expected output:
      • First ≈7 requests: forwarded (rate not built up yet)
      • Request ≈8 onward: Sig C fires → RATE LIMITED applied
      • Subsequent requests (within 5s window): 429 rate-limited  ⏸
      • Every 5s: one request allowed through (rate limit window)
    """
    fake_ip = f"10.30.0.{bot_id}"
    print(f"\n  [MEDIUM-RISK {bot_id}] {fake_ip}  — no headers, 2 req/sec → /api/data → RATE LIMITED")

    session = requests.Session()
    session.headers.pop('User-Agent', None)
    session.headers.pop('Accept', None)
    # Accept-Language not a default in requests → all 3 headers absent → anomaly=1.0

    for i in range(25):
        try:
            r = session.get(
                f"{MIDDLEWARE_URL}/api/data",
                headers={"X-Forwarded-For": fake_ip},
                timeout=10
            )
            code, label = parse_response(r)
            print(f"  [MEDIUM-RISK {bot_id}] req {i+1:2d}/25  {label}")
        except Exception as e:
            print(f"  [MEDIUM-RISK {bot_id}] Error: {e}")
        time.sleep(0.5)   # 2 req/sec → Sig C fires at rate≥1.5 after ≈8 requests

    print(f"  [MEDIUM-RISK {bot_id}] Done")


# ══════════════════════════════════════════════════════════════════════════════
# PHASE 3 — LOW RISK  (endpoint: GET /status)
# ══════════════════════════════════════════════════════════════════════════════

def low_risk_browser(browser_id: int):
    """
    Generates LOW risk traffic → MONITORED (forwarded but logged).

    Detection path — Signature F:
      - ONE browser header missing (Accept-Language removed)
        → anomaly_score = 0.333  (1 of 3 headers absent)
        → Sig C will NOT fire  (needs anomaly ≥ 1.0)
        → Sig B will NOT fire  (needs anomaly ≥ 0.7)
        → Sig A will NOT fire  (needs rate ≥ 10)
        → Sig F fires when rate ≥ 1.0:
            confidence = 0.30 + 0.25×0.333 + 0.02×(rate-1) ≈ 0.38–0.42
            → risk_level = 'LOW'  (< 0.5)

    With the fixed combination logic, even if ML gives HIGH confidence,
    the rule's LOW verdict takes precedence → MONITORED (not blocked).

    Expected output:
      • Requests forwarded (200 or 502) — NOT blocked, NOT rate-limited
      • Mitigation log shows action='MONITORED' for these IPs
      • 'MONITORED' counter in dashboard increments
      • XAI shows Signature F explanation ("borderline suspicious")
    """
    fake_ip = f"10.40.{browser_id}.1"   # different /24 per browser
    print(f"\n  [LOW-RISK {browser_id}] {fake_ip}  — 1 header missing, 2 req/sec → /status → MONITORED")

    session = requests.Session()
    # Keep User-Agent and Accept — remove ONLY Accept-Language
    # → 1 of 3 expected browser headers missing → anomaly = 0.333
    # → Sig F fires (0.1 ≤ 0.333 < 0.8) when rate reaches ≥1.0 req/sec
    session.headers['User-Agent'] = "Mozilla/5.0 (compatible; ResearchBot/1.0)"
    session.headers['Accept']     = "application/json"
    # Accept-Language deliberately not set → anomaly = 0.333

    for i in range(20):
        try:
            r = session.get(
                f"{MIDDLEWARE_URL}/status",
                headers={"X-Forwarded-For": fake_ip},
                timeout=10
            )
            code, label = parse_response(r)
            # MONITORED traffic returns 200 (or 502), not 429
            tag = "  ← MONITORED" if code in (200, 502) else ""
            print(f"  [LOW-RISK {browser_id}] req {i+1:2d}/20  {label}{tag}")
        except Exception as e:
            print(f"  [LOW-RISK {browser_id}] Error: {e}")
        time.sleep(0.5)   # 2 req/sec — builds rate slowly; Sig F fires around req #6

    print(f"  [LOW-RISK {browser_id}] Done")


# ══════════════════════════════════════════════════════════════════════════════
# PHASE 4 — HIGH RISK ATTACKS  (endpoint: GET /login)
# ══════════════════════════════════════════════════════════════════════════════

def single_ip_attacker():
    """Sig A — single IP flood. 40 workers → ~20 req/sec → HIGH → BLOCKED."""
    fake_ip     = "10.0.0.1"
    NUM_WORKERS = 40
    PER_WORKER  = 15

    def worker():
        session = requests.Session()
        session.headers.pop('User-Agent', None)
        session.headers.pop('Accept', None)
        for _ in range(PER_WORKER):
            try:
                session.get(f"{MIDDLEWARE_URL}/login",
                            headers={"X-Forwarded-For": fake_ip}, timeout=10)
            except Exception:
                pass

    print(f"\n  [SIG-A] {fake_ip}  — 40-worker flood → HIGH → BLOCKED")
    threads = [threading.Thread(target=worker, daemon=True) for _ in range(NUM_WORKERS)]
    for t in threads: t.start()
    for t in threads: t.join()
    print(f"  [SIG-A] Done")


def sig_b_fast_botnet(bot_id: int):
    """Sig B — 7 workers per bot, anomaly=0.667, below rule threshold → ML catches it."""
    fake_ip     = f"10.10.{bot_id}.1"
    NUM_WORKERS = 7
    PER_WORKER  = 10

    def worker():
        session = requests.Session()
        session.headers.pop('Accept', None)
        for _ in range(PER_WORKER):
            try:
                session.get(f"{MIDDLEWARE_URL}/login",
                            headers={"X-Forwarded-For": fake_ip}, timeout=10)
            except Exception:
                pass

    print(f"  [SIG-B {bot_id}] {fake_ip}  — 7 workers, partial headers → ml_model → BLOCKED")
    threads = [threading.Thread(target=worker, daemon=True) for _ in range(NUM_WORKERS)]
    for t in threads: t.start()
    for t in threads: t.join()


def sig_c_scanner():
    """Sig C — all headers stripped, 5 workers → HIGH confidence → BLOCKED."""
    fake_ip     = "10.99.0.1"
    NUM_WORKERS = 5
    PER_WORKER  = 10

    def worker():
        session = requests.Session()
        session.headers.pop('User-Agent', None)
        session.headers.pop('Accept', None)
        for _ in range(PER_WORKER):
            try:
                session.get(f"{MIDDLEWARE_URL}/login",
                            headers={"X-Forwarded-For": fake_ip}, timeout=10)
            except Exception:
                pass

    print(f"\n  [SIG-C] {fake_ip}  — all headers stripped, 5 workers → HIGH → BLOCKED")
    threads = [threading.Thread(target=worker, daemon=True) for _ in range(NUM_WORKERS)]
    for t in threads: t.start()
    for t in threads: t.join()


def sig_d_subnet_botnet(bot_num: int):
    """Sig D — 10 bots all from 10.20.30.x same /24 subnet → subnet_rate triggers."""
    fake_ip = f"10.20.30.{bot_num}"
    session = requests.Session()
    session.headers.pop('Accept', None)
    for _ in range(12):
        try:
            session.get(f"{MIDDLEWARE_URL}/login",
                        headers={"X-Forwarded-For": fake_ip}, timeout=10)
        except Exception:
            pass


def botnet_attacker(bot_id: int):
    """Sig E — distributed botnet, different IPs, moderate rate."""
    fake_ip = f"172.16.{random.randint(0,255)}.{bot_id}"
    headers = {"X-Forwarded-For": fake_ip, "User-Agent": "python-requests/2.28.0"}
    for _ in range(50):
        try:
            requests.get(f"{MIDDLEWARE_URL}/login", headers=headers, timeout=10)
        except Exception:
            pass
        time.sleep(0.2)


def spoofed_ip_attacker():
    """Sig E spoofed — random IP per request, floods /login endpoint."""
    print(f"\n  [SIG-E] Spoofed IPs — random IP every request → BLOCKED")
    for _ in range(100):
        fake_ip = (f"{random.randint(1,255)}.{random.randint(0,255)}."
                   f"{random.randint(0,255)}.{random.randint(1,255)}")
        try:
            requests.get(f"{MIDDLEWARE_URL}/login",
                         headers={"X-Forwarded-For": fake_ip}, timeout=10)
        except Exception:
            pass
        time.sleep(0.1)


def ml_only_attacker():
    """ML-only — rate=4/sec, anomaly=0.667, all 5 rules bypass → XGBoost catches."""
    fake_ip = "10.50.0.1"
    print(f"\n  [ML-ONLY] {fake_ip}  — all rules bypassed → ml_model → BLOCKED")
    session = requests.Session()
    session.headers.pop('Accept', None)
    for i in range(80):
        try:
            session.get(f"{MIDDLEWARE_URL}/login",
                        headers={"X-Forwarded-For": fake_ip}, timeout=10)
        except Exception:
            pass
        time.sleep(0.25)


# ══════════════════════════════════════════════════════════════════════════════
# PHASE 5 — UNKNOWN PATTERN ATTACKERS
# These are specifically designed to BYPASS ALL 6 RULES but still get caught
# by the ML model → detection_method='ml_model' → saved to new_patterns.csv
#
# Rule bypass logic for each attacker:
#   Sig A: needs rate >= 10          → all stay at 4–6 req/sec
#   Sig B: needs anomaly >= 0.7      → all stay at anomaly 0.333–0.667
#   Sig C: needs anomaly >= 1.0      → never remove all headers
#   Sig D: needs subnet_rate >= 4    → each attacker uses its own /24 subnet
#   Sig E: needs endpoint_rate >= 8  → spread across different endpoints
#   Sig F: needs rate <= 3           → all stay above 3 req/sec
#
# Result: No rule fires → detection_method='ml_model' → HIGH/MEDIUM →
#         saved to ml_model/dataset/new_patterns.csv → retraining triggered
#         when 50 patterns accumulate.
# ══════════════════════════════════════════════════════════════════════════════

def unknown_pattern_slowdrip(attacker_id: int):
    """
    Unknown Pattern 1 — "Slow Drip" attacker.

    Behaviour:
      - Rate: 5 req/sec  (above human pace but below Sig A's 10 threshold)
      - 2 of 3 browser headers removed  → anomaly = 0.667
        (below Sig B's 0.7 threshold → Sig B does NOT fire)
      - Hits one endpoint repeatedly → endpoint entropy ≈ 0
      - Each attacker has its own /24 subnet → subnet_rate stays low

    Why no rule fires:
      Sig A: rate=5 < 10 ✗
      Sig B: anomaly=0.667 < 0.7 ✗
      Sig C: anomaly=0.667 < 1.0 ✗
      Sig D: subnet_rate < 4 (own subnet) ✗
      Sig E: endpoint_rate < 8 (few IPs) ✗
      Sig F: rate=5 > 3 ✗   ← Sig F only fires at 1–3 req/sec

    Why ML fires:
      High rate + zero endpoint diversity + missing headers =
      exact pattern of a Goldeneye DDoS bot from the CCE training data.

    → detection_method='ml_model' → CAPTURED to new_patterns.csv
    """
    fake_ip  = f"10.60.{attacker_id}.1"   # unique /24 per attacker
    endpoint = f"/api/search"
    print(f"  [UNKNOWN-1 slowdrip {attacker_id}] {fake_ip}  "
          f"rate=5/s anomaly=0.667 → rule bypass → ML capture")

    session = requests.Session()
    # Remove User-Agent AND Accept (2 of 3 headers) → anomaly = 0.667
    # Keep Accept-Language so anomaly stays below Sig B's 0.7 threshold
    session.headers.pop('User-Agent', None)
    session.headers.pop('Accept', None)
    session.headers['Accept-Language'] = "en-US"

    for i in range(60):
        try:
            session.get(
                f"{MIDDLEWARE_URL}{endpoint}",
                headers={"X-Forwarded-For": fake_ip},
                timeout=10
            )
        except Exception:
            pass
        time.sleep(0.2)   # 5 req/sec — above Sig F's max (3), below Sig A's min (10)

    print(f"  [UNKNOWN-1 slowdrip {attacker_id}] Done")


def unknown_pattern_fakeua(attacker_id: int):
    """
    Unknown Pattern 2 — "Fake User-Agent" attacker.

    Behaviour:
      - Rate: 4 req/sec
      - Sends a fake/non-browser User-Agent (tool string, not a real browser)
        → header_anomaly_score = 0.333 (User-Agent present but suspicious)
      - Only Accept-Language is missing → anomaly stays low
      - Hits a single endpoint → entropy = 0
      - Unique /24 subnet per attacker

    Why no rule fires:
      All rules need anomaly >= 0.7 or rate >= 10 — this stays below both.
      Sig F caps at rate <= 3 — this runs at 4 req/sec → Sig F skipped.

    Why ML fires:
      The CCE dataset's Goldeneye bots had a specific request pattern —
      high rate, same endpoint, non-browser characteristics.
      ML learned this subtle combination even when individual thresholds
      don't cross the rule boundaries.

    → detection_method='ml_model' → CAPTURED to new_patterns.csv
    """
    fake_ip  = f"10.61.{attacker_id}.1"
    endpoint = "/api/products"
    print(f"  [UNKNOWN-2 fakeua {attacker_id}] {fake_ip}  "
          f"rate=4/s fake-UA anomaly=0.333 → rule bypass → ML capture")

    session = requests.Session()
    # Use a clearly non-browser tool string for User-Agent
    # Remove Accept-Language only → anomaly = 0.333 (1 of 3 headers odd/missing)
    session.headers['User-Agent'] = "GoldenEye/1.0 (DDoS)"
    session.headers['Accept']     = "*/*"
    # No Accept-Language header

    for i in range(60):
        try:
            session.get(
                f"{MIDDLEWARE_URL}{endpoint}",
                headers={"X-Forwarded-For": fake_ip},
                timeout=10
            )
        except Exception:
            pass
        time.sleep(0.25)   # 4 req/sec

    print(f"  [UNKNOWN-2 fakeua {attacker_id}] Done")


def unknown_pattern_distributed(attacker_id: int):
    """
    Unknown Pattern 3 — "Low-and-Slow Distributed" attacker.

    Behaviour:
      - 4 bots all from the SAME /24 subnet BUT combined subnet_rate ≈ 3.5/sec
        (just below Sig D's threshold of 4 req/sec)
      - Each bot: rate = ~0.85 req/sec → 4 bots = 3.4 req/sec total
      - 2 headers removed → anomaly = 0.667
      - All hitting same endpoint → entropy ≈ 0

    Why no rule fires:
      Sig D: subnet_rate = 3.4 < 4 ✗  (just below the threshold — evades Sig D)
      Sig B: anomaly = 0.667 < 0.7 ✗
      All other sigs: rate per IP too low ✗

    Why ML fires:
      Multiple coordinated IPs with missing headers, same endpoint,
      elevated combined rate — the ML model learned this pattern
      from the CCE botnet traffic even when per-IP rates are low.

    → detection_method='ml_model' → CAPTURED to new_patterns.csv
    """
    # All 4 bots share the same /24 subnet: 10.62.attacker_id.x
    fake_ip  = f"10.62.{attacker_id}.{attacker_id * 10}"
    endpoint = "/api/items"
    print(f"  [UNKNOWN-3 distributed {attacker_id}] {fake_ip}  "
          f"subnet_rate≈3.4 anomaly=0.667 → rule bypass → ML capture")

    session = requests.Session()
    session.headers.pop('User-Agent', None)
    session.headers.pop('Accept', None)
    session.headers['Accept-Language'] = "en"

    for i in range(50):
        try:
            session.get(
                f"{MIDDLEWARE_URL}{endpoint}",
                headers={"X-Forwarded-For": fake_ip},
                timeout=10
            )
        except Exception:
            pass
        time.sleep(1.17)   # ≈ 0.85 req/sec per bot × 4 bots = 3.4/sec combined

    print(f"  [UNKNOWN-3 distributed {attacker_id}] Done")


def run_unknown_pattern_phase():
    """
    Phase 5 — Unknown Pattern Demo.

    Launches 3 types of unknown pattern attackers simultaneously.
    All are designed to bypass all 6 rules → detection_method='ml_model'
    → their feature vectors get saved to ml_model/dataset/new_patterns.csv.

    Watch in the middleware logs for:
      CAPTURE | Unknown pattern from <ip> saved (conf=0.9xx) | total=X/50

    After 50 unknown patterns accumulate across runs, auto-retrain fires:
      AUTO-RETRAIN | Starting — reason=threshold_reached
      AUTO-RETRAIN | Merged XX new patterns into training_data.csv
      AUTO-RETRAIN | Complete ✓

    Check capture status at: GET http://localhost:8000/middleware/capture-status
    """
    print("\n" + "=" * 65)
    print("PHASE 5 — UNKNOWN PATTERN ATTACKERS")
    print("All designed to BYPASS rules → caught by ML only → CAPTURED")
    print("=" * 65)
    print("  Pattern 1 (slowdrip)     — rate=5/s, anomaly=0.667, /api/search")
    print("  Pattern 2 (fakeua)       — rate=4/s, anomaly=0.333, /api/products")
    print("  Pattern 3 (distributed)  — 4 bots, subnet_rate≈3.4, /api/items")
    print()
    print("  Watch logs for: CAPTURE | Unknown pattern saved")
    print("  Check progress: GET http://localhost:8000/middleware/capture-status")
    print("=" * 65)

    threads = []

    # Pattern 1: 3 slow-drip attackers (different subnets)
    for i in range(1, 4):
        threads.append(threading.Thread(
            target=unknown_pattern_slowdrip, args=(i,), daemon=True
        ))

    # Pattern 2: 3 fake-UA attackers (different subnets)
    for i in range(1, 4):
        threads.append(threading.Thread(
            target=unknown_pattern_fakeua, args=(i,), daemon=True
        ))

    # Pattern 3: 4 distributed bots (same /24, combined subnet_rate just below threshold)
    for i in range(1, 5):
        threads.append(threading.Thread(
            target=unknown_pattern_distributed, args=(i,), daemon=True
        ))

    for t in threads:
        t.start()
    for t in threads:
        t.join()

    # Check how many unknown patterns were captured
    try:
        r = requests.get(f"{MIDDLEWARE_URL}/middleware/capture-status", timeout=5)
        if r.status_code == 200:
            data = r.json()
            captured = data.get('new_patterns_captured', 0)
            threshold = data.get('retrain_threshold', 50)
            remaining = data.get('patterns_until_retrain', threshold)
            pct = data.get('progress_pct', 0)
            print(f"\n  📊 Capture Status:")
            print(f"     Unknown patterns saved : {captured}/{threshold}  ({pct}%)")
            print(f"     Patterns until retrain : {remaining}")
            if data.get('last_retrain'):
                lr = data['last_retrain']
                print(f"     Last auto-retrain      : {lr.get('timestamp')} "
                      f"({lr.get('patterns_merged')} patterns merged)")
    except Exception:
        print("\n  (Could not fetch capture status — check middleware is running)")

    print("\n✅ Phase 5 complete!")
    print("   Run this phase multiple times to accumulate 50 patterns and")
    print("   trigger automatic retraining.")


# ══════════════════════════════════════════════════════════════════════════════
# PROGRESSIVE BLOCK TEST
# ══════════════════════════════════════════════════════════════════════════════

def progressive_block_test():
    """
    Same IP gets blocked 3 times — block duration doubles each offence.
    Requires BASE_BLOCK_SECONDS=10 in .env (already set).

      Offence #1 → blocked 10s
      Offence #2 → blocked 20s
      Offence #3 → blocked 40s

    Watch in dashboard:
      'Currently Blocked IPs' table → Offence # increments, Expires In grows
      'Mitigation Log' tab          → 3 BLOCKED entries for 10.77.0.1
    """
    fake_ip = "10.77.0.1"
    print(f"\n{'='*60}")
    print(f"[PROGRESSIVE BLOCK TEST]  IP: {fake_ip}")
    print("  BASE_BLOCK_SECONDS=10  →  10s → 20s → 40s")
    print(f"{'='*60}")

    for offence_num in range(1, 4):
        print(f"\n  ── Offence #{offence_num} ──────────────────────────────────────")
        session = requests.Session()
        session.headers.pop('User-Agent', None)
        session.headers.pop('Accept', None)

        blocked = False
        for i in range(15):
            try:
                r = session.get(
                    f"{MIDDLEWARE_URL}/login",
                    headers={"X-Forwarded-For": fake_ip},
                    timeout=5
                )
                code, label = parse_response(r)
                print(f"  req {i+1:2d}  {label}")
                if r.status_code == 429:
                    try:
                        body     = r.json()
                        secs     = body.get("seconds_remaining", 10)
                        blk_num  = body.get("block_number", offence_num)
                        print(f"\n  ✅ Offence #{blk_num} confirmed — block duration: {secs}s")
                        print(f"     Dashboard → Offence # = {blk_num}, Expires in ≈{secs}s")
                        wait = secs + 2
                        print(f"  ⏳ Waiting {wait}s for block to expire...\n")
                        time.sleep(wait)
                    except Exception:
                        time.sleep(12)
                    blocked = True
                    break
            except Exception as e:
                print(f"  Error: {e}")
            time.sleep(0.05)

        if not blocked:
            print(f"  ⚠  Not blocked on offence #{offence_num} — check middleware is running")
            break

    print(f"\n  ✅ Progressive block test complete!")
    print(f"     Mitigation Log should show 3 BLOCKED entries for {fake_ip}")
    print(f"     with durations: 10s → 20s → 40s")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN PHASED SIMULATION
# ══════════════════════════════════════════════════════════════════════════════

def run_phased_simulation():
    """
    Phased simulation — risk tiers separated in time AND endpoint.

    Each tier uses its own URL path so endpoint_global_rate for one
    tier does not contaminate another:

      /           → normal users   (5 users, diff subnets)
      /api/data   → medium risk    (3 bots, no headers)
      /status     → low risk       (3 browsers, full headers, fast rate)
      /login      → high risk      (flood attackers)

    Expected dashboard after simulation:
    ┌──────────────────────┬──────────────────────────────────────────────────┐
    │ TOTAL REQUESTS       │ highest number  (all 4 tiers combined)           │
    │ ATTACKS DETECTED     │ < Total Requests (normal users not flagged)      │
    │ IPS BLOCKED NOW      │ high-risk IPs still in block window              │
    │ RATE LIMITED         │ ≥ 3  (medium-risk bots on /api/data)             │
    │ TOTAL MITIGATIONS    │ BLOCKED + RATE_LIMITED + MONITORED               │
    │ MONITORED            │ ≥ 3  (low-risk browsers on /status)              │
    └──────────────────────┴──────────────────────────────────────────────────┘
    """
    print("\n" + "=" * 65)
    print("PHASED DDoS SIMULATION — SEPARATED BY RISK TIER")
    print("=" * 65)
    print("PHASE 1  (now)      5 normal users  → GET /          → NORMAL")
    print("PHASE 2  (+20s)     3 medium bots   → GET /api/data  → RATE LIMITED")
    print("PHASE 3  (+25s)     3 low browsers  → GET /status    → MONITORED")
    print("PHASE 4  (+45s)     HIGH risk flood → GET /login     → BLOCKED")
    print("=" * 65)

    # ── PHASE 1: Normal users (5 only, different subnets) ─────────────────────
    print("\n▶  PHASE 1 — 5 normal users on GET /  (different /24 subnets, 4–6s sleep)")
    print("   Each user gets its own subnet: 10.200.1.1 … 10.200.5.1")
    normal_threads = [
        threading.Thread(target=normal_user, args=(i, 55), daemon=True)
        for i in range(1, 6)   # 5 users only — keeps ep_rate and subnet_rate low
    ]
    for t in normal_threads: t.start()

    print("   Waiting 20s for normal baseline to establish before adding bots...")
    time.sleep(20)

    # ── PHASE 2: Medium risk bots (Sig C → MEDIUM → rate limited) ────────────
    print("\n▶  PHASE 2 — 3 medium-risk bots on GET /api/data  (no headers, 2 req/sec)")
    print("   Sig C fires at rate≥1.5 → MEDIUM → RATE LIMITED (not blocked)")
    medium_threads = [
        threading.Thread(target=medium_risk_bot, args=(i,), daemon=True)
        for i in range(1, 4)
    ]
    for t in medium_threads: t.start()

    print("   Waiting 5s then starting low-risk browsers...")
    time.sleep(5)

    # ── PHASE 3: Low risk browsers (full headers, elevated rate → ML LOW) ────
    print("\n▶  PHASE 3 — 3 low-risk browsers on GET /status  (1 header missing, 2 req/sec)")
    print("   Sig F fires (anomaly=0.333, rate≥1) → confidence≈0.38 → LOW → MONITORED")
    low_threads = [
        threading.Thread(target=low_risk_browser, args=(i,), daemon=True)
        for i in range(1, 4)
    ]
    for t in low_threads: t.start()

    print("   Waiting 20s then launching HIGH risk attacks...")
    time.sleep(20)

    # ── PHASE 4: High risk attackers ─────────────────────────────────────────
    print("\n▶  PHASE 4 — HIGH risk attacks on GET /login")
    attack_threads = []

    attack_threads.append(threading.Thread(target=single_ip_attacker, daemon=True))

    for bot_id in range(1, 6):
        attack_threads.append(threading.Thread(target=sig_b_fast_botnet,
                                               args=(bot_id,), daemon=True))
    attack_threads.append(threading.Thread(target=sig_c_scanner, daemon=True))

    for bot_num in range(1, 11):
        attack_threads.append(threading.Thread(target=sig_d_subnet_botnet,
                                               args=(bot_num,), daemon=True))
    for bot_id in range(1, 11):
        attack_threads.append(threading.Thread(target=botnet_attacker,
                                               args=(bot_id,), daemon=True))
    attack_threads.append(threading.Thread(target=spoofed_ip_attacker, daemon=True))
    attack_threads.append(threading.Thread(target=ml_only_attacker, daemon=True))

    for t in attack_threads: t.start()

    # ── Wait for all threads ──────────────────────────────────────────────────
    for t in normal_threads + medium_threads + low_threads + attack_threads:
        t.join()

    # ── PHASE 5: Unknown pattern attackers ───────────────────────────────────
    print("\n▶  PHASE 5 — Unknown pattern attackers (rule bypass → ML capture)")
    run_unknown_pattern_phase()

    print("\n" + "=" * 65)
    print("✅  Simulation complete!")
    print("   Dashboard should now show:")
    print("   • Total Requests  >  Attacks Detected  (normal users forwarded)")
    print("   • RATE LIMITED    >= 3                 (medium bots on /api/data)")
    print("   • MONITORED       >= 3                 (low browsers on /status)")
    print("   • BLOCKED         = HIGH risk IPs      (flood attacks on /login)")
    print("   • new_patterns.csv growing             (unknown pattern captures)")
    print("=" * 65)


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    arg = sys.argv[1] if len(sys.argv) > 1 else ""
    if arg == "progressive":
        progressive_block_test()
    elif arg == "unknown":
        # Run ONLY the unknown pattern phase — useful for accumulating
        # patterns across multiple runs until the 50-pattern retrain threshold
        run_unknown_pattern_phase()
    else:
        run_phased_simulation()
