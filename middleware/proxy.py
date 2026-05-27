# middleware/proxy.py

import time
import json
import logging
import os
import sys
from collections import defaultdict, deque
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
import httpx
import csv
from pathlib import Path
from dotenv import load_dotenv
from ml_model.integrate import detector
from ml_model.retrain import retrain, get_retrain_history, get_false_positive_count
from ml_model.capture_patterns import save_unknown_pattern, get_new_pattern_count
from ml_model.auto_retrain import maybe_retrain, set_detector, get_retrain_history as get_auto_retrain_history
from ml_model.capture_normal import save_normal_sample, get_normal_sample_count, is_capture_complete

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from feature_extractor.extractor import IPTrafficStore, FeatureExtractor

load_dotenv()

# Register the live detector with auto_retrain so it can hot-reload the model
# after a retrain completes without restarting the middleware process.
set_detector(detector)

TARGET_URL = os.getenv("TARGET_APP_URL", "http://127.0.0.1:8001")
WINDOW_SECONDS = int(os.getenv("WINDOW_SIZE_SECONDS", "10"))

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("logs/middleware.log")
    ]
)
logger = logging.getLogger(__name__)

traffic_store = IPTrafficStore(window_seconds=WINDOW_SECONDS)
feature_extractor = FeatureExtractor(store=traffic_store)

app = FastAPI(title="DDoS Detection Middleware")

# ── Dashboard ─────────────────────────────────────────────────────────────────
# Serve the interactive dashboard at GET /dashboard
# The HTML file lives in dashboard/index.html relative to the project root.

_DASHBOARD_PATH = Path(__file__).parent.parent / "dashboard" / "index.html"

@app.get("/dashboard", response_class=HTMLResponse, include_in_schema=False)
async def serve_dashboard():
    """
    Interactive real-time security dashboard.
    Shows live traffic, attack detections, XAI explanations,
    blocked IPs, mitigation log, and admin unblock controls.
    Open http://localhost:8000/dashboard in your browser.
    """
    if not _DASHBOARD_PATH.exists():
        return HTMLResponse(
            content="<h2>Dashboard not found.</h2><p>Missing: dashboard/index.html</p>",
            status_code=404
        )
    return HTMLResponse(content=_DASHBOARD_PATH.read_text(encoding='utf-8'))


feature_log = []
attack_log  = []   # permanent list — attacks never get erased from here

# ── Week 5: Mitigation Data Structures ───────────────────────────────────────

# Blocklist: IP → {'expires_at': timestamp, 'reason': str, 'blocked_at': str}
# When block expires, IP is automatically unblocked on next request check.
blocked_ips = {}

# Block count: IP → how many times this IP has been blocked
# Used for progressive blocking (repeat offenders get longer blocks)
block_count = defaultdict(int)

# Rate limit tracker: IP → deque of request timestamps in last 5 seconds
# MEDIUM risk IPs are not blocked but are slowed down to 1 req/5sec
rate_limited_ips = defaultdict(deque)

# Mitigation log: every block/rate-limit action taken, with XAI explanation
# This satisfies Mesanite requirement:
# "Every mitigation action is logged with the explanation that triggered it"
mitigation_log = []

# Base block duration in seconds.
# Progressive blocking doubles this for repeat offenders:
#   1st block → 60s, 2nd → 120s, 3rd → 240s, 4th+ → 300s (capped)
BASE_BLOCK_SECONDS = int(os.getenv("BASE_BLOCK_SECONDS", "60"))

# Rate limit window: MEDIUM risk IPs allowed max 1 request per this many seconds
RATE_LIMIT_WINDOW = int(os.getenv("RATE_LIMIT_WINDOW", "5"))


# ── Global rate trackers (for distributed attack detection) ──────────────────
# These track activity across ALL IPs, not per-IP.
# Using the same 10-second rolling window as per-IP tracking.

# Endpoint tracker: how many total requests hit each URL path in the last 10s
endpoint_request_times = defaultdict(deque)

# Subnet tracker: how many requests came from each /24 subnet in the last 10s
subnet_request_times = defaultdict(deque)


def get_subnet(ip: str) -> str:
    """Returns the /24 subnet prefix of an IP. e.g., '172.16.1.6' → '172.16.1'"""
    parts = ip.split('.')
    if len(parts) >= 3:
        return f"{parts[0]}.{parts[1]}.{parts[2]}"
    return ip


def update_global_trackers(endpoint: str, client_ip: str) -> dict:
    """
    Updates the endpoint and subnet rolling windows and returns
    their current rates. Called once per request BEFORE the detector.
    """
    now = time.time()
    window = WINDOW_SECONDS  # 10 seconds

    # --- Endpoint rate ---
    ep_times = endpoint_request_times[endpoint]
    ep_times.append(now)
    while ep_times and now - ep_times[0] > window:
        ep_times.popleft()
    endpoint_rate = len(ep_times) / window

    # --- Subnet rate ---
    subnet = get_subnet(client_ip)
    sn_times = subnet_request_times[subnet]
    sn_times.append(now)
    while sn_times and now - sn_times[0] > window:
        sn_times.popleft()
    subnet_rate = len(sn_times) / window

    return {
        'endpoint_global_rate': round(endpoint_rate, 4),
        'subnet_rate'          : round(subnet_rate, 4),
        'subnet'               : subnet,
    }


def save_false_positive(ip: str):
    """
    Called when admin manually unblocks an IP (false positive correction).
    Looks up the most recent feature vector for that IP and saves it
    to logs/false_positives.csv with label=0 (normal traffic).
    This data is used by the retraining pipeline to correct the model.
    """
    # Find the most recent feature log entry for this IP
    ip_features = [f for f in feature_log if f.get('ip') == ip]
    if not ip_features:
        logger.warning(f"FP FEEDBACK | No feature data found for IP: {ip} — skipping save")
        return

    latest = ip_features[-1].copy()

    # Keep only numeric features relevant to the model
    fp_record = {
        'ip'                   : ip,
        'timestamp'            : time.strftime('%Y-%m-%d %H:%M:%S'),
        'request_rate'         : latest.get('request_rate', 0),
        'avg_inter_arrival_time': latest.get('avg_inter_arrival_time', 0),
        'avg_payload_size'     : latest.get('avg_payload_size', 0),
        'unique_endpoints'     : latest.get('unique_endpoints', 0),
        'endpoint_entropy'     : latest.get('endpoint_entropy', 0),
        'post_ratio'           : latest.get('post_ratio', 0),
        'header_anomaly_score' : latest.get('header_anomaly_score', 0),
        'request_count'        : latest.get('request_count', 0),
        'label'                : 0   # 0 = normal (false positive correction)
    }

    fp_path = Path("logs/false_positives.csv")
    fp_path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = fp_path.exists()

    with open(fp_path, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fp_record.keys())
        if not file_exists:
            writer.writeheader()
        writer.writerow(fp_record)

    logger.info(
        f"FP FEEDBACK | Saved false positive correction for IP: {ip} → "
        f"logs/false_positives.csv (total: {get_false_positive_count()})"
    )


def save_features_to_csv(features: dict):
    """Saves extracted features to a CSV file for logging."""
    csv_path = Path("logs/extracted_features.csv")
    file_exists = csv_path.exists()
    with open(csv_path, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=features.keys())
        if not file_exists:
            writer.writeheader()
        writer.writerow(features)


# ── Week 5: Mitigation Helper Functions ──────────────────────────────────────

def is_ip_blocked(ip: str) -> bool:
    """
    Checks if an IP is currently in the blocklist and the block has not expired.
    If the block has expired, automatically removes it from the blocklist.
    """
    if ip not in blocked_ips:
        return False
    # Check if block has expired
    if time.time() > blocked_ips[ip]['expires_at']:
        logger.info(f"MITIGATION | Block expired for IP: {ip} — removed from blocklist")
        del blocked_ips[ip]
        return False
    return True


def block_ip(ip: str, risk_level: str, confidence: float,
             detection_method: str, xai: dict, endpoint: str):
    """
    Adds an IP to the blocklist with progressive duration.

    Progressive blocking:
      1st offence → BASE_BLOCK_SECONDS (60s)
      2nd offence → 120s
      3rd offence → 240s
      4th+ offence → 300s (capped at 5 minutes)

    Every block is logged to mitigation_log with the XAI explanation
    that triggered it — satisfies Mesanite requirement.
    """
    block_count[ip] += 1
    count = block_count[ip]

    # Progressive duration — doubles each time, capped at 300s
    duration = min(BASE_BLOCK_SECONDS * (2 ** (count - 1)), 300)
    expires_at = time.time() + duration

    blocked_ips[ip] = {
        'blocked_at'       : time.strftime('%H:%M:%S'),
        'expires_at'       : expires_at,
        'expires_at_str'   : time.strftime('%H:%M:%S', time.localtime(expires_at)),
        'duration_seconds' : duration,
        'block_number'     : count,
        'risk_level'       : risk_level,
        'confidence'       : confidence,
        'detection_method' : detection_method,
        'endpoint'         : endpoint,
        'xai_summary'      : xai.get('summary', ''),
    }

    logger.warning(
        f"MITIGATION | BLOCKED IP: {ip} | "
        f"duration={duration}s | offence #{count} | "
        f"confidence={confidence} | method={detection_method}"
    )

    # Log to mitigation_log with full XAI explanation
    mitigation_log.append({
        'ip'               : ip,
        'time'             : time.strftime('%H:%M:%S'),
        'action'           : 'BLOCKED',
        'duration_seconds' : duration,
        'block_number'     : count,
        'confidence'       : confidence,
        'risk_level'       : risk_level,
        'detection_method' : detection_method,
        'endpoint'         : endpoint,
        'xai_summary'      : xai.get('summary', ''),
        'xai_reasoning'    : xai.get('reasoning', ''),
        'xai_indicators'   : xai.get('indicators', xai.get('attack_indicators', [])),
        'xai_latency_ms'   : xai.get('explanation_latency_ms', 0),
    })


def is_ip_rate_limited(ip: str) -> bool:
    """
    Checks if a MEDIUM risk IP has exceeded the rate limit.
    Allows max 1 request per RATE_LIMIT_WINDOW seconds.
    Returns True if the request should be blocked (rate exceeded).
    """
    now = time.time()
    timestamps = rate_limited_ips[ip]

    # Remove timestamps older than the window
    while timestamps and now - timestamps[0] > RATE_LIMIT_WINDOW:
        timestamps.popleft()

    if len(timestamps) >= 1:
        # Already sent a request within the window — block this one
        return True

    # Under the limit — record this request and allow it
    timestamps.append(now)
    return False


def apply_rate_limit(ip: str, risk_level: str, confidence: float,
                     detection_method: str, xai: dict, endpoint: str):
    """
    Marks an IP as rate-limited and logs the mitigation action.
    Called once when MEDIUM risk is first detected for an IP.
    """
    logger.warning(
        f"MITIGATION | RATE LIMITED IP: {ip} | "
        f"max 1 req/{RATE_LIMIT_WINDOW}s | "
        f"confidence={confidence} | method={detection_method}"
    )

    mitigation_log.append({
        'ip'               : ip,
        'time'             : time.strftime('%H:%M:%S'),
        'action'           : 'RATE_LIMITED',
        'duration_seconds' : RATE_LIMIT_WINDOW,
        'block_number'     : 0,
        'confidence'       : confidence,
        'risk_level'       : risk_level,
        'detection_method' : detection_method,
        'endpoint'         : endpoint,
        'xai_summary'      : xai.get('summary', ''),
        'xai_reasoning'    : xai.get('reasoning', ''),
        'xai_indicators'   : xai.get('indicators', xai.get('attack_indicators', [])),
        'xai_latency_ms'   : xai.get('explanation_latency_ms', 0),
    })


# ── Main Middleware ───────────────────────────────────────────────────────────

@app.middleware("http")
async def proxy_middleware(request: Request, call_next):

    # Skip detection/mitigation for internal management routes
    if request.url.path.startswith("/middleware/") or request.url.path == "/dashboard":
        response = await call_next(request)
        return response

    start_time = time.time()
    client_ip = request.headers.get("X-Forwarded-For", request.client.host)

    # ── Step 1: Update global trackers FIRST (before block check) ───────────
    # Global trackers (endpoint rate, subnet rate) must be updated for EVERY
    # request — including from blocked IPs — so that Sig D and Sig E can
    # measure the true flood rate across the entire attack, not just unblocked IPs.
    # This is critical: if blocked IPs don't contribute to endpoint_global_rate,
    # Sig E never fires because the flood rate appears artificially low.
    global_info = update_global_trackers(request.url.path, client_ip)

    # ── Step 2: Check blocklist (after global tracker update) ────────────────
    # If this IP is currently blocked, reject immediately with 429.
    if is_ip_blocked(client_ip):
        info = blocked_ips[client_ip]
        seconds_remaining = round(info['expires_at'] - time.time())
        logger.warning(
            f"MITIGATION | REJECTED blocked IP: {client_ip} | "
            f"{seconds_remaining}s remaining | reason: {info['xai_summary']}"
        )
        return JSONResponse(
            status_code=429,
            content={
                "error"            : "Too Many Requests — your IP is temporarily blocked.",
                "reason"           : info['xai_summary'],
                "blocked_at"       : info['blocked_at'],
                "unblocked_at"     : info['expires_at_str'],
                "seconds_remaining": seconds_remaining,
                "block_number"     : info['block_number'],
            }
        )

    # ── Step 3: Check rate limit for MEDIUM risk IPs ──────────────────────────
    # Rate-limited IPs are allowed through but only 1 request per 5 seconds.
    if client_ip in rate_limited_ips and is_ip_rate_limited(client_ip):
        logger.warning(
            f"MITIGATION | RATE LIMIT enforced: {client_ip} | "
            f"max 1 req/{RATE_LIMIT_WINDOW}s"
        )
        return JSONResponse(
            status_code=429,
            content={
                "error"  : "Too Many Requests — you are being rate limited.",
                "message": f"Maximum 1 request per {RATE_LIMIT_WINDOW} seconds allowed.",
            }
        )

    # ── Step 4: Extract features ──────────────────────────────────────────────
    body = await request.body()
    payload_size = len(body)

    request_record = {
        'method'      : request.method,
        'endpoint'    : request.url.path,
        'payload_size': payload_size,
        'headers'     : dict(request.headers),
        'query_params': str(request.query_params),
    }

    features = feature_extractor.extract(client_ip, request_record)

    # Add global rates (already computed in Step 1 before block check)
    features.update(global_info)

    logger.info(
        f"IP: {client_ip} | rate={features.get('request_rate')} | "
        f"entropy={features.get('endpoint_entropy')} | anom={features.get('header_anomaly_score')} | "
        f"ep_rate={features.get('endpoint_global_rate')} | subnet_rate={features.get('subnet_rate')}"
    )
    feature_log.append(features)

    # ── Step 4: Run detection ─────────────────────────────────────────────────
    detection_result = detector.predict(features)
    features['detection'] = detection_result

    log_msg = (
        f"DETECTION | IP: {client_ip} | "
        f"is_attack={detection_result['is_attack']} | "
        f"confidence={detection_result['confidence']} | "
        f"risk={detection_result['risk_level']} | "
        f"method={detection_result.get('detection_method', 'unknown')}"
    )
    if detection_result['is_attack']:
        logger.warning("ATTACK " + log_msg)
    else:
        logger.info("NORMAL " + log_msg)

    # ── Normal Traffic Capture (feature-based, runs regardless of ML decision) ─
    # Runs OUTSIDE if/else so it captures even when ML wrongly flags as attack.
    # ML trained on 99.99% attack data classifies everything as attack —
    # so we use raw feature values to identify genuine normal traffic:
    #   rate < 2 req/sec     → human browsing speed
    #   anomaly < 0.1        → full browser headers present
    #   entropy > 0.3        → visiting more than one URL
    #   request_count >= 1   → lowered from 3 since IPs get blocked fast
    _rate    = float(features.get('request_rate', 99))
    _anomaly = float(features.get('header_anomaly_score', 1.0))
    _entropy = float(features.get('endpoint_entropy', 0.0))
    _count   = int(features.get('request_count', 0))
    if _rate < 2.0 and _anomaly < 0.1 and _count >= 1:
        saved = save_normal_sample(features, ip=client_ip)
        if saved:
            count = get_normal_sample_count()
            logger.info(f"CAPTURE-NORMAL | Normal sample saved ({count}/500) | IP={client_ip}")
            if is_capture_complete():
                logger.info("CAPTURE-NORMAL | 500 samples reached — run combine_datasets.py")

    # Log to attack_log
    if detection_result['is_attack']:
        xai = detection_result.get('explanation', {})
        attack_log.append({
            'ip'              : client_ip,
            'time'            : time.strftime('%H:%M:%S'),
            'confidence'      : detection_result['confidence'],
            'risk_level'      : detection_result['risk_level'],
            'detection_method': detection_result.get('detection_method', 'unknown'),
            'request_rate'    : features.get('request_rate', 0),
            'endpoint'        : request.url.path,
            'xai_summary'     : xai.get('summary', ''),
            'xai_reasoning'   : xai.get('reasoning', ''),
            'xai_indicators'  : xai.get('indicators', xai.get('attack_indicators', [])),
            'xai_latency_ms'  : xai.get('explanation_latency_ms', 0),
        })

    # ── Unknown Pattern Capture ───────────────────────────────────────────────
    # If the ML model flagged this as an attack but NO rule matched
    # (detection_method == 'ml_model'), this is an "unknown" attack pattern
    # that wasn't covered by any hand-written signature.
    # Save it so the model can learn from it during the next retrain cycle.
    if detection_result['is_attack']:
        method = detection_result.get('detection_method', '')
        risk   = detection_result.get('risk_level', '')
        conf   = detection_result.get('confidence', 0.0)

        # Only capture when ML alone fires (no rule matched) and the signal
        # is strong enough (HIGH or MEDIUM risk) — skip LOW/borderline hits.
        if method == 'ml_model' and risk in ('HIGH', 'MEDIUM'):
            saved = save_unknown_pattern(features, confidence=conf, ip=client_ip)
            if saved:
                new_count = get_new_pattern_count()
                logger.info(
                    f"CAPTURE | Unknown pattern from {client_ip} saved "
                    f"(conf={conf:.3f}) | total={new_count}"
                )
                # Check if enough patterns have accumulated for auto-retrain.
                # Runs in a background thread so it never blocks the request.
                from ml_model.capture_patterns import should_retrain
                if should_retrain():
                    import threading
                    def _run_retrain():
                        logger.info("AUTO-RETRAIN | Starting in background thread...")
                        result = maybe_retrain(reason="threshold_reached")
                        if result:
                            if result['success']:
                                logger.info(
                                    f"AUTO-RETRAIN | ✓ Complete — "
                                    f"{result['merged']} patterns merged in "
                                    f"{result['duration_secs']}s"
                                )
                            else:
                                logger.error(
                                    f"AUTO-RETRAIN | ✗ Failed: {result.get('error')}"
                                )
                    threading.Thread(target=_run_retrain, daemon=True).start()

    # Save features to CSV
    try:
        csv_features = {k: v for k, v in features.items()
                        if not isinstance(v, dict)}
        save_features_to_csv(csv_features)
    except Exception as csv_err:
        logger.error(f"CSV save failed: {csv_err}")

    # ── Step 5: Graduated Mitigation ─────────────────────────────────────────
    #
    # HIGH risk   → block IP immediately, return 429, never forward
    # MEDIUM risk → rate limit IP, log it, still forward this request
    # LOW risk    → log for monitoring only, forward normally
    # NORMAL      → forward normally
    #
    # This satisfies Mesanite requirement:
    # "High-confidence detection triggers immediate block,
    #  borderline detection triggers rate limiting and increased monitoring"

    if detection_result['is_attack']:
        xai = detection_result.get('explanation', {})
        risk  = detection_result['risk_level']
        conf  = detection_result['confidence']
        method = detection_result.get('detection_method', 'unknown')

        if risk == 'HIGH':
            # Block the IP and return 429 immediately — do NOT forward
            block_ip(client_ip, risk, conf, method, xai, request.url.path)
            seconds_remaining = BASE_BLOCK_SECONDS  # first block default
            if client_ip in blocked_ips:
                seconds_remaining = round(
                    blocked_ips[client_ip]['expires_at'] - time.time()
                )
            return JSONResponse(
                status_code=429,
                content={
                    "error"            : "Too Many Requests — your IP has been blocked.",
                    "reason"           : xai.get('summary', 'Attack detected.'),
                    "risk_level"       : risk,
                    "confidence"       : conf,
                    "detection_method" : method,
                    "seconds_remaining": seconds_remaining,
                    "message"          : "Your IP will be automatically unblocked after the block duration expires.",
                }
            )

        elif risk == 'MEDIUM':
            # Rate limit — log the action but still forward this request
            # The NEXT request from this IP will be rate-limited
            apply_rate_limit(client_ip, risk, conf, method, xai, request.url.path)
            # Mark IP as rate-limited by adding an initial timestamp
            rate_limited_ips[client_ip].append(time.time())
            # Fall through to forward this request normally

        else:
            # LOW risk — log for monitoring, forward normally
            logger.info(
                f"MITIGATION | MONITORING IP: {client_ip} | "
                f"LOW risk | confidence={conf}"
            )
            mitigation_log.append({
                'ip'               : client_ip,
                'time'             : time.strftime('%H:%M:%S'),
                'action'           : 'MONITORED',
                'duration_seconds' : 0,
                'block_number'     : 0,
                'confidence'       : conf,
                'risk_level'       : risk,
                'detection_method' : method,
                'endpoint'         : request.url.path,
                'xai_summary'      : xai.get('summary', ''),
                'xai_reasoning'    : xai.get('reasoning', ''),
                'xai_indicators'   : xai.get('indicators', xai.get('attack_indicators', [])),
                'xai_latency_ms'   : xai.get('explanation_latency_ms', 0),
            })

    # ── Step 6: Forward to target app ────────────────────────────────────────
    try:
        async with httpx.AsyncClient() as client:
            target_url = f"{TARGET_URL}{request.url.path}"
            if request.url.query:
                target_url += f"?{request.url.query}"

            proxied_response = await client.request(
                method=request.method,
                url=target_url,
                headers={k: v for k, v in request.headers.items()
                         if k.lower() not in ['host']},
                content=body,
                timeout=10.0
            )

        return Response(
            content=proxied_response.content,
            status_code=proxied_response.status_code,
            headers=dict(proxied_response.headers),
            media_type=proxied_response.headers.get("content-type")
        )

    except Exception as e:
        logger.error(f"Error forwarding request: {str(e)}")
        return JSONResponse(
            status_code=502,
            content={"error": "Bad Gateway - could not reach target application"}
        )


# ── Existing Endpoints ────────────────────────────────────────────────────────

@app.get("/middleware/features")
async def get_features():
    return {
        "total_requests_logged": len(feature_log),
        "recent_features"      : feature_log[-10:]
    }


@app.get("/middleware/ip/{ip_address}")
async def get_ip_features(ip_address: str):
    ip_data = [f for f in feature_log if f.get('ip') == ip_address]
    return {
        "ip"           : ip_address,
        "request_count": len(ip_data),
        "latest"       : ip_data[-1] if ip_data else None
    }


@app.get("/middleware/attacks")
async def get_attacks():
    from collections import defaultdict
    method_summary = defaultdict(lambda: {"count": 0, "unique_ips": set()})
    for entry in attack_log:
        method = entry.get("detection_method", "unknown")
        method_summary[method]["count"] += 1
        method_summary[method]["unique_ips"].add(entry["ip"])

    summary = {
        method: {
            "total_detections" : data["count"],
            "unique_ips_flagged": len(data["unique_ips"])
        }
        for method, data in method_summary.items()
    }

    return {
        "total_attacks_detected": len(attack_log),
        "breakdown_by_signature": summary,
        "recent_attacks"        : attack_log[-200:]
    }


@app.get("/middleware/health")
async def health():
    return {"status": "running", "target": TARGET_URL}


# ── Week 5: New Mitigation Endpoints ─────────────────────────────────────────

@app.get("/middleware/blocked")
async def get_blocked_ips():
    """
    Shows all currently blocked IPs, when they were blocked,
    when the block expires, and the reason for blocking.
    Also shows rate-limited IPs.
    """
    now = time.time()

    # Clean expired blocks before returning
    expired = [ip for ip, info in blocked_ips.items()
               if now > info['expires_at']]
    for ip in expired:
        del blocked_ips[ip]

    active_blocks = [
        {
            'ip'               : ip,
            'blocked_at'       : info['blocked_at'],
            'expires_at'       : info['expires_at_str'],
            'seconds_remaining': max(0, round(info['expires_at'] - now)),
            'duration_seconds' : info['duration_seconds'],
            'block_number'     : info['block_number'],
            'risk_level'       : info['risk_level'],
            'confidence'       : info['confidence'],
            'detection_method' : info['detection_method'],
            'endpoint'         : info['endpoint'],
            'reason'           : info['xai_summary'],
        }
        for ip, info in blocked_ips.items()
    ]

    rate_limited = list(rate_limited_ips.keys())

    return {
        "total_blocked"     : len(active_blocks),
        "total_rate_limited": len(rate_limited),
        "blocked_ips"       : active_blocks,
        "rate_limited_ips"  : rate_limited,
    }


@app.get("/middleware/mitigation-log")
async def get_mitigation_log():
    """
    Full history of every mitigation action taken.
    Includes the XAI explanation that triggered each action.
    Satisfies Mesanite requirement:
    'Every mitigation action is logged with the explanation that triggered it'
    """
    # Summary breakdown by action type
    summary = {"BLOCKED": 0, "RATE_LIMITED": 0, "MONITORED": 0}
    for entry in mitigation_log:
        action = entry.get('action', 'UNKNOWN')
        if action in summary:
            summary[action] += 1

    return {
        "total_mitigation_actions": len(mitigation_log),
        "summary"                 : summary,
        "recent_actions"          : mitigation_log[-200:]
    }


@app.delete("/middleware/blocked/{ip_address}")
async def unblock_ip(ip_address: str, reason: str = "Manual admin unblock"):
    """
    Manually unblocks an IP address.
    Used by admin to correct false positives from the dashboard.
    This is the entry point for the false positive feedback loop.
    """
    if ip_address not in blocked_ips:
        return JSONResponse(
            status_code=404,
            content={"error": f"IP {ip_address} is not currently blocked."}
        )

    info = blocked_ips.pop(ip_address)

    # Also remove from rate limited if present
    if ip_address in rate_limited_ips:
        del rate_limited_ips[ip_address]

    # ── Save false positive correction for retraining ─────────────────────
    # This is the core of the false positive feedback loop.
    # The admin unblocking an IP means the system wrongly blocked a real user.
    # We save their feature vector with label=0 so the retrain pipeline
    # can teach the model not to flag this traffic pattern again.
    save_false_positive(ip_address)

    logger.info(
        f"MITIGATION | MANUAL UNBLOCK: {ip_address} | reason: {reason}"
    )

    # Log the manual unblock as a mitigation action
    mitigation_log.append({
        'ip'               : ip_address,
        'time'             : time.strftime('%H:%M:%S'),
        'action'           : 'MANUALLY_UNBLOCKED',
        'duration_seconds' : 0,
        'block_number'     : block_count.get(ip_address, 0),
        'confidence'       : info.get('confidence', 0),
        'risk_level'       : info.get('risk_level', ''),
        'detection_method' : info.get('detection_method', ''),
        'endpoint'         : info.get('endpoint', ''),
        'xai_summary'      : f"Admin unblocked: {reason}",
        'xai_reasoning'    : reason,
        'xai_indicators'   : [],
        'xai_latency_ms'   : 0,
    })

    return {
        "message"   : f"IP {ip_address} has been unblocked successfully.",
        "unblocked" : ip_address,
        "reason"    : reason,
        "was_blocked_since": info.get('blocked_at', ''),
    }


@app.post("/middleware/retrain")
async def trigger_retrain():
    """
    Triggers model retraining using accumulated false positive corrections.
    Called from the dashboard 'Retrain Model' button.

    Pipeline:
      1. Load original training data + false_positives.csv
      2. Retrain XGBoost on combined dataset
      3. Save new best_model.pkl
      4. Reload live detector with new model
      5. Return new performance metrics
    """
    fp_count = get_false_positive_count()
    if fp_count == 0:
        return JSONResponse(
            status_code=400,
            content={
                "error"  : "No false positive corrections collected yet.",
                "message": "Unblock at least one incorrectly blocked IP first to collect training data.",
            }
        )

    logger.info(f"RETRAIN | Starting retraining with {fp_count} false positive corrections...")

    # Run retraining (blocking — takes ~1-2 seconds)
    result = retrain()

    if result['success']:
        # Reload the live model with the newly trained version
        detector.reload_model()
        logger.info(
            f"RETRAIN | Complete | F1={result['new_f1']} | "
            f"FPR={result['new_fpr']} | time={result['retrain_time']}s"
        )
    else:
        logger.error(f"RETRAIN | Failed: {result['message']}")

    return result


@app.get("/middleware/retrain-history")
async def get_retrain_history_endpoint():
    """
    Returns the full history of retraining events.
    Shows when retraining happened, how many FPs were used,
    and the model performance after each retrain.
    """
    history = get_retrain_history()
    fp_count = get_false_positive_count()
    return {
        "false_positives_collected": fp_count,
        "retrain_count"            : len(history),
        "history"                  : history
    }


@app.get("/middleware/stats")
async def get_stats():
    """
    Quick summary dashboard stats — total requests, attacks,
    blocks, and current system status.
    """
    now = time.time()

    # Count active (non-expired) blocks
    active_blocks = sum(
        1 for info in blocked_ips.values()
        if now <= info['expires_at']
    )

    # Mitigation summary
    blocked_count      = sum(1 for e in mitigation_log if e['action'] == 'BLOCKED')
    rate_limited_count = sum(1 for e in mitigation_log if e['action'] == 'RATE_LIMITED')
    monitored_count    = sum(1 for e in mitigation_log if e['action'] == 'MONITORED')

    return {
        "system_status"            : "running",
        "target_url"               : TARGET_URL,
        "total_requests_seen"      : len(feature_log),
        "total_attacks_detected"   : len(attack_log),
        "total_mitigation_actions" : len(mitigation_log),
        "currently_blocked_ips"    : active_blocks,
        "currently_rate_limited"   : len(rate_limited_ips),
        "mitigation_breakdown"     : {
            "blocked"     : blocked_count,
            "rate_limited": rate_limited_count,
            "monitored"   : monitored_count,
        }
    }

    if result['success']:
        return JSONResponse(content={
            "success"     : True,
            "message"     : result['message'],
            "new_f1"      : result['new_f1'],
            "new_fpr"     : result['new_fpr'],
            "fp_count"    : result['fp_count'],
            "retrain_time": result['retrain_time'],
            "timestamp"   : result['timestamp'],
        })
    else:
        return JSONResponse(
            status_code=500,
            content={
                "success" : False,
                "message" : result['message'],
                "timestamp": result['timestamp'],
            }
        )


@app.get("/middleware/retrain-history")
async def retrain_history():
    """Returns the history of all retraining runs (false-positive pipeline)."""
    return JSONResponse(content={"history": get_retrain_history()})


# ── Unknown Pattern Capture Status ───────────────────────────────────────────

@app.get("/middleware/capture-status")
async def capture_status():
    """
    Returns the current unknown pattern capture status.
    Shows how many new attack patterns have been captured since the last
    auto-retrain, and when the next retrain will trigger.
    """
    from ml_model.capture_patterns import (
        get_new_pattern_count, RETRAIN_THRESHOLD
    )
    count = get_new_pattern_count()
    history = get_auto_retrain_history()
    return JSONResponse(content={
        "new_patterns_captured" : count,
        "retrain_threshold"     : RETRAIN_THRESHOLD,
        "patterns_until_retrain": max(0, RETRAIN_THRESHOLD - count),
        "progress_pct"          : round(count / RETRAIN_THRESHOLD * 100, 1),
        "auto_retrain_history"  : history,
        "last_retrain"          : history[-1] if history else None,
    })


@app.post("/middleware/capture-retrain")
async def manual_capture_retrain():
    """
    Manually triggers auto-retrain from captured unknown patterns,
    regardless of whether the threshold has been reached.
    Useful for testing or when the guide wants to force a retrain cycle.
    """
    from ml_model.capture_patterns import get_new_pattern_count
    from ml_model.auto_retrain import trigger_retrain as do_retrain

    count = get_new_pattern_count()
    if count == 0:
        return JSONResponse(
            status_code=400,
            content={
                "error"  : "No unknown patterns captured yet.",
                "message": "The middleware has not yet detected any ML-only (unknown) attack patterns.",
            }
        )

    result = do_retrain(reason="manual_dashboard")
    if result['success']:
        return JSONResponse(content={
            "success"       : True,
            "merged"        : result['merged'],
            "duration_secs" : result['duration_secs'],
            "message"       : f"Auto-retrain complete — {result['merged']} new patterns added to model.",
        })
    else:
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "error"  : result.get('error', 'Unknown error'),
            }
        )