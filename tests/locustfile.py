# tests/locustfile.py
#
# Locust load test for DDoS Detection Middleware
#
# HOW TO RUN:
#   1. Make sure middleware is running:  python middleware/proxy.py
#   2. In a new terminal (venv active):  locust -f tests/locustfile.py --host=http://localhost:8000
#   3. Open browser:                     http://localhost:8089
#   4. Set Number of users: 20, Spawn rate: 2, click Start
#
# Each virtual user gets its own fake IP via X-Forwarded-For
# so the dashboard shows multiple different IPs being blocked.

from locust import HttpUser, task, between, constant
import random
import uuid

# ─────────────────────────────────────────────────────────────────────────────
# IP pools — each user picks one IP and keeps it for its entire session
# This simulates traffic from many different real machines
# ─────────────────────────────────────────────────────────────────────────────
NORMAL_IP_POOL = [
    f"203.0.{i}.{j}"
    for i in range(100, 120)
    for j in range(1, 26)
]  # 500 unique normal IPs — each gets blocked once, giving 500 captures

FLOOD_IP_POOL = [
    f"45.33.{random.randint(0,255)}.{i}" for i in range(1, 30)
]

DRIP_IP_POOL = [
    f"91.108.{random.randint(0,255)}.{i}" for i in range(1, 20)
]

SCANNER_IP_POOL = [
    f"185.220.{random.randint(0,255)}.{i}" for i in range(1, 20)
]


def pick_ip(pool):
    """Pick a stable random IP from a pool for this user session."""
    return random.choice(pool)


# ─────────────────────────────────────────────────────────────────────────────
# Normal User — slow, human-like browsing
# Expected: ALLOWED (low rate, normal headers)
# ─────────────────────────────────────────────────────────────────────────────
class NormalUser(HttpUser):
    weight = 2
    wait_time = between(2, 5)

    def on_start(self):
        self.fake_ip = pick_ip(NORMAL_IP_POOL)
        self.headers = {
            "X-Forwarded-For": self.fake_ip,
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.5",
            "Accept-Encoding": "gzip, deflate",
            "Connection": "keep-alive",
        }

    @task(3)
    def visit_home(self):
        self.client.get("/", headers=self.headers, name="[Normal] Home")

    @task(2)
    def visit_login(self):
        self.client.get("/login", headers=self.headers, name="[Normal] Login")

    @task(1)
    def visit_api(self):
        self.client.get("/api/data", headers=self.headers, name="[Normal] API")


# ─────────────────────────────────────────────────────────────────────────────
# HTTP Flood Attacker — hammers /login at max speed, no browser headers
# Expected: BLOCKED quickly (HIGH confidence, ml_model or rule-based)
# ─────────────────────────────────────────────────────────────────────────────
class FloodAttacker(HttpUser):
    weight = 5
    wait_time = constant(0.05)   # 20 req/sec per user

    def on_start(self):
        self.fake_ip = pick_ip(FLOOD_IP_POOL)
        self.headers = {
            "X-Forwarded-For": self.fake_ip,
            "User-Agent": "",    # no UA = header anomaly HIGH
        }

    @task
    def flood_login(self):
        self.client.get(
            "/login",
            headers=self.headers,
            name="[Attack] Flood /login"
        )


# ─────────────────────────────────────────────────────────────────────────────
# Slow Drip Attacker — slow but missing headers → ML-only unknown pattern
# Expected: saved to new_patterns.csv → triggers auto-retrain over time
# ─────────────────────────────────────────────────────────────────────────────
class SlowDripAttacker(HttpUser):
    weight = 3
    wait_time = between(0.2, 0.5)   # ~3-5 req/sec

    def on_start(self):
        self.fake_ip = pick_ip(DRIP_IP_POOL)
        self.headers = {
            "X-Forwarded-For": self.fake_ip,
            "User-Agent": "",       # missing UA
            "Accept": "*/*",        # minimal headers
        }

    @task(2)
    def drip_api(self):
        self.client.get(
            "/api/data",
            headers=self.headers,
            name="[Unknown] Slow Drip /api/data"
        )

    @task(1)
    def drip_login(self):
        self.client.get(
            "/login",
            headers=self.headers,
            name="[Unknown] Slow Drip /login"
        )


# ─────────────────────────────────────────────────────────────────────────────
# Scanner — probes many endpoints fast → high endpoint_entropy
# Expected: BLOCKED (ML detects spread of URLs)
# ─────────────────────────────────────────────────────────────────────────────
class ScannerAttacker(HttpUser):
    weight = 2
    wait_time = between(0.1, 0.3)

    ENDPOINTS = [
        "/login", "/api/data", "/", "/admin", "/config",
        "/api/search", "/api/products", "/api/items",
        "/user", "/settings", "/logout", "/register",
    ]

    def on_start(self):
        self.fake_ip = pick_ip(SCANNER_IP_POOL)
        self.headers = {
            "X-Forwarded-For": self.fake_ip,
            "User-Agent": "",
        }

    @task
    def scan(self):
        endpoint = random.choice(self.ENDPOINTS)
        self.client.get(
            endpoint,
            headers=self.headers,
            name="[Attack] Scanner"
        )
