# feature_extractor/extractor.py
# This file is responsible for:
# 1. Remembering recent requests per IP address
# 2. Calculating features (numbers) from those recent requests
# Think of it as a notebook that tracks what each IP has been doing recently

import time
import math
from collections import defaultdict, deque

# -------------------------------------------------------
# IP Traffic Store
# This is an in-memory store (like a dictionary) that
# keeps a history of recent requests for each IP address.
# We use a "deque" (double-ended queue) which automatically
# removes old entries when it gets too full.
# -------------------------------------------------------

class IPTrafficStore:
    def __init__(self, window_seconds=10):
        """
        window_seconds: how many seconds back we look
        For each IP, we store a list of request records
        """
        self.window_seconds = window_seconds
        # defaultdict means: if an IP is not in the dict yet,
        # automatically create an empty deque for it
        self.ip_records = defaultdict(deque)

    def add_request(self, ip: str, record: dict):
        """
        Called every time a new request comes in.
        Adds the request record to that IP's history.
        Also removes records that are older than the window.
        """
        now = time.time()  # current time in seconds (Unix timestamp)
        record['timestamp'] = now
        self.ip_records[ip].append(record)

        # Remove old records outside our time window
        # We keep removing from the left (oldest) until all remaining
        # records are within our window
        while self.ip_records[ip] and \
              (now - self.ip_records[ip][0]['timestamp']) > self.window_seconds:
            self.ip_records[ip].popleft()

    def get_records(self, ip: str) -> list:
        """Returns all recent records for an IP"""
        return list(self.ip_records[ip])


# -------------------------------------------------------
# Feature Extractor
# Takes the raw request records for an IP and turns them
# into a structured dictionary of numbers (features)
# -------------------------------------------------------

class FeatureExtractor:
    def __init__(self, store: IPTrafficStore):
        self.store = store

    def extract(self, ip: str, current_request: dict) -> dict:
        """
        Main function. Given an IP and the current request,
        return a dictionary of features.
        """
        # First, add this request to the store
        self.store.add_request(ip, current_request)

        # Then get all recent records for this IP (including current)
        records = self.store.get_records(ip)
        n = len(records)  # number of requests in the window

        # ---- Feature 1: Request Count ----
        # Simply how many requests in our time window
        request_count = n

        # ---- Feature 2: Request Rate (requests per second) ----
        # If only 1 request, rate is just 1/window
        if n > 1:
            # Time span from first to last request in window
            time_span = records[-1]['timestamp'] - records[0]['timestamp']
            request_rate = n / time_span if time_span > 0 else n
        else:
            request_rate = 1.0 / self.store.window_seconds

        # ---- Feature 3: Average Inter-Arrival Time ----
        # The average gap (in seconds) between consecutive requests.
        # Attackers send requests super fast → tiny inter-arrival time
        if n > 1:
            gaps = []
            for i in range(1, n):
                gap = records[i]['timestamp'] - records[i-1]['timestamp']
                gaps.append(gap)
            avg_inter_arrival = sum(gaps) / len(gaps)
        else:
            avg_inter_arrival = float(self.store.window_seconds)

        # ---- Feature 4: Average Payload Size ----
        # Average size of request body in bytes
        payload_sizes = [r.get('payload_size', 0) for r in records]
        avg_payload_size = sum(payload_sizes) / n if n > 0 else 0

        # ---- Feature 5: Unique Endpoints ----
        # How many different URLs is this IP hitting?
        # Attackers often hammer just one endpoint (like /login)
        endpoints = [r.get('endpoint', '/') for r in records]
        unique_endpoints = len(set(endpoints))

        # ---- Feature 6: Endpoint Entropy ----
        # Entropy measures "spread" of endpoint usage.
        # Low entropy = hitting same endpoint repeatedly (suspicious)
        # High entropy = visiting many different pages (normal browsing)
        endpoint_entropy = self._calculate_entropy(endpoints)

        # ---- Feature 7: HTTP Method Distribution ----
        # Ratio of POST requests (high POST ratio can be suspicious)
        methods = [r.get('method', 'GET') for r in records]
        post_ratio = methods.count('POST') / n if n > 0 else 0

        # ---- Feature 8: Header Anomaly Score ----
        # Checks for missing/suspicious headers
        # Normal browsers always send User-Agent, Accept, etc.
        header_anomaly_score = self._calculate_header_anomaly(records)

        # Return all features as a dictionary
        return {
            'ip': ip,
            'request_count': request_count,
            'request_rate': round(request_rate, 4),
            'avg_inter_arrival_time': round(avg_inter_arrival, 4),
            'avg_payload_size': round(avg_payload_size, 2),
            'unique_endpoints': unique_endpoints,
            'endpoint_entropy': round(endpoint_entropy, 4),
            'post_ratio': round(post_ratio, 4),
            'header_anomaly_score': round(header_anomaly_score, 4),
            'window_seconds': self.store.window_seconds,
            'timestamp': time.time()
        }

    def _calculate_entropy(self, items: list) -> float:
        """
        Shannon entropy formula.
        Measures how "spread out" or "random" the distribution is.
        
        Formula: H = -Σ p(x) * log2(p(x))
        
        Example:
        - All same endpoint: entropy = 0 (very suspicious)
        - All different endpoints: entropy = log2(n) (normal behavior)
        """
        if not items:
            return 0.0
        
        # Count frequency of each item
        freq = {}
        for item in items:
            freq[item] = freq.get(item, 0) + 1
        
        total = len(items)
        entropy = 0.0
        for count in freq.values():
            p = count / total          # probability of this item
            if p > 0:
                entropy -= p * math.log2(p)  # entropy formula
        
        return entropy

    def _calculate_header_anomaly(self, records: list) -> float:
        """
        Scores how anomalous the headers are.
        Real browsers always send certain headers.
        Scripts/bots often skip them.
        
        Returns a score between 0 (normal) and 1 (very suspicious)
        """
        # These are headers that normal browsers always send
        expected_headers = {'user-agent', 'accept', 'accept-language'}
        
        anomaly_scores = []
        for record in records:
            headers = record.get('headers', {})
            # Convert header keys to lowercase for comparison
            header_keys = set(k.lower() for k in headers.keys())
            
            # How many expected headers are MISSING?
            missing = expected_headers - header_keys
            score = len(missing) / len(expected_headers)
            anomaly_scores.append(score)
        
        return sum(anomaly_scores) / len(anomaly_scores) if anomaly_scores else 0.0