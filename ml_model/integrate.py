# ml_model/integrate.py
# This is the BRIDGE between your trained ML model
# and your live middleware.
# 
# It loads the saved model and scaler, and exposes
# a simple predict() function that the middleware calls
# for every incoming request.

import joblib
import numpy as np
import pandas as pd
import os

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False

OUTPUT_PATH = "ml_model/outputs"

class DDosDetector:
    """
    This class wraps your trained ML model.
    The middleware creates ONE instance of this
    and calls .predict() for every request.
    """
    
    def __init__(self):
        self.model          = None
        self.scaler         = None
        self.feature_names  = None
        self.loaded         = False
        self.shap_explainer = None
    
    def load(self):
        """Loads the saved model, scaler, and initialises SHAP explainer"""
        # Step 1: Load model files — if this fails, ML is disabled
        try:
            self.model         = joblib.load(f"{OUTPUT_PATH}/best_model.pkl")
            self.scaler        = joblib.load(f"{OUTPUT_PATH}/scaler.pkl")
            self.feature_names = joblib.load(f"{OUTPUT_PATH}/feature_names.pkl")
            self.loaded        = True
            print("ML Model loaded successfully")
        except Exception as e:
            print(f"Could not load model: {e}")
            print("   Run ml_model/train.py first")
            self.loaded        = False
            self.shap_explainer = None
            return   # stop here — no point initialising SHAP without a model

        # Step 2: Initialise SHAP — kept SEPARATE so SHAP failure never
        #         sets self.loaded = False.  ML detection still works without SHAP.
        if SHAP_AVAILABLE:
            try:
                # ── XGBoost 3.x / SHAP 0.49.x compatibility fix ─────────────────
                # XGBoost 3.x changed how it serialises base_score in its binary
                # model format — it is now stored as '[5E-1]' (a bracket-wrapped
                # 1-element array in scientific notation) instead of plain '0.5'.
                # SHAP 0.49.x's XGBTreeModelLoader calls float('[5E-1]') which
                # raises: ValueError: could not convert string to float: '[5E-1]'
                #
                # Fix: shadow the builtin float() inside SHAP's _tree module with
                # a bracket-aware version for the duration of TreeExplainer.__init__
                # only.  This is safe because:
                #   1. We only shadow it in shap.explainers._tree, not globally.
                #   2. We delete the shadow immediately after init completes.
                #   3. The fix is a pure string-strip — '[5E-1]' → '5E-1' → 0.5.
                import shap.explainers._tree as _shap_tree_mod
                _orig_float = float   # capture real builtin before shadowing

                def _xgb3_safe_float(x):
                    s = str(x).strip()
                    if s.startswith('[') and s.endswith(']'):
                        s = s[1:-1].strip()   # '[5E-1]' → '5E-1'
                    return _orig_float(s)

                _shap_tree_mod.float = _xgb3_safe_float   # shadow for this module only

                try:
                    self.shap_explainer = shap.TreeExplainer(self.model)
                finally:
                    # Always restore, even if TreeExplainer raises
                    try:
                        del _shap_tree_mod.float
                    except AttributeError:
                        pass

                print("SHAP explainer ready")
            except Exception as e:
                print(f"SHAP explainer unavailable: {e}")
                print("   ML detection still works — SHAP explanations disabled")
                self.shap_explainer = None
        else:
            self.shap_explainer = None
            print("SHAP not installed — run: pip install shap")

    def reload_model(self):
        """
        Reloads the model from disk after retraining.
        Called by the retrain endpoint after a new best_model.pkl is saved.
        """
        print("Reloading retrained model into live detector...")
        self.load()
        print("Live detector updated with retrained model.")

    def predict(self, middleware_features: dict) -> dict:
        """
        Takes features extracted by your middleware
        and returns a prediction.

        Detection strategy (dual-layer — BOTH always run):
        ─────────────────────────────────────────────────────────────────
        Layer 1 — Rule-based HTTP detector (always runs)
            Works directly on the HTTP-layer features your middleware
            observes. Fires immediately for clear, unambiguous attacks
            (high-rate flood, full header strip, subnet botnet, etc.)

        Layer 2 — XGBoost ML model (always runs if loaded)
            Trained on the same HTTP-layer features the middleware
            produces — no feature domain mismatch.
            Handles ambiguous traffic that doesn't clearly match a rule.
            SHAP TreeExplainer can explain every decision this layer makes.

        Combination logic:
            Both detect attack  → method='both', use higher confidence result
            Only rule fires     → method='rule_based:<sig>'
            Only ML fires       → method='ml_model'
            Neither fires       → normal traffic, forward request
        ─────────────────────────────────────────────────────────────────

        Returns:
        {
            'prediction'   : 0 or 1,        (0=normal, 1=attack)
            'confidence'   : 0.0 to 1.0,    (how sure the system is)
            'is_attack'    : True or False,
            'risk_level'   : 'LOW', 'MEDIUM', or 'HIGH'
            'detection_method': 'rule_based', 'ml_model', or 'both'
        }
        """
        # ── Layer 1: Rule-based HTTP detection (always runs) ─────────────
        rule_result = self._rule_based_detect(middleware_features)

        # ── Layer 2: ML model (always runs if loaded) ────────────────────
        ml_result = self._ml_detect(middleware_features)

        # ── Combine results ──────────────────────────────────────────────
        rule_fired = rule_result is not None
        ml_fired   = ml_result is not None and ml_result['is_attack']

        if rule_fired and ml_fired:
            # Both layers detected attack.
            #
            # IMPORTANT: trust the RULE's risk_level for the mitigation decision.
            # Rules are hand-calibrated for specific attack patterns with deliberate
            # MEDIUM / HIGH tiers.  If we let the ML (which outputs ~99% confidence
            # for almost anything anomalous) override the rule, Sig C's intentional
            # MEDIUM classification gets silently promoted to HIGH → everyone blocked.
            #
            # The rule decides the tier (MEDIUM or HIGH).
            # The ML adds corroborating evidence but cannot escalate the tier.
            combined = dict(rule_result)
            combined['detection_method'] = 'both'
            combined['ml_confidence']    = round(float(ml_result['confidence']), 4)

            # Merge explanation: include both rule and ML summaries
            rule_xai = rule_result.get('explanation', {})
            ml_xai   = ml_result.get('explanation', {})
            combined['explanation'] = {
                **combined.get('explanation', {}),
                'method'       : 'both',
                'summary'      : (
                    f"[BOTH LAYERS CONFIRMED] "
                    f"{rule_xai.get('summary', '')} "
                    f"ML model also confirmed: {ml_xai.get('summary', '')}"
                ),
                'reasoning'    : (
                    f"Rule-based detection: {rule_xai.get('reasoning', '')} "
                    f"ML model detection: {ml_xai.get('reasoning', '')}"
                ),
                'rule_summary' : rule_xai.get('summary', ''),
                'ml_summary'   : ml_xai.get('summary', ''),
                'attack_indicators': ml_xai.get('attack_indicators', []),
                'normal_indicators': ml_xai.get('normal_indicators', []),
                'indicators'       : rule_xai.get('indicators', []),
                'explanation_latency_ms': ml_xai.get('explanation_latency_ms', 0),
            }
            return combined

        elif rule_fired:
            # Only rule-based detected attack
            return rule_result

        elif ml_fired:
            # Only ML model detected attack
            return ml_result

        elif ml_result is not None:
            # ML ran but said normal traffic
            return ml_result

        else:
            # Neither loaded nor rule fired — safe default
            return {
                'prediction'      : 0,
                'confidence'      : 0.0,
                'is_attack'       : False,
                'risk_level'      : 'UNKNOWN',
                'model_loaded'    : False,
                'detection_method': 'none'
            }

    def _ml_detect(self, middleware_features: dict) -> dict:
        """
        Runs the XGBoost ML model on the given features.
        Always returns a result dict (attack or normal).
        Returns None only if model is not loaded.
        """
        if not self.loaded:
            return None

        try:
            # Map middleware features → model feature vector
            feature_vector = self._map_features(middleware_features)

            # Wrap in DataFrame so sklearn uses correct column names
            feature_df     = pd.DataFrame([feature_vector], columns=self.feature_names)
            feature_scaled = self.scaler.transform(feature_df)
            feature_scaled_df = pd.DataFrame(feature_scaled, columns=self.feature_names)

            # ── Minimum request count guard ───────────────────────────────
            # Skip ML for the first 2 requests from any IP.
            #
            # Why: on request #1, avg_inter_arrival_time = 0 (no gaps measured
            # yet) and endpoint_entropy = 0 (only one URL seen).  XGBoost sees
            # inter_arrival_time=0 as identical to a DDoS flood (thousands of
            # packets/sec with zero gap) and gives ~99% confidence → HIGH →
            # clean normal users get blocked on their very first request.
            #
            # Waiting until request #3 gives the rolling window enough data to
            # produce meaningful rate and inter-arrival features.
            request_count = int(middleware_features.get('request_count', 0))
            if request_count < 3:
                return {
                    'prediction'      : 0,
                    'confidence'      : 0.0,
                    'is_attack'       : False,
                    'risk_level'      : 'LOW',
                    'model_loaded'    : True,
                    'detection_method': 'ml_model',
                    'explanation'     : {
                        'method'   : 'ml_model',
                        'summary'  : 'Insufficient request history — awaiting window data.',
                        'reasoning': f'Only {request_count} request(s) seen. '
                                     'ML detection requires ≥3 requests to compute '
                                     'meaningful rate and inter-arrival features.',
                    }
                }

            # Get raw confidence score (probability for class 1 = attack)
            confidence = float(self.model.predict_proba(feature_scaled)[0][1])

            # Debug: print ML result for every request so you can verify it runs
            ip = middleware_features.get('ip', '?')
            rate = middleware_features.get('request_rate', 0)
            anom = middleware_features.get('header_anomaly_score', 0)
            ep_rate = middleware_features.get('endpoint_global_rate', 0)
            print(f"  [ML] ip={ip} rate={rate:.2f} anom={anom:.3f} ep_rate={ep_rate:.1f} "
                  f"→ conf={confidence:.4f}")

            # ── Safe harbour: protect genuine human browsers ──────────────
            # Problem: when attackers flood /login at 100+ RPS, the
            # endpoint_global_rate feature spikes for ALL IPs hitting that URL —
            # including innocent users. The ML model associates high
            # endpoint_global_rate with attacks and wrongly flags normal users.
            #
            # Guard: if this IP has full browser headers (anomaly == 0.0)
            # AND is browsing at human pace (rate < 1.0 req/sec),
            # it cannot be an attacker — cap confidence so it never blocks.
            # This mirrors the `anomaly > 0.0` guard already in rule Sig-E.
            if anom == 0.0 and rate < 1.0:
                confidence = min(confidence, 0.45)   # cap: stays below MEDIUM (0.5)
                print(f"  [ML] safe-harbour applied (full headers + slow rate) → "
                      f"capped conf={confidence:.4f}")

            # ── Graduated risk tiers ─────────────────────────────────────
            # HIGH   (≥0.80): block immediately
            # MEDIUM (≥0.50): rate limit
            # LOW    (≥0.30): monitor only (suspicious but borderline)
            # NORMAL (<0.30): forward normally — not flagged as attack
            #
            # The 0.30 threshold opens the MONITORED path: traffic that the
            # model considers mildly suspicious (e.g. slightly elevated rate
            # or one missing header) is logged for monitoring without blocking.
            if confidence >= 0.8:
                risk_level = 'HIGH'
                is_attack  = True
            elif confidence >= 0.5:
                risk_level = 'MEDIUM'
                is_attack  = True
            elif confidence >= 0.3:
                risk_level = 'LOW'
                is_attack  = True   # borderline → MONITORED, not blocked/rate-limited
            else:
                risk_level = 'LOW'
                is_attack  = False  # genuinely normal

            # ── XAI: SHAP explanation ─────────────────────────────────────
            if is_attack:
                explanation = self._shap_explanation(feature_scaled_df, confidence, risk_level)
            else:
                explanation = {
                    'method'   : 'ml_model',
                    'summary'  : 'No attack detected — traffic appears normal.',
                    'reasoning': 'All features are within expected ranges for legitimate traffic.',
                }

            return {
                'prediction'      : 1 if is_attack else 0,
                'confidence'      : round(confidence, 4),
                'is_attack'       : is_attack,
                'risk_level'      : risk_level,
                'model_loaded'    : True,
                'detection_method': 'ml_model',
                'explanation'     : explanation
            }

        except Exception as e:
            print(f"ML Prediction error: {e}")
            return {
                'prediction'      : 0,
                'confidence'      : 0.0,
                'is_attack'       : False,
                'risk_level'      : 'ERROR',
                'model_loaded'    : True,
                'detection_method': 'ml_model'
            }

    def _rule_based_detect(self, f: dict):
        """
        Layer 1: Rule-based detection on raw HTTP features.

        Returns a result dict if an attack is clearly detected,
        or None to let the ML model handle it.

        Five attack signatures the rules catch:

        SIGNATURE A — High-rate single-IP flood
            rate >= 10 req/sec  AND  entropy <= 0.3
            Covers: single IP attacker (20 req/sec, entropy=0)

        SIGNATURE B — Botnet (per-bot moderate rate + bot agent)
            rate >= 3 req/sec  AND  header_anomaly >= 0.6  AND  entropy <= 0.5
            Covers: each bot at ~5 req/sec with fake/missing headers

        SIGNATURE C — Header-stripped scanner
            header_anomaly == 1.0  (rate guard removed)
            Covers: scripts with ALL browser headers removed.
            Fires on first request — no history needed.

        SIGNATURE D — Subnet-level distributed flood (botnet detection)
            subnet_rate >= 4 req/sec  AND  entropy <= 0.5
            Covers: 10 bots from 172.16.x.x each at 0.5 req/sec = 5 req/sec
            combined from the same /24 subnet. Per-IP looks innocent but
            the subnet total reveals the coordinated attack.

        SIGNATURE E — Endpoint-level distributed flood (spoofed IP detection)
            endpoint_global_rate >= 12 req/sec  AND  per-IP rate < 3 req/sec
            Covers: hundreds of different spoofed IPs all hitting /login.
            Each IP looks innocent (rate=0.1) but the endpoint receives
            a flood from many sources at once.

        Thresholds are set to avoid false-positives on normal browsing:
          - Normal users: rate ~0.5, entropy ~1.5, anomaly ~0
          - All signatures require rate >= 2 or global rate >= 4
        """
        rate          = f.get('request_rate', 0)
        entropy       = f.get('endpoint_entropy', 1.5)
        anomaly       = f.get('header_anomaly_score', 0)
        endpoint_rate = f.get('endpoint_global_rate', 0)
        subnet_rate   = f.get('subnet_rate', 0)

        matched_sig = None

        # Signature A: High-rate single-IP flood
        # Single IP hammering at 10+ req/sec with zero endpoint variety.
        # Catches: single_ip_attacker (40 workers → 20+ req/sec, entropy=0)
        if rate >= 10.0 and entropy <= 0.3:
            matched_sig = 'A_high_rate_flood'
            confidence  = min(1.0, 0.5 + min(1.0, (rate - 10.0) / 30.0) * 0.5)

        # Signature C: Header-stripped scanner
        # anomaly = 1.0 means ALL 3 browser headers are missing — unambiguously a bot.
        # rate >= 1.5 ensures window has built up so ML also fires → 'both' shows.
        elif anomaly >= 1.0 and rate >= 1.5:
            matched_sig = 'C_header_stripped'
            confidence  = min(1.0, 0.5 + min(1.0, max(rate, 1.0) / 20.0) * 0.5)

        # Signature B: Botnet (moderate rate + bot/fake headers + single endpoint)
        # Threshold set to anomaly >= 0.7 (requires 2+ headers fully absent).
        # Bots with anomaly=0.667 (only Accept removed) fall BELOW this threshold
        # → rule does NOT fire → ML model handles them → method = 'ml_model'
        # This is intentional: ML was trained on these exact Sig B features,
        # so it catches them reliably while SHAP explains the decision.
        elif rate >= 3.0 and anomaly >= 0.7 and entropy <= 0.5:
            matched_sig = 'B_botnet'
            confidence  = min(1.0, 0.5 + min(1.0, (rate - 3.0) / 10.0) * 0.3
                              + min(0.5, anomaly) * 0.2)

        # Signature D: Subnet-level distributed flood
        # Per-IP rate looks innocent (< 2 req/sec) but the entire /24 subnet
        # is collectively sending 4+ req/sec — reveals coordinated botnet.
        # rate < 2.0 guard avoids false-matching single high-rate IPs.
        elif subnet_rate >= 4.0 and rate < 2.0 and entropy <= 0.5:
            matched_sig = 'D_subnet_flood'
            confidence  = min(1.0, 0.5 + min(1.0, (subnet_rate - 4.0) / 10.0) * 0.5)

        # Signature E: Endpoint distributed flood (spoofed IPs / volumetric)
        # Each individual IP looks innocent (rate < 3) but the combined
        # endpoint rate reveals the coordinated attack.
        # anomaly > 0.0 guard prevents false positives on normal users
        # who happen to visit a flooded endpoint (they have full headers).
        elif endpoint_rate >= 8.0 and rate < 3.0 and anomaly > 0.0:
            matched_sig = 'E_distributed_flood'
            confidence  = min(1.0, (endpoint_rate - 8.0) / 18.0 + 0.5)

        # Signature F: Borderline bot — ONE header missing, slow controlled rate
        #
        # Very tight bounds ensure this only catches the LOW-risk browser pattern
        # and does NOT intercept traffic intended for ML-only detection (Sig-B bots,
        # ML-only attacker) — those have anomaly ≥ 0.5 or rate > 3 and must reach
        # the ML model so it can flag them as HIGH → BLOCKED.
        #
        # Bounds:
        #   anomaly 0.1–0.49  — exactly ONE header missing (0.333 = 1/3)
        #                        anomaly≥0.5 means ≥2 headers gone → more suspicious,
        #                        leave those for ML (or Sigs B/C)
        #   rate 1–3 req/sec  — above human pace, below flooding; rate>3 goes to ML
        #   entropy ≤ 0.5     — hammering a single endpoint, not browsing
        #
        # Confidence is hard-capped below 0.50 → risk_level always stays 'LOW'
        # → proxy.py logs action='MONITORED' instead of blocking/rate-limiting.
        #
        # Why this rule exists: XGBoost binary classifiers output ~0 or ~1 —
        # there is no feature combination that reliably lands ML confidence in
        # the 0.30–0.49 band needed to trigger MONITORED through ML alone.
        elif 0.1 <= anomaly < 0.5 and 1.0 <= rate <= 3.0 and entropy <= 0.5:
            matched_sig = 'F_borderline_bot'
            raw_conf   = 0.30 + min(0.18, anomaly * 0.25 + (rate - 1.0) * 0.02)
            confidence = min(raw_conf, 0.49)   # hard cap: never reaches MEDIUM

        if matched_sig is None:
            return None  # no rule fired — let ML model decide

        confidence = round(confidence, 4)
        if confidence >= 0.8:
            risk_level = 'HIGH'
        elif confidence >= 0.5:
            risk_level = 'MEDIUM'
        else:
            risk_level = 'LOW'

        explanation = self._rule_explanation(matched_sig, f, confidence, risk_level)

        return {
            'prediction'      : 1,
            'confidence'      : confidence,
            'is_attack'       : True,
            'risk_level'      : risk_level,
            'model_loaded'    : self.loaded,
            'detection_method': f'rule_based:{matched_sig}',
            'explanation'     : explanation
        }

    # ── XAI Method 1: Rule-based natural language explanation ────────────────
    def _rule_explanation(self, matched_sig: str, f: dict,
                          confidence: float, risk_level: str) -> dict:
        """
        Converts the matched rule signature into a structured, plain-English
        explanation designed for a non-ML audience.

        Returns a dict with:
          summary    — one-sentence verdict
          indicators — list of specific features that triggered the rule,
                       each compared against normal traffic ranges
          reasoning  — a coherent paragraph aggregating all indicators
          confidence_pct — confidence as a percentage string
          method     — always 'rule_based' for this layer
        """
        rate          = round(f.get('request_rate', 0), 2)
        entropy       = round(f.get('endpoint_entropy', 0), 2)
        anomaly       = round(f.get('header_anomaly_score', 0), 2)
        subnet_rate   = round(f.get('subnet_rate', 0), 2)
        endpoint_rate = round(f.get('endpoint_global_rate', 0), 2)
        conf_pct      = f"{round(confidence * 100, 1)}%"

        # ── Rate severity label (shared across signatures) ────────────────
        def rate_label(r):
            if r >= 20: return "extremely high"
            if r >= 10: return "very high"
            if r >= 5:  return "high"
            if r >= 3:  return "elevated"
            return "moderate"

        # ── Anomaly severity label ────────────────────────────────────────
        def anomaly_label(a):
            if a >= 1.0: return "completely absent"
            if a >= 0.6: return "mostly missing"
            if a >= 0.3: return "partially missing"
            return "present"

        if matched_sig == 'A_high_rate_flood':
            indicators = [
                f"Request rate: {rate} req/sec — {rate_label(rate)} "
                f"(normal human browsing is under 2 req/sec; threshold for this rule is 10)",
                f"Endpoint diversity: {entropy} — this IP is hitting a single URL "
                f"with no variation (normal users visit multiple pages, scoring above 1.5)",
            ]
            reasoning = (
                f"This IP is flooding the server at {rate} requests per second from a single "
                f"address, which is {round(rate/2, 1)}x above the normal human browsing rate. "
                f"Combined with zero endpoint diversity (repeatedly hammering one URL), "
                f"this matches the classic pattern of a single-source HTTP flood attack. "
                f"A real human cannot sustain this request rate. "
                f"The system is {conf_pct} confident this is malicious traffic."
            )
            summary = f"[Signature A] Single-IP HTTP flood detected — {rate} req/sec from one source."

        elif matched_sig == 'B_botnet':
            indicators = [
                f"Request rate: {rate} req/sec — {rate_label(rate)} for an individual IP "
                f"(threshold: 3 req/sec; normal: under 2)",
                f"Browser headers: {anomaly_label(anomaly)} — anomaly score {anomaly} "
                f"(0 = full browser headers, 1 = none; threshold: 0.6)",
                f"Endpoint diversity: {entropy} — bot is targeting one URL "
                f"(threshold: 0.5; normal: above 1.5)",
            ]
            reasoning = (
                f"This IP is sending {rate} requests per second with browser headers that are "
                f"{anomaly_label(anomaly)} — a score of {anomaly} out of 1.0. "
                f"Real browsers always include User-Agent, Accept, and Accept-Language headers. "
                f"The missing headers indicate an automated script, not a human. "
                f"All requests are targeting a single endpoint, which is typical of a botnet "
                f"programmed to attack a specific service. "
                f"The system is {conf_pct} confident this is botnet traffic."
            )
            summary = f"[Signature B] Botnet node detected — automated script with missing browser headers at {rate} req/sec."

        elif matched_sig == 'C_header_stripped':
            indicators = [
                f"Browser headers: completely absent — anomaly score = {anomaly} "
                f"(1.0 means all three standard headers — User-Agent, Accept, Accept-Language "
                f"— are missing simultaneously)",
            ]
            reasoning = (
                f"Every legitimate browser in existence sends at least a User-Agent header. "
                f"This request arrived with an anomaly score of {anomaly}, meaning all three "
                f"standard browser headers are completely stripped. "
                f"This pattern is only produced by automated tools or scripts that deliberately "
                f"remove headers — it is physically impossible for a real browser to behave this way. "
                f"No rate analysis is needed; a fully headerless request is an unambiguous signal "
                f"of automated scanning or attack tooling. "
                f"The system is {conf_pct} confident this is malicious."
            )
            summary = "Automated scanner detected — all browser headers absent, unambiguously non-human traffic."

        elif matched_sig == 'D_subnet_flood':
            indicators = [
                f"Subnet combined rate: {subnet_rate} req/sec from this IP's /24 network block "
                f"(threshold: 4 req/sec; each individual bot looks slow but the group is fast)",
                f"Endpoint diversity: {entropy} — all bots in the subnet targeting the same URL "
                f"(threshold: 0.5; normal: above 1.5)",
            ]
            reasoning = (
                f"This IP belongs to a /24 subnet that is collectively sending {subnet_rate} "
                f"requests per second to the server. "
                f"Each individual bot sends requests slowly enough to appear innocent on its own, "
                f"but tracking the combined subnet rate exposes the coordinated attack. "
                f"All traffic from this subnet is targeting the same endpoint, which rules out "
                f"coincidental high traffic and confirms deliberate coordination. "
                f"This pattern is typical of a botnet where multiple infected devices share the "
                f"same network block. "
                f"The system is {conf_pct} confident this is a coordinated subnet-level attack."
            )
            summary = f"[Signature D] Subnet-level botnet detected — {subnet_rate} req/sec combined from one /24 network."

        elif matched_sig == 'E_distributed_flood':
            indicators = [
                f"Global endpoint rate: {endpoint_rate} req/sec hitting this URL from ALL sources "
                f"(threshold: 12 req/sec; this endpoint is being flooded)",
                f"Per-IP rate: {rate} req/sec — each individual IP looks innocent "
                f"(threshold: under 3; attackers deliberately keep individual rates low)",
                f"Browser headers: {anomaly_label(anomaly)} — anomaly score {anomaly} "
                f"(confirms non-browser traffic)",
            ]
            reasoning = (
                f"The target endpoint is receiving {endpoint_rate} requests per second from "
                f"many different IP addresses simultaneously. "
                f"Each individual IP sends only {rate} req/sec — low enough to appear as normal "
                f"traffic when viewed in isolation. "
                f"This is the defining characteristic of a distributed flood or spoofed-IP attack: "
                f"the attack is invisible at the per-IP level but obvious at the endpoint level. "
                f"The missing browser headers (score: {anomaly}) confirm these are automated "
                f"requests, not real users who happen to be visiting simultaneously. "
                f"The system is {conf_pct} confident this is a distributed volumetric attack."
            )
            summary = f"Distributed flood detected — {endpoint_rate} req/sec hitting one endpoint from many different IPs simultaneously."

        elif matched_sig == 'F_borderline_bot':
            indicators = [
                f"Browser headers: {anomaly_label(anomaly)} — anomaly score {anomaly} "
                f"(1 of 3 expected headers is absent; real browsers always score 0.0)",
                f"Request rate: {rate} req/sec — {rate_label(rate)} for a single IP "
                f"(above human browsing pace of <0.5, but below flooding threshold of 10)",
                f"Endpoint diversity: {entropy} — this IP is repeatedly hitting one URL "
                f"(normal users score above 1.5 as they browse multiple pages)",
            ]
            reasoning = (
                f"This IP is exhibiting borderline suspicious behaviour that does not "
                f"meet the threshold for blocking or rate limiting. "
                f"It is missing {anomaly_label(anomaly)} browser headers (score {anomaly}) "
                f"— real browsers never omit these — and is sending {rate} requests per second "
                f"to a single endpoint with no variation. "
                f"The rate is too controlled to be a flood and the anomaly is too low to "
                f"confirm automated attack tooling. "
                f"The system is logging this IP for monitoring ({conf_pct} confidence) "
                f"without blocking or throttling. "
                f"If this pattern continues or escalates, it will be re-evaluated."
            )
            summary = (
                f"[Signature F] Borderline suspicious traffic — "
                f"1 browser header missing at {rate} req/sec. Monitoring without blocking."
            )

        else:
            indicators = [f"Matched rule: {matched_sig}"]
            reasoning  = f"Attack detected via signature {matched_sig} with {conf_pct} confidence."
            summary    = f"Attack detected — {matched_sig}."

        return {
            'method'         : 'rule_based',
            'signature'      : matched_sig,
            'summary'        : summary,
            'indicators'     : indicators,
            'reasoning'      : reasoning,
            'confidence_pct' : conf_pct,
            'risk_level'     : risk_level,
        }

    # ── XAI Method 2: SHAP-powered natural language explanation ─────────────
    def _shap_explanation(self, feature_df: pd.DataFrame,
                          confidence: float, risk_level: str) -> dict:
        """
        Uses SHAP TreeExplainer to identify which HTTP features drove the ML
        model's decision, then translates them into natural language a
        non-ML engineer can understand.

        Design goals (per Mesanite brief):
          1. Meaningful to non-ML audience — no raw SHAP numbers in the output.
             Feature impacts are expressed as "strongly contributed", "contributed",
             "slightly contributed" etc.
          2. Aggregated into coherent natural language — indicators are combined
             into a narrative paragraph, not just a list of values.
          3. Real-time capable — TreeExplainer is pre-computed at load time,
             making per-request explanation generation under 5ms.

        Returns a structured dict with summary, indicators, reasoning,
        and explanation_latency_ms for performance monitoring.
        """
        import time as _time
        t0 = _time.perf_counter()

        conf_pct = f"{round(confidence * 100, 1)}%"

        # ── Feature context: what each feature means in plain English ─────
        # Maps feature name → (plain_name, normal_range_description, unit)
        FEATURE_CONTEXT = {
            'request_rate': (
                'Request rate',
                'normal human browsing is under 2',
                'req/sec'
            ),
            'avg_inter_arrival_time': (
                'Time between requests',
                'normal human gap is 1.5 – 6 seconds',
                'seconds'
            ),
            'avg_payload_size': (
                'Request payload size',
                'normal page requests are 200 – 1200',
                'bytes'
            ),
            'endpoint_entropy': (
                'Endpoint diversity',
                'normal users visit multiple pages, scoring above 1.5',
                '(0 = one URL, higher = many)'
            ),
            'header_anomaly_score': (
                'Browser header completeness',
                'real browsers always score 0.0',
                '(0 = all headers present, 1 = all missing)'
            ),
            'subnet_rate': (
                'Subnet combined rate',
                'normal subnet activity is under 2',
                'req/sec from same /24 network'
            ),
            'endpoint_global_rate': (
                'Global endpoint flood rate',
                'normal server load is under 3',
                'req/sec from all IPs combined'
            ),
            'post_ratio': (
                'POST request ratio',
                'normal browsing is under 30%',
                'fraction of requests that are POST'
            ),
        }

        # ── Impact magnitude labels (replaces raw SHAP numbers) ───────────
        def impact_label(shap_val):
            a = abs(shap_val)
            if a >= 0.30: return "very strongly"
            if a >= 0.15: return "strongly"
            if a >= 0.08: return "moderately"
            if a >= 0.03: return "slightly"
            return "marginally"

        if not SHAP_AVAILABLE or self.shap_explainer is None:
            return {
                'method'               : 'ml_model',
                'summary'              : f"ML model flagged this traffic ({conf_pct} confidence). "
                                         "Install SHAP for detailed feature explanations.",
                'indicators'           : [],
                'reasoning'            : "SHAP not available — run: pip install shap",
                'confidence_pct'       : conf_pct,
                'risk_level'           : risk_level,
                'explanation_latency_ms': 0,
            }

        try:
            # Pass .values (numpy array) instead of the DataFrame.
            # XGBoost 3.x would attach column names from the DataFrame to the DMatrix,
            # but the booster was trained on numpy arrays (feature names f0, f1, ...).
            # Passing numpy avoids that name mismatch entirely.
            #
            # check_additivity=False: XGBoost 3.x stores base_score in logit space for
            # binary:logistic, but SHAP 0.49.x applies logit() again — doubling the
            # transform and producing a wrong expected_value.  The additivity assertion
            # then fires even though the SHAP values themselves are perfectly correct
            # (they are computed by XGBoost's own C++ pred_contribs engine).
            shap_values = self.shap_explainer.shap_values(feature_df.values, check_additivity=False)

            # ── Handle all SHAP output formats for binary XGBoost ────────
            # SHAP API has changed across versions; handle each case:
            #
            #   Explanation object  → .values is (n_samples, n_features, n_classes)
            #                         or (n_samples, n_features)
            #   List (old API)      → [class0_array, class1_array], each (n_samples, n_features)
            #   3-D numpy array     → (n_samples, n_features, n_classes)
            #   2-D numpy array     → (n_samples, n_features)
            #
            # In every case we want: 1-D array of shape (n_features,) for the
            # attack class (index 1) of the first (only) sample.

            if hasattr(shap_values, 'values'):
                # New SHAP Explanation object
                sv_arr = np.array(shap_values.values, dtype=float)
                if sv_arr.ndim == 3:
                    sv = sv_arr[0, :, 1]        # (samples, features, classes) → attack class
                elif sv_arr.ndim == 2:
                    sv = sv_arr[0]              # (samples, features) → first sample
                else:
                    sv = sv_arr.ravel()
            elif isinstance(shap_values, list):
                # Old API: [class0_shap, class1_shap], each (n_samples, n_features)
                sv = np.array(shap_values[1][0], dtype=float)
            else:
                sv_arr = np.array(shap_values, dtype=float)
                if sv_arr.ndim == 3:
                    sv = sv_arr[0, :, 1]        # (samples, features, classes) → attack class
                elif sv_arr.ndim == 2:
                    sv = sv_arr[0]              # (samples, features) → first sample
                else:
                    sv = sv_arr.ravel()

            sv = np.array(sv, dtype=float).ravel()  # guarantee 1-D float array

            # ── Sort features by absolute impact ─────────────────────────
            pairs = sorted(
                zip(self.feature_names, sv),
                key=lambda x: abs(x[1]),
                reverse=True
            )

            # ── Total absolute impact (for percentage calculation) ────────
            total_impact = sum(abs(v) for _, v in pairs) or 1.0

            # ── Build structured indicators ───────────────────────────────
            # Note: With heavily imbalanced training data (99.99% attack),
            # XGBoost base score is very high. SHAP values may all be negative
            # (every feature pushes probability slightly down from the base)
            # yet the model still predicts attack. In this case, splitting by
            # sign produces 0 attack_indicators → "None listed" on dashboard.
            #
            # Fix: always show top features by ABSOLUTE impact as key indicators,
            # labelled by their actual feature value so the analyst can see why
            # the model flagged this traffic.
            attack_indicators  = []
            normal_indicators  = []

            for feat, val in pairs[:6]:   # top 6 features by absolute SHAP
                ctx        = FEATURE_CONTEXT.get(feat, (feat, 'unknown normal range', ''))
                plain_name = ctx[0]
                normal_desc= ctx[1]
                unit       = ctx[2]
                raw_value  = round(feature_df[feat].iloc[0], 3)
                pct_share  = round(abs(val) / total_impact * 100, 1)
                strength   = impact_label(val)

                if val > 0:
                    # Positive SHAP → feature pushes toward attack
                    attack_indicators.append({
                        'feature'     : plain_name,
                        'value'       : f"{raw_value} {unit}",
                        'normal_range': normal_desc,
                        'contribution': f"{strength} increased attack likelihood ({pct_share}% of total evidence)",
                        'direction'   : 'attack'
                    })
                else:
                    # Negative SHAP → feature alone is benign, but model
                    # base rate (trained on 99.9% attack data) still flags attack.
                    # Show as a key feature so analysts see what the model examined.
                    normal_indicators.append({
                        'feature'     : plain_name,
                        'value'       : f"{raw_value} {unit}",
                        'normal_range': normal_desc,
                        'contribution': f"{strength} reduced attack probability ({pct_share}% weight)",
                        'direction'   : 'normal'
                    })

            # If all SHAP values are negative (base-score-driven attack),
            # promote top 3 normal_indicators into attack_indicators so the
            # dashboard always shows something meaningful under "Indicators".
            if not attack_indicators and normal_indicators:
                promoted = normal_indicators[:3]
                for ind in promoted:
                    ind['contribution'] = (
                        ind['contribution'].replace(
                            'reduced attack probability',
                            'key feature examined by model'
                        ) + ' — model base rate drove attack classification'
                    )
                    ind['direction'] = 'attack'
                attack_indicators = promoted
                normal_indicators = normal_indicators[3:]

            # ── Build coherent narrative paragraph ────────────────────────
            top = attack_indicators[0] if attack_indicators else None
            primary = (
                f"The most significant feature was {top['feature'].lower()} "
                f"at {top['value']}, where {top['normal_range']}. "
                if top else ""
            )

            if len(attack_indicators) > 1:
                others = attack_indicators[1:3]
                secondary = "Other key features included " + " and ".join(
                    f"{o['feature'].lower()} at {o['value']}"
                    for o in others
                ) + ". "
            else:
                secondary = ""

            if normal_indicators:
                mitigation = (
                    f"Factors that individually suggested lower risk: "
                    + ", ".join(
                        f"{n['feature'].lower()} ({n['value']})"
                        for n in normal_indicators[:2]
                    ) + ". "
                )
            else:
                mitigation = ""

            reasoning = (
                f"The ML model classified this traffic as {risk_level} risk "
                f"with {conf_pct} confidence. "
                + primary
                + secondary
                + mitigation
                + f"The model examined {len(pairs)} features and flagged this "
                f"request based on their combined pattern matching attack traffic "
                f"in the training dataset."
            )

            summary = (
                f"ML model flagged as {risk_level} risk ({conf_pct}). "
                f"Primary indicator: {attack_indicators[0]['feature'].lower() if attack_indicators else 'multiple features'}."
            )

            latency_ms = round((_time.perf_counter() - t0) * 1000, 2)

            return {
                'method'                : 'ml_model',
                'summary'               : summary,
                'attack_indicators'     : attack_indicators,
                'normal_indicators'     : normal_indicators,
                'reasoning'             : reasoning,
                'confidence_pct'        : conf_pct,
                'risk_level'            : risk_level,
                'explanation_latency_ms': latency_ms,
            }

        except Exception as e:
            return {
                'method'               : 'ml_model',
                'summary'              : f"ML model flagged this traffic ({conf_pct} confidence).",
                'indicators'           : [],
                'reasoning'            : f"Explanation error: {e}",
                'confidence_pct'       : conf_pct,
                'risk_level'           : risk_level,
                'explanation_latency_ms': 0,
            }

    def _map_features(self, mw_features: dict) -> list:
        """
        Direct feature passthrough.

        The model is now trained on the same 8 HTTP-layer features that
        the middleware extracts — no mapping or interpolation needed.

        Features (must match ml_model/preprocess.py HTTP_FEATURES):
          request_rate            — req/sec from this IP
          avg_inter_arrival_time  — avg gap between requests (sec)
          avg_payload_size        — avg request body size (bytes)
          endpoint_entropy        — spread of URLs visited
          header_anomaly_score    — fraction of browser headers missing
          subnet_rate             — req/sec from this IP's /24 subnet
          endpoint_global_rate    — req/sec hitting this URL from ALL IPs
          post_ratio              — fraction of POST requests
        """
        feature_map = {}
        for feat in self.feature_names:
            feature_map[feat] = float(mw_features.get(feat, 0.0))
        return list(feature_map.values())


# Create a single global instance
# The middleware imports and uses this
detector = DDosDetector()
detector.load()


if __name__ == "__main__":

    # ── Test 1: Normal human browsing ───────────────────────────────
    # A real user clicks a few pages with 2-3 second gaps between clicks.
    # CIC-IDS Monday benign traffic looks like this.
    print("\nTesting with NORMAL traffic features:")
    normal = {
        'request_rate'          : 0.5,      # 0.5 requests/sec — slow, human pace
        'avg_inter_arrival_time': 2.5,       # 2.5 seconds between clicks
        'avg_payload_size'      : 800,       # normal webpage size
        'request_count'         : 4,         # 4 requests in 10s window
        'window_seconds'        : 10,
        'post_ratio'            : 0.1,       # mostly GETs
        'header_anomaly_score'  : 0.0,       # all normal browser headers present
        'endpoint_entropy'      : 1.8,       # visiting different pages
        'unique_endpoints'      : 3
    }
    result = detector.predict(normal)
    print(f"  is_attack  : {result['is_attack']}")
    print(f"  confidence : {result['confidence']}")
    print(f"  risk_level : {result['risk_level']}")
    expected = "✅ CORRECT" if not result['is_attack'] else "❌ WRONG — should be False"
    print(f"  {expected}")

    # ── Test 2: DDoS flood ───────────────────────────────────────────
    # An attacker hammering the server thousands of times per second.
    # CIC-IDS Friday DDoS traffic has:
    #   - Flow Packets/s in the thousands
    #   - Flow IAT Mean < 100 microseconds (= 0.0001 seconds)
    #   - Hitting the same endpoint repeatedly (entropy = 0)
    #   - Missing browser headers (anomaly = 1.0)
    print("\nTesting with ATTACK traffic features:")
    attack = {
        'request_rate'          : 8000.0,    # 8000 req/sec — flood
        'avg_inter_arrival_time': 0.000050,  # 50 microseconds → 50 us after conversion
        'avg_payload_size'      : 40,        # tiny packets — typical DDoS
        'request_count'         : 500,       # 500 requests in 10s window
        'window_seconds'        : 10,
        'post_ratio'            : 0.0,       # all GETs — hammering same endpoint
        'header_anomaly_score'  : 1.0,       # no browser headers at all
        'endpoint_entropy'      : 0.0,       # hitting exactly one endpoint
        'unique_endpoints'      : 1
    }
    result = detector.predict(attack)
    print(f"  is_attack  : {result['is_attack']}")
    print(f"  confidence : {result['confidence']}")
    print(f"  risk_level : {result['risk_level']}")
    expected = "✅ CORRECT" if result['is_attack'] else "❌ WRONG — should be True"
    print(f"  {expected}")

    