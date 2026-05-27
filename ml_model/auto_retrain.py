# ml_model/auto_retrain.py
#
# Automatic Model Retraining
# ─────────────────────────────────────────────────────────────────────────────
# Purpose:
#   Watches ml_model/dataset/new_patterns.csv.
#   When RETRAIN_THRESHOLD (default: 50) unknown attack patterns have
#   accumulated, it:
#     1. Merges new_patterns.csv into training_data.csv
#     2. Runs preprocess.py  (re-scales, re-splits the dataset)
#     3. Runs train.py       (retrains all 4 models, picks the best one)
#     4. Reloads the live ML detector in the running middleware
#     5. Clears new_patterns.csv to start the next collection cycle
#
# Called by:
#   middleware/proxy.py  —  called automatically after every unknown pattern
#                           is saved; runs only when should_retrain() is True.
#
# Can also be run manually from the project root:
#   python ml_model/auto_retrain.py
#
# ─────────────────────────────────────────────────────────────────────────────

import subprocess
import sys
import logging
import time
import os
import threading
from pathlib import Path

# Lazy import — only needed when called from the middleware, where the
# live detector object exists.  When run standalone, this may not be available.
_detector = None

logger = logging.getLogger(__name__)

# ─── Configuration ────────────────────────────────────────────────────────────
RETRAIN_THRESHOLD = int(os.getenv("RETRAIN_THRESHOLD", "50"))

# ─── Race condition guard ─────────────────────────────────────────────────────
# Prevents multiple background threads from triggering retrain simultaneously.
# Without this, 5 requests arriving at once after the threshold is hit will
# each spawn a thread and each run the full retrain pipeline in parallel.
_retrain_lock  = threading.Lock()
_retrain_active = False   # True while a retrain is in progress

# Path to the retrain history log
RETRAIN_LOG = Path("logs/retrain_history.json")

# ─── Import capture helpers ───────────────────────────────────────────────────
# This is always available — capture_patterns.py is in the same package.
from ml_model.capture_patterns import (
    get_new_pattern_count,
    merge_new_patterns_into_training,
    clear_new_patterns,
    should_retrain,
)


def set_detector(detector_instance):
    """
    Called by the middleware to register the live detector object.
    After retraining, we call detector.reload_model() so the running
    server switches to the new model without a restart.
    """
    global _detector
    _detector = detector_instance


def trigger_retrain(reason: str = "threshold_reached") -> dict:
    """
    Executes the full retrain pipeline:
        merge new patterns → preprocess → train → reload live model

    Args:
        reason: Short label for the log entry (e.g. "threshold_reached", "manual").

    Returns a dict with:
        success       : bool
        merged        : int — rows merged from new_patterns.csv
        duration_secs : float — how long the full pipeline took
        reason        : str
        error         : str (only present on failure)
    """
    start = time.time()
    logger.info(
        f"AUTO-RETRAIN | Starting — reason={reason} | "
        f"new patterns: {get_new_pattern_count()}/{RETRAIN_THRESHOLD}"
    )

    # ── Step 1: Merge new patterns into training_data.csv ─────────────────
    merged = merge_new_patterns_into_training()
    if merged == 0:
        logger.warning("AUTO-RETRAIN | No patterns merged — aborting retrain.")
        return {
            'success'      : False,
            'merged'       : 0,
            'duration_secs': round(time.time() - start, 2),
            'reason'       : reason,
            'error'        : "No patterns were merged into training data."
        }
    logger.info(f"AUTO-RETRAIN | Merged {merged} new patterns into training_data.csv")

    # ── Step 2: Re-run preprocessing ──────────────────────────────────────
    logger.info("AUTO-RETRAIN | Running preprocess.py ...")
    try:
        result = subprocess.run(
            [sys.executable, "ml_model/preprocess.py"],
            capture_output=True,
            text=True,
            timeout=120
        )
        if result.returncode != 0:
            raise RuntimeError(result.stderr or result.stdout)
        logger.info("AUTO-RETRAIN | preprocess.py completed successfully")
    except Exception as e:
        logger.error(f"AUTO-RETRAIN | preprocess.py failed: {e}")
        return {
            'success'      : False,
            'merged'       : merged,
            'duration_secs': round(time.time() - start, 2),
            'reason'       : reason,
            'error'        : f"preprocess.py failed: {e}"
        }

    # ── Step 3: Re-run training ────────────────────────────────────────────
    logger.info("AUTO-RETRAIN | Running train.py ...")
    try:
        result = subprocess.run(
            [sys.executable, "ml_model/train.py"],
            capture_output=True,
            text=True,
            timeout=300   # 5 minute timeout for training
        )
        if result.returncode != 0:
            raise RuntimeError(result.stderr or result.stdout)
        logger.info("AUTO-RETRAIN | train.py completed successfully")
    except Exception as e:
        logger.error(f"AUTO-RETRAIN | train.py failed: {e}")
        return {
            'success'      : False,
            'merged'       : merged,
            'duration_secs': round(time.time() - start, 2),
            'reason'       : reason,
            'error'        : f"train.py failed: {e}"
        }

    # ── Step 4: Reload the live detector ──────────────────────────────────
    if _detector is not None:
        try:
            _detector.reload_model()
            logger.info("AUTO-RETRAIN | Live detector reloaded with new model")
        except Exception as e:
            logger.warning(f"AUTO-RETRAIN | Live reload failed (restart middleware): {e}")
    else:
        logger.info(
            "AUTO-RETRAIN | No live detector registered — "
            "restart middleware to load new model"
        )

    # ── Step 5: Clear the captured patterns (start fresh cycle) ───────────
    clear_new_patterns()

    # ── Step 6: Log this retrain event ────────────────────────────────────
    duration = round(time.time() - start, 2)
    _log_retrain_event(reason=reason, merged=merged, duration=duration)

    logger.info(
        f"AUTO-RETRAIN | Complete ✓ | "
        f"merged={merged} patterns | "
        f"time={duration}s"
    )

    return {
        'success'      : True,
        'merged'       : merged,
        'duration_secs': duration,
        'reason'       : reason,
    }


def maybe_retrain(reason: str = "threshold_reached") -> dict | None:
    """
    Checks if enough patterns have accumulated and triggers retraining
    only when the threshold is reached.

    Thread-safe: uses a lock so only ONE retrain runs at a time even if
    multiple background threads call this simultaneously (race condition fix).

    Returns the result dict from trigger_retrain(), or None if threshold
    not yet reached or retrain already in progress.

    Called by the middleware after every unknown pattern is saved.
    """
    global _retrain_active

    if not should_retrain():
        return None   # not enough patterns yet

    # Acquire lock — if another thread is already retraining, skip
    if not _retrain_lock.acquire(blocking=False):
        logger.info("AUTO-RETRAIN | Retrain already in progress — skipping duplicate trigger")
        return None

    try:
        # Double-check inside lock (another thread may have just finished
        # and cleared patterns — don't retrain again immediately)
        if _retrain_active:
            return None
        _retrain_active = True

        logger.info(
            f"AUTO-RETRAIN | Threshold reached "
            f"({get_new_pattern_count()} patterns) — triggering retrain"
        )
        return trigger_retrain(reason=reason)
    finally:
        _retrain_active = False
        _retrain_lock.release()


def _log_retrain_event(reason: str, merged: int, duration: float) -> None:
    """Appends a JSON record to logs/retrain_history.json."""
    import json
    RETRAIN_LOG.parent.mkdir(parents=True, exist_ok=True)

    # Read existing history
    history = []
    if RETRAIN_LOG.exists():
        try:
            with open(RETRAIN_LOG, 'r') as f:
                history = json.load(f)
        except (json.JSONDecodeError, IOError):
            history = []

    history.append({
        'timestamp'    : time.strftime('%Y-%m-%d %H:%M:%S'),
        'reason'       : reason,
        'patterns_merged': merged,
        'duration_secs': duration,
    })

    with open(RETRAIN_LOG, 'w') as f:
        json.dump(history, f, indent=2)


def get_retrain_history() -> list:
    """Returns the retrain history log as a list of dicts."""
    import json
    if not RETRAIN_LOG.exists():
        return []
    try:
        with open(RETRAIN_LOG, 'r') as f:
            return json.load(f)
    except Exception:
        return []


if __name__ == "__main__":
    """
    Manual retrain trigger — run from project root:
        python ml_model/auto_retrain.py
    """
    import logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s | %(levelname)s | %(message)s'
    )
    print("=" * 60)
    print("MANUAL RETRAIN TRIGGER")
    print("=" * 60)
    count = get_new_pattern_count()
    print(f"  New patterns captured: {count}")
    if count == 0:
        print("  No new patterns to train on. Exiting.")
        sys.exit(0)

    print(f"  Proceeding with retrain ({count} new patterns)...")
    result = trigger_retrain(reason="manual")
    if result['success']:
        print(f"\n✅ Retrain complete — {result['merged']} patterns merged in {result['duration_secs']}s")
    else:
        print(f"\n❌ Retrain failed: {result.get('error', 'unknown error')}")
        sys.exit(1)
