#!/usr/bin/env python3
"""
test_antitheft_levels.py -- precise anti-theft level timing test.

Verifies the anti-theft escalation schedule:
    L1   at  t = 0
    L2   at  t = THEFT_LEVEL_2_AFTER           (default 10s)
    L3#1 at  t = THEFT_LEVEL_3_AFTER           (default 25s)
    L3#2 at  t = THEFT_LEVEL_3_AFTER + 1*REPEAT (default 40s)
    L3#3 at  t = THEFT_LEVEL_3_AFTER + 2*REPEAT (default 55s)
    STOP after THEFT_LEVEL_3_MAX_REPEATS (cap=3 by default)

For each level the report shows:
    Expected time | Actual time | Delta | PASS / OUT OF TOL / MISSING

Two run modes:
    --fast          advance internal clock, verify state machine only (~1s)
    --real-time     actually wait the durations, verify wall-clock accuracy (~60s)

Two trigger modes:
    --synthetic     stub lift detector (default, no hardware needed)
    --real-mpu      use the physical MPU (interactive)

Audio:
    --silent        mute TTS (default)
    --audio         keep TTS audible so you hear each level

Examples:
    python3 test_antitheft_levels.py                        # real-time, silent
    python3 test_antitheft_levels.py --fast                 # quick logic check
    python3 test_antitheft_levels.py --audio                # hear the escalation
    python3 test_antitheft_levels.py --real-mpu --audio     # full hardware
"""

import sys
import time
import argparse
import threading

from alert_system import (
    MedPalAlertSystem,
    THEFT_LEVEL_2_AFTER,
    THEFT_LEVEL_3_AFTER,
    THEFT_LEVEL_3_REPEAT,
)


# ============================================================
# Recorder -- captures exact timestamp of each level firing
# ============================================================
class LevelRecorder:
    def __init__(self):
        self.events = []
        self._t0 = None
        self._lock = threading.Lock()

    def start(self):
        with self._lock:
            self._t0 = time.time()
            self.events = []

    def record(self, level_name):
        with self._lock:
            if self._t0 is None:
                self._t0 = time.time()
            elapsed = time.time() - self._t0
            self.events.append((elapsed, level_name))
            print(f"    >> {level_name:<4}  t={elapsed:7.3f}s")

    def snapshot(self):
        with self._lock:
            return list(self.events)


# ============================================================
# Stub lift detector -- we control when it fires
# ============================================================
class StubLift:
    def __init__(self):
        self.lifted = False
        self._next = False

    def update(self):
        r = self._next
        self._next = False
        return r

    def trigger_once(self):
        """Fire one update()==True, then stay 'lifted'."""
        self.lifted = True
        self._next = True

    def end(self):
        self.lifted = False


# ============================================================
# Hook installer -- wraps announce_anti_theft_level_N
# ============================================================
def install_hooks(alerts, recorder):
    orig = {
        "L1": alerts.announce_anti_theft_level_1,
        "L2": alerts.announce_anti_theft_level_2,
        "L3": alerts.announce_anti_theft_level_3,
    }
    def patched(level, fn):
        def wrapper():
            recorder.record(level)
            fn()
        return wrapper
    alerts.announce_anti_theft_level_1 = patched("L1", orig["L1"])
    alerts.announce_anti_theft_level_2 = patched("L2", orig["L2"])
    alerts.announce_anti_theft_level_3 = patched("L3", orig["L3"])
    return orig


def uninstall_hooks(alerts, orig):
    alerts.announce_anti_theft_level_1 = orig["L1"]
    alerts.announce_anti_theft_level_2 = orig["L2"]
    alerts.announce_anti_theft_level_3 = orig["L3"]


# ============================================================
# Expected schedule
# ============================================================
def build_expected(cap):
    """
    Returns list of (label, expected_seconds).

    Labels use an `#N` suffix for L3 repeats so the table is
    readable (L3#1, L3#2, L3#3). The recorder always emits the
    bare `L3` -- comparison uses _base_name() to strip the suffix.
    """
    expected = [
        ("L1",  0.0),
        ("L2",  THEFT_LEVEL_2_AFTER),
    ]
    for r in range(cap):
        t = THEFT_LEVEL_3_AFTER + r * THEFT_LEVEL_3_REPEAT
        expected.append((f"L3#{r+1}", t))
    return expected


def _base_name(name):
    """'L3#2' -> 'L3'. Non-numbered names pass through unchanged."""
    return name.split("#", 1)[0]


# ============================================================
# Fast mode -- state machine only
# ============================================================
def set_elapsed(alerts, seconds):
    """Pretend the theft started `seconds` ago."""
    if alerts._theft_start_time is not None:
        alerts._theft_start_time = time.time() - seconds


def run_fast(alerts, recorder):
    stub = StubLift()
    real_lift = alerts.lift
    alerts.lift = stub
    try:
        alerts._theft_active = False
        alerts._theft_start_time = None
        alerts._theft_levels_fired = 0
        recorder.start()

        # L1
        stub.trigger_once()
        alerts.check_lift()

        # L2
        set_elapsed(alerts, THEFT_LEVEL_2_AFTER + 0.01)
        alerts.check_lift()

        # L3 repeats + cap
        cap = MedPalAlertSystem.THEFT_LEVEL_3_MAX_REPEATS
        for r in range(cap):
            set_elapsed(alerts,
                        THEFT_LEVEL_3_AFTER + r * THEFT_LEVEL_3_REPEAT + 0.01)
            alerts.check_lift()

        # way past cap -- must not fire
        set_elapsed(alerts, 1000.0)
        alerts.check_lift()

        # end theft cleanly
        stub.end()
        set_elapsed(alerts, 2.5)
        alerts.check_lift()
    finally:
        alerts.lift = real_lift


# ============================================================
# Real-time mode -- actually wait
# ============================================================
def run_real_time(alerts, recorder, poll_hz, use_real_mpu, total_duration):
    stub = None
    real_lift = alerts.lift

    if not use_real_mpu:
        stub = StubLift()
        alerts.lift = stub
        stub.trigger_once()
    else:
        print()
        print("  >>> HOLD THE ROBOT OFF THE GROUND AND KEEP TILTING IT.")
        print("  >>> A static lift won't trigger -- the accelerometer needs")
        print("  >>> deviation from 1g, so keep wiggling/tilting.")
        print("  >>> Press Enter when you're ready...")
        input()

    alerts._theft_active = False
    alerts._theft_start_time = None
    alerts._theft_levels_fired = 0
    recorder.start()

    interval = 1.0 / poll_hz
    t_end = time.monotonic() + total_duration
    was_active = False
    ended_at = None

    try:
        while time.monotonic() < t_end:
            alerts.check_lift()

            if alerts._theft_active and not was_active:
                was_active = True
            elif not alerts._theft_active and was_active:
                if recorder._t0 is not None:
                    ended_at = time.time() - recorder._t0
                    print(f"    ** theft ended at t={ended_at:.3f}s **")
                was_active = False

            time.sleep(interval)
    finally:
        if stub is not None:
            stub.end()
        alerts.lift = real_lift

    return was_active, ended_at


# ============================================================
# Verifiers
# ============================================================
def verify_fast(recorder, cap):
    expected = ['L1', 'L2'] + ['L3'] * cap
    actual = [e[1] for e in recorder.events]
    print()
    print(f"  Expected sequence: {expected}")
    print(f"  Actual sequence:   {actual}")
    ok = (actual == expected)
    print(f"  {'PASS' if ok else 'FAIL'}  sequence & count")
    return ok


def verify_real_time(recorder, cap, tolerance_s):
    expected = build_expected(cap)
    events = recorder.snapshot()

    header = (f"  {'Level':<6} {'Expected':>10} {'Actual':>10} "
              f"{'Delta':>10}  Status")
    print()
    print(header)
    print("  " + "-" * (len(header) - 2))

    ok_all = True
    for i, (name, expected_t) in enumerate(expected):
        if i >= len(events):
            print(f"  {name:<6} {expected_t:>9.3f}s {'—':>10} {'—':>10}  MISSING")
            ok_all = False
            continue
        actual_t, actual_name = events[i]
        delta = actual_t - expected_t
        # Compare base names only -- 'L3#1' vs recorded 'L3' is expected.
        if _base_name(actual_name) != _base_name(name):
            print(f"  {name:<6} {expected_t:>9.3f}s {actual_t:>9.3f}s "
                  f"{delta:>+9.3f}s  WRONG LEVEL (got {actual_name})")
            ok_all = False
        elif abs(delta) <= tolerance_s:
            print(f"  {name:<6} {expected_t:>9.3f}s {actual_t:>9.3f}s "
                  f"{delta:>+9.3f}s  PASS")
        else:
            print(f"  {name:<6} {expected_t:>9.3f}s {actual_t:>9.3f}s "
                  f"{delta:>+9.3f}s  OUT OF TOL")
            ok_all = False

    if len(events) > len(expected):
        for i in range(len(expected), len(events)):
            actual_t, actual_name = events[i]
            print(f"  EXTRA {actual_name:<3} {'—':>10} {actual_t:>9.3f}s "
                  f"{'—':>10}  UNEXPECTED")
            ok_all = False

    return ok_all


# ============================================================
# Main
# ============================================================
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fast", action="store_true",
                   help="skip real-time waits, verify state machine only")
    p.add_argument("--real-mpu", action="store_true",
                   help="use the physical MPU (interactive)")
    p.add_argument("--audio", action="store_true",
                   help="keep TTS audible (default: silent)")
    p.add_argument("--tolerance-ms", type=int, default=200,
                   help="allowed timing error per level (default 200ms)")
    p.add_argument("--poll-hz", type=int, default=50,
                   help="check_lift poll rate (default 50 Hz)")
    args = p.parse_args()

    if args.fast and args.real_mpu:
        print("  WARNING: --real-mpu ignored in --fast mode")
        args.real_mpu = False

    cap = MedPalAlertSystem.THEFT_LEVEL_3_MAX_REPEATS
    expected_total = 2 + max(cap, 0)

    print("=" * 65)
    print("  MedPal anti-theft level timing test")
    print(f"  mode:      {'fast (no waiting)' if args.fast else 'real-time'}")
    print(f"  trigger:   {'physical MPU' if args.real_mpu else 'synthetic stub'}")
    print(f"  audio:     {'ON' if args.audio else 'OFF (silent)'}")
    if not args.fast:
        print(f"  tolerance: ±{args.tolerance_ms} ms")
        print(f"  poll:      {args.poll_hz} Hz "
              f"(worst-case error {1000 // args.poll_hz} ms)")
    print("=" * 65)

    print(f"\n  Schedule (cap = {cap}):")
    for name, t in build_expected(cap):
        print(f"    {name:<6} at t = {t:>6.2f}s")
    print(f"  Total levels expected: {expected_total}\n")

    alerts = MedPalAlertSystem()
    if alerts.speech is not None and not args.audio:
        alerts.speech.enabled = False

    recorder = LevelRecorder()
    orig = install_hooks(alerts, recorder)

    try:
        if args.fast:
            print("[running] fast mode -- state machine only")
            run_fast(alerts, recorder)
            ok = verify_fast(recorder, cap)
        else:
            last_t = (THEFT_LEVEL_3_AFTER + (cap - 1) * THEFT_LEVEL_3_REPEAT
                      if cap > 0 else THEFT_LEVEL_2_AFTER)
            duration = last_t + 5.0
            print(f"[running] real-time for {duration:.0f}s\n")
            was_active, ended_at = run_real_time(
                alerts, recorder,
                poll_hz=args.poll_hz,
                use_real_mpu=args.real_mpu,
                total_duration=duration,
            )

            if args.real_mpu:
                events = recorder.snapshot()
                if not events:
                    print("\n  !! No theft was detected.")
                    print("  !! Did you actually lift & move the robot?")
                elif ended_at is not None and ended_at < last_t:
                    print(f"\n  !! Theft ended at t={ended_at:.2f}s "
                          f"before the schedule finished.")
                    print(f"  !! This is CORRECT if you stopped moving it.")
                    print(f"  !! Keep the robot moving for the full "
                          f"{duration:.0f}s to see every level.")

            ok = verify_real_time(recorder, cap, args.tolerance_ms / 1000.0)
    finally:
        uninstall_hooks(alerts, orig)
        if alerts.speech is not None:
            try:
                alerts.speech.stop()
            except Exception:
                pass

    print()
    print("=" * 65)
    print(f"  RESULT: {'PASS' if ok else 'FAIL'}")
    print("=" * 65)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
