#!/usr/bin/env python3
"""
test_antitheft.py -- standalone anti-theft test for MedPal.

Tests ONLY the alert_system.py anti-theft logic. Does NOT need:
  - the camera
  - the tracker / tracker_geminiV3.5.py
  - the web UI
  - the ESP32 / motors (which are currently in a boot loop)
  - the MPU-6050 (synthetic mode mocks it)

Two test modes:
  python3 test_antitheft.py --silent         # logic only, no audio (fast)
  python3 test_antitheft.py --audio          # audible, matches real behaviour
  python3 test_antitheft.py --real-mpu       # also test the physical MPU

Exit code 0 = all tests passed, 1 = any test failed.
"""

import sys
import time
import argparse

from alert_system import (
    MedPalAlertSystem,
    THEFT_LEVEL_2_AFTER,
    THEFT_LEVEL_3_AFTER,
    THEFT_LEVEL_3_REPEAT,
)


# ============================================================
# Test harness
# ============================================================
class TestRunner:
    def __init__(self):
        self.passed = 0
        self.failed = 0

    def check(self, name, condition, detail=""):
        if condition:
            print(f"  PASS  {name}")
            self.passed += 1
        else:
            print(f"  FAIL  {name}" + (f"   [{detail}]" if detail else ""))
            self.failed += 1

    def summary(self):
        total = self.passed + self.failed
        print(f"\n{'=' * 55}")
        print(f"  {self.passed}/{total} passed, {self.failed} failed")
        print(f"{'=' * 55}")
        return self.failed == 0


class StubLift:
    """
    Synthetic lift detector -- we control when update() returns True
    and when `.lifted` flips back to False, without touching the MPU.
    """

    def __init__(self):
        self.lifted = False
        self._next_update_returns = False

    def update(self):
        r = self._next_update_returns
        self._next_update_returns = False
        return r

    def simulate_lift(self):
        self.lifted = True
        self._next_update_returns = True

    def simulate_end(self):
        self.lifted = False


def reset_theft_state(alerts):
    alerts._theft_active = False
    alerts._theft_start_time = None
    alerts._theft_levels_fired = 0


def advance_theft_clock(alerts, seconds):
    """Pretend the lift happened `seconds` ago (no real wait)."""
    if alerts._theft_start_time is not None:
        alerts._theft_start_time = time.time() - seconds


# ============================================================
# Tests
# ============================================================
def test_init(runner):
    print("\n[test] init + boot")
    try:
        alerts = MedPalAlertSystem()
        runner.check("MedPalAlertSystem constructed", True)
    except Exception as e:
        runner.check("MedPalAlertSystem constructed", False, str(e))
        return None

    runner.check("speech announcer present", alerts.speech is not None)
    if alerts.speech is not None:
        runner.check("TTS engine selected", alerts.speech.engine is not None,
                     f"engine={alerts.speech.engine}")
        print(f"        engine: {alerts.speech.engine}")
    runner.check("lift detector present", alerts.lift is not None)
    if alerts.lift is None:
        print("        (no MPU -- interactive --real-mpu will be skipped)")
    return alerts


def test_interrupt(runner, alerts):
    print("\n[test] SpeechAnnouncer.interrupt()")
    if alerts.speech is None:
        print("  SKIP  no speech engine")
        return
    if not alerts.speech.enabled:
        # even with audio off, interrupt() must clear state
        pass

    before = alerts.speech._interrupt_counter
    alerts.speech.say("This is a long test sentence that would take "
                      "several seconds to speak out loud completely.")
    alerts.speech.say("And a second queued item after the first one.")
    time.sleep(0.2)

    alerts.speech.interrupt()

    runner.check("interrupt bumps counter",
                 alerts.speech._interrupt_counter > before,
                 f"{before} -> {alerts.speech._interrupt_counter}")
    runner.check("queue drained",
                 len(alerts.speech._queue) == 0,
                 f"queue len = {len(alerts.speech._queue)}")
    time.sleep(0.4)


def test_escalation_synthetic(runner, alerts):
    print("\n[test] level escalation (synthetic timing)")
    if alerts.speech is None:
        print("  SKIP  no speech engine")
        return

    real_lift = alerts.lift
    real_speech_enabled = alerts.speech.enabled
    alerts.lift = StubLift()
    reset_theft_state(alerts)

    try:
        # --- lift fires level 1 ---
        alerts.lift.simulate_lift()
        triggered = alerts.check_lift()
        runner.check("level 1 fires on lift",
                     triggered and alerts._theft_active,
                     f"active={alerts._theft_active} "
                     f"levels={alerts._theft_levels_fired}")
        runner.check("counter = 1",
                     alerts._theft_levels_fired == 1,
                     f"levels={alerts._theft_levels_fired}")

        # --- too early, no escalation ---
        advance_theft_clock(alerts, THEFT_LEVEL_2_AFTER * 0.5)
        alerts.check_lift()
        runner.check(f"no escalation at {THEFT_LEVEL_2_AFTER * 0.5:.0f}s",
                     alerts._theft_levels_fired == 1,
                     f"levels={alerts._theft_levels_fired}")

        # --- level 2 ---
        advance_theft_clock(alerts, THEFT_LEVEL_2_AFTER + 0.5)
        alerts.check_lift()
        runner.check(f"level 2 fires at ~{THEFT_LEVEL_2_AFTER:.0f}s",
                     alerts._theft_levels_fired == 2,
                     f"levels={alerts._theft_levels_fired}")

        # --- level 3 #1 ---
        advance_theft_clock(alerts, THEFT_LEVEL_3_AFTER + 0.5)
        alerts.check_lift()
        runner.check(f"level 3 #1 fires at ~{THEFT_LEVEL_3_AFTER:.0f}s",
                     alerts._theft_levels_fired == 3,
                     f"levels={alerts._theft_levels_fired}")

        # --- level 3 #2 ---
        advance_theft_clock(
            alerts, THEFT_LEVEL_3_AFTER + THEFT_LEVEL_3_REPEAT + 0.5)
        alerts.check_lift()
        runner.check(
            f"level 3 #2 fires at "
            f"~{THEFT_LEVEL_3_AFTER + THEFT_LEVEL_3_REPEAT:.0f}s",
            alerts._theft_levels_fired == 4,
            f"levels={alerts._theft_levels_fired}")

        # --- level 3 #3 ---
        advance_theft_clock(
            alerts,
            THEFT_LEVEL_3_AFTER + 2 * THEFT_LEVEL_3_REPEAT + 0.5)
        alerts.check_lift()
        runner.check(
            f"level 3 #3 fires at "
            f"~{THEFT_LEVEL_3_AFTER + 2 * THEFT_LEVEL_3_REPEAT:.0f}s",
            alerts._theft_levels_fired == 5,
            f"levels={alerts._theft_levels_fired}")

        # --- cap behavior ---
        cap = alerts.THEFT_LEVEL_3_MAX_REPEATS
        if cap >= 0:
            advance_theft_clock(
                alerts,
                THEFT_LEVEL_3_AFTER + 3 * THEFT_LEVEL_3_REPEAT + 0.5)
            alerts.check_lift()
            runner.check(f"level 3 capped at {cap} repeats",
                         alerts._theft_levels_fired == 2 + cap,
                         f"levels={alerts._theft_levels_fired} "
                         f"expected={2 + cap}")
        else:
            print("  SKIP  cap test (THEFT_LEVEL_3_MAX_REPEATS = -1)")

        # --- put-down clears everything ---
        alerts.lift.simulate_end()
        time.sleep(2.1)                    # must exceed the 2s debounce
        alerts.check_lift()
        runner.check("put-down clears _theft_active",
                     not alerts._theft_active)
        runner.check("put-down resets level counter",
                     alerts._theft_levels_fired == 0,
                     f"levels={alerts._theft_levels_fired}")

    finally:
        alerts.lift = real_lift
        alerts.speech.enabled = real_speech_enabled
        reset_theft_state(alerts)


def test_putdown_interrupts_speech(runner, alerts):
    print("\n[test] put-down cuts current announcement")
    if alerts.speech is None:
        print("  SKIP  no speech engine")
        return

    real_lift = alerts.lift
    alerts.lift = StubLift()
    reset_theft_state(alerts)

    try:
        alerts.lift.simulate_lift()
        alerts.check_lift()
        runner.check("lift re-armed", alerts._theft_active)

        time.sleep(2.1)                    # exceed 2s debounce
        before = alerts.speech._interrupt_counter
        alerts.lift.simulate_end()
        alerts.check_lift()

        runner.check("speech interrupted on put-down",
                     alerts.speech._interrupt_counter > before,
                     f"{before} -> {alerts.speech._interrupt_counter}")
        runner.check("state cleared after put-down",
                     not alerts._theft_active)
    finally:
        alerts.lift = real_lift
        reset_theft_state(alerts)


def test_second_lift_rearms(runner, alerts):
    print("\n[test] a second lift after clearance re-fires level 1")
    if alerts.speech is None:
        print("  SKIP  no speech engine")
        return

    real_lift = alerts.lift
    alerts.lift = StubLift()
    reset_theft_state(alerts)

    try:
        # first lift
        alerts.lift.simulate_lift()
        alerts.check_lift()
        first_count = alerts._theft_levels_fired
        runner.check("first lift fires", first_count >= 1)

        # clear it
        time.sleep(2.1)
        alerts.lift.simulate_end()
        alerts.check_lift()
        runner.check("first lift cleared", not alerts._theft_active)

        # second lift
        alerts.lift.simulate_lift()
        alerts.check_lift()
        runner.check("second lift re-arms level 1",
                     alerts._theft_levels_fired == 1,
                     f"levels={alerts._theft_levels_fired}")
    finally:
        time.sleep(2.1)
        alerts.lift.simulate_end()
        alerts.check_lift()
        alerts.lift = real_lift
        reset_theft_state(alerts)


def test_real_mpu(runner, alerts):
    print("\n[test] real MPU lift (interactive)")
    if alerts.lift is None:
        print("  SKIP  no MPU on this system")
        return

    print("  >>> Lift the MPU / robot off the ground for ~3 seconds.")
    print("  >>> Then put it back down.")
    print("  >>> Waiting up to 20 seconds...")

    t0 = time.time()
    detected = False
    ended = False
    while time.time() - t0 < 20:
        alerts.check_lift()
        if alerts._theft_active and not detected:
            detected = True
            print(f"  >>> LIFT DETECTED at t={time.time() - t0:.1f}s")
        if detected and not alerts._theft_active:
            ended = True
            print(f"  >>> LIFT ENDED at t={time.time() - t0:.1f}s")
            break
        time.sleep(0.05)

    runner.check("real lift detected", detected)
    runner.check("real lift ended cleanly", ended)


# ============================================================
# Main
# ============================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--silent", action="store_true",
                        help="mute TTS, run logic only (fast)")
    parser.add_argument("--audio", action="store_true",
                        help="keep TTS audible, hear each level")
    parser.add_argument("--real-mpu", action="store_true",
                        help="add the interactive physical MPU test")
    args = parser.parse_args()

    mode = "silent" if args.silent else "audio" if args.audio else "fast"
    print("=" * 55)
    print("  MedPal anti-theft test")
    print(f"  mode: {mode}")
    print("=" * 55)

    runner = TestRunner()
    alerts = test_init(runner)
    if alerts is None:
        return runner.summary() and 0 or 1

    # In fast mode, disable TTS so tests run in seconds not minutes.
    if alerts.speech is not None and not args.audio:
        alerts.speech.enabled = False

    test_interrupt(runner, alerts)
    test_escalation_synthetic(runner, alerts)
    test_putdown_interrupts_speech(runner, alerts)
    test_second_lift_rearms(runner, alerts)
    if args.real_mpu:
        test_real_mpu(runner, alerts)

    print("\n[cleanup] stopping TTS thread...")
    if alerts.speech is not None:
        try:
            alerts.speech.stop()
        except Exception:
            pass

    ok = runner.summary()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
