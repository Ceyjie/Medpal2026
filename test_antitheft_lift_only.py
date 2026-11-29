#!/usr/bin/env python3
"""
test_antitheft_lift_only.py -- verify audio plays ONLY on lift detection.

Verifies:
  1. MedPalAlertSystem() construction is silent (no boot greeting)
  2. tracker_geminiV3.5.py source has no unconditional announce_boot/shutdown
  3. Idle polling is silent (nothing plays without a lift)
  4. Lift -> exactly 1 L1 announcement
  5. Continued lift -> exactly 1 L2, then cap * L3 (each exactly 1)
  6. After THEFT_LEVEL_3_MAX_REPEATS, no more audio (cap respected)
  7. Put-down interrupts + clears state + no further audio
  8. Second lift after clearance re-fires L1

Modes:
  --audio       allow real audio output (default: muted)
  --real-mpu    interactive physical MPU test at the end
  --tracker-path PATH  tracker source for the boot/shutdown check

Exit 0 = PASS, exit 1 = FAIL.
"""

import os
import sys
import time
import argparse
import threading

from alert_system import (
    MedPalAlertSystem,
    SpeechAnnouncer,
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

    def check(self, name, cond, detail=""):
        if cond:
            print(f"  PASS  {name}")
            self.passed += 1
        else:
            print(f"  FAIL  {name}" + (f"   [{detail}]" if detail else ""))
            self.failed += 1

    def summary(self):
        total = self.passed + self.failed
        print()
        print("=" * 60)
        print(f"  {self.passed}/{total} passed, {self.failed} failed")
        print("=" * 60)
        return self.failed == 0


# ============================================================
# Stub lift detector -- full control over lift events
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
        self.lifted = True
        self._next = True

    def end(self):
        self.lifted = False


# ============================================================
# SpeechSpy -- intercepts every say() and every low-level audio attempt
# ============================================================
class SpeechSpy:
    def __init__(self, speech):
        self.speech = speech
        self.say_calls = []
        self.play_calls = []
        self.interrupts = []
        self._lock = threading.Lock()

        self._orig_say = speech.say
        self._orig_play = speech._play
        self._orig_piper_std = speech._speak_piper_std
        self._orig_piper_plus = speech._speak_piper_plus
        self._orig_espeak = speech._speak_espeak
        self._orig_interrupt = getattr(speech, "interrupt", None)

        speech.say = self._hooked_say
        speech._play = self._hooked_play
        speech._speak_piper_std = self._hooked_piper_std
        speech._speak_piper_plus = self._hooked_piper_plus
        speech._speak_espeak = self._hooked_espeak
        if self._orig_interrupt is not None:
            speech.interrupt = self._hooked_interrupt

    def _hooked_say(self, text, blocking=False):
        with self._lock:
            self.say_calls.append((time.time(), text))
        return self._orig_say(text, blocking=blocking)

    def _hooked_play(self, wav_path):
        with self._lock:
            self.play_calls.append((time.time(), "play", wav_path))

    def _hooked_piper_std(self, text):
        with self._lock:
            self.play_calls.append((time.time(), "piper_std", text))

    def _hooked_piper_plus(self, text):
        with self._lock:
            self.play_calls.append((time.time(), "piper_plus", text))

    def _hooked_espeak(self, text):
        with self._lock:
            self.play_calls.append((time.time(), "espeak", text))

    def _hooked_interrupt(self):
        with self._lock:
            self.interrupts.append(time.time())
        return self._orig_interrupt()

    def restore(self):
        self.speech.say = self._orig_say
        self.speech._play = self._orig_play
        self.speech._speak_piper_std = self._orig_piper_std
        self.speech._speak_piper_plus = self._orig_piper_plus
        self.speech._speak_espeak = self._orig_espeak
        if self._orig_interrupt is not None:
            self.speech.interrupt = self._orig_interrupt

    def clear(self):
        with self._lock:
            self.say_calls.clear()
            self.play_calls.clear()
            self.interrupts.clear()

    def say_snapshot(self):
        with self._lock:
            return list(self.say_calls)

    def play_snapshot(self):
        with self._lock:
            return list(self.play_calls)

    def interrupt_snapshot(self):
        with self._lock:
            return list(self.interrupts)


def wait_for_worker(spy, timeout=1.5):
    """Wait until the speech queue is empty and no subprocess is in flight."""
    if spy is None or spy.speech is None:
        return True
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with spy.speech._lock:
                q_empty = len(spy.speech._queue) == 0
                proc = getattr(spy.speech, "_current_proc", None)
        except AttributeError:
            return True
        if q_empty and proc is None:
            time.sleep(0.05)
            try:
                with spy.speech._lock:
                    q_empty = len(spy.speech._queue) == 0
                    proc = getattr(spy.speech, "_current_proc", None)
            except AttributeError:
                return True
            if q_empty and proc is None:
                return True
        time.sleep(0.02)
    return False


# ============================================================
# Test 1 -- construction is silent
# ============================================================
def test_construction_silent(runner):
    print("\n[test] construction is silent")
    calls = []
    orig_say = SpeechAnnouncer.say

    def hooked_say(self, text, blocking=False):
        calls.append(text)
        return orig_say(self, text, blocking=blocking)

    SpeechAnnouncer.say = hooked_say
    alerts = None
    try:
        # Use a non-existent MPU address so we don't contend for I2C
        alerts = MedPalAlertSystem(mpu_address=0x99)
        time.sleep(0.5)
    except Exception as e:
        print(f"  WARN  construction raised: {e}")
    finally:
        SpeechAnnouncer.say = orig_say
        if alerts is not None and alerts.speech is not None:
            try:
                alerts.speech.stop()
            except Exception:
                pass

    runner.check("no say() during construction",
                 len(calls) == 0,
                 f"got {len(calls)}: {calls[:2]}")


# ============================================================
# Test 2 -- tracker source check (no unconditional boot/shutdown)
# ============================================================
def test_tracker_source(runner, path="tracker_geminiV3.5.py"):
    print(f"\n[test] tracker source has no unconditional boot/shutdown")
    if not os.path.exists(path):
        print(f"  SKIP  {path} not found (run from ~/2026medpal/)")
        return
    with open(path) as f:
        src = f.read()

    has_boot = "alerts.announce_boot()" in src
    has_shutdown = "alerts.announce_shutdown()" in src

    runner.check("no 'alerts.announce_boot()' in tracker",
                 not has_boot,
                 "remove the call from main() if you want lift-only audio")
    runner.check("no 'alerts.announce_shutdown()' in tracker",
                 not has_shutdown,
                 "remove the call from finally: block")


# ============================================================
# Test 3 -- full lift sequence
# ============================================================
def reset(alerts, stub, spy):
    stub.end()
    stub._next = False
    alerts._theft_active = False
    alerts._theft_start_time = None
    alerts._theft_levels_fired = 0
    if alerts.speech is not None:
        try:
            alerts.speech.interrupt()
        except Exception:
            pass
    time.sleep(0.25)
    spy.clear()


def test_full_lift_sequence(runner, alerts, spy, stub, cap):
    print("\n[test] full lift sequence: audio only on lift")

    reset(alerts, stub, spy)

    # ---- 3a. Idle ----
    for _ in range(30):
        alerts.check_lift()
        time.sleep(0.02)
    wait_for_worker(spy, timeout=0.5)
    n = len(spy.say_snapshot())
    runner.check("idle is silent", n == 0,
                 f"got {n} say calls while idle")

    # ---- 3b. L1 on lift ----
    spy.clear()
    stub.trigger_once()
    alerts.check_lift()
    wait_for_worker(spy, timeout=1.5)
    say = spy.say_snapshot()
    runner.check("L1: exactly 1 say call", len(say) == 1,
                 f"got {len(say)}")
    if say:
        text = say[0][1]
        runner.check("L1: text is level-1",
                     "Excuse me" in text or "lifted off" in text,
                     f"got: {text[:70]!r}")

    # ---- 3c. L2 after THEFT_LEVEL_2_AFTER ----
    spy.clear()
    if alerts._theft_start_time is not None:
        alerts._theft_start_time = time.time() - (THEFT_LEVEL_2_AFTER + 0.1)
    alerts.check_lift()
    wait_for_worker(spy, timeout=1.5)
    say = spy.say_snapshot()
    runner.check(f"L2: exactly 1 say call at +{THEFT_LEVEL_2_AFTER}s",
                 len(say) == 1, f"got {len(say)}")
    if say:
        text = say[0][1]
        runner.check("L2: text is level-2",
                     "Warning" in text or "still being lifted" in text,
                     f"got: {text[:70]!r}")

    # ---- 3d. L3 repeats ----
    for r in range(cap):
        spy.clear()
        t = THEFT_LEVEL_3_AFTER + r * THEFT_LEVEL_3_REPEAT + 0.1
        if alerts._theft_start_time is not None:
            alerts._theft_start_time = time.time() - t
        alerts.check_lift()
        wait_for_worker(spy, timeout=1.5)
        say = spy.say_snapshot()
        runner.check(f"L3 #{r+1}: exactly 1 say call",
                     len(say) == 1, f"got {len(say)}")
        if say:
            text = say[0][1]
            runner.check(f"L3 #{r+1}: text is level-3",
                         "Emergency" in text or "stolen" in text,
                         f"got: {text[:70]!r}")

    # ---- 3e. Cap respected ----
    spy.clear()
    for _ in range(10):
        if alerts._theft_start_time is not None:
            alerts._theft_start_time = time.time() - 1000.0
        alerts.check_lift()
        time.sleep(0.01)
    wait_for_worker(spy, timeout=1.0)
    n = len(spy.say_snapshot())
    runner.check(f"cap: no more audio after {cap} repeats",
                 n == 0, f"got {n} extra say calls")

    # ---- 3f. Put-down interrupts and silences ----
    before_interrupts = len(spy.interrupt_snapshot())
    spy.clear()
    stub.end()
    time.sleep(2.1)                 # exceed the 2s debounce
    alerts.check_lift()
    wait_for_worker(spy, timeout=0.5)

    runner.check("put-down clears _theft_active",
                 not alerts._theft_active)
    runner.check("put-down clears _theft_levels_fired",
                 alerts._theft_levels_fired == 0,
                 f"levels={alerts._theft_levels_fired}")
    runner.check("put-down called interrupt()",
                 len(spy.interrupt_snapshot()) > before_interrupts,
                 f"{before_interrupts} -> {len(spy.interrupt_snapshot())}")
    n = len(spy.say_snapshot())
    runner.check("put-down: no new audio", n == 0,
                 f"got {n} say calls after put-down")


# ============================================================
# Test 4 -- second lift after clearance re-arms L1
# ============================================================
def test_second_lift(runner, alerts, spy, stub):
    print("\n[test] second lift re-arms L1 (audio still lift-only)")

    reset(alerts, stub, spy)

    stub.trigger_once()
    alerts.check_lift()
    wait_for_worker(spy, timeout=1.0)
    say = spy.say_snapshot()
    runner.check("second lift: exactly 1 say call (L1 again)",
                 len(say) == 1, f"got {len(say)}")
    if say:
        text = say[0][1]
        runner.check("second lift: text is L1",
                     "Excuse me" in text or "lifted off" in text,
                     f"got: {text[:70]!r}")

    # cleanup
    stub.end()
    time.sleep(2.1)
    alerts.check_lift()


# ============================================================
# Test 5 (optional) -- interactive physical MPU
# ============================================================
def test_real_mpu(runner, alerts, spy):
    print("\n[test] real MPU lift (interactive)")
    if alerts.lift is None:
        print("  SKIP  no MPU on this system")
        return
    print("  >>> Lift & wiggle the robot now, then put it down.")
    print("  >>> Waiting up to 30s...")
    spy.clear()

    t0 = time.time()
    detected = False
    while time.time() - t0 < 30:
        alerts.check_lift()
        if alerts._theft_active and not detected:
            detected = True
            print(f"  >>> LIFT DETECTED at t={time.time() - t0:.1f}s")
        if detected and not alerts._theft_active:
            print(f"  >>> LIFT ENDED at t={time.time() - t0:.1f}s")
            break
        time.sleep(0.05)
    wait_for_worker(spy, timeout=1.0)

    runner.check("real lift detected", detected)
    n = len(spy.say_snapshot())
    runner.check("real lift produced audio", n >= 1,
                 f"got {n} say calls")


# ============================================================
# Main
# ============================================================
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--audio", action="store_true",
                   help="allow real audio output (default: silent)")
    p.add_argument("--real-mpu", action="store_true",
                   help="interactive physical MPU test at the end")
    p.add_argument("--tracker-path", default="tracker_geminiV3.5.py",
                   help="path to tracker source for the boot/shutdown check")
    args = p.parse_args()

    print("=" * 60)
    print("  MedPal anti-theft: audio only on lift detection")
    print(f"  audio output: {'ON' if args.audio else 'OFF (muted)'}")
    print("=" * 60)

    runner = TestRunner()

    # ---- 1. Construction silent ----
    test_construction_silent(runner)

    # ---- 2. Tracker source check ----
    test_tracker_source(runner, path=args.tracker_path)

    # ---- 3-4. Full sequence with stub lift ----
    alerts = MedPalAlertSystem()
    if alerts.speech is None:
        print("\n  FATAL: no SpeechAnnouncer -- cannot test audio")
        return 1

    if not args.audio:
        alerts.speech.enabled = False

    spy = SpeechSpy(alerts.speech)
    stub = StubLift()
    real_lift = alerts.lift

    try:
        alerts.lift = stub
        cap = MedPalAlertSystem.THEFT_LEVEL_3_MAX_REPEATS
        test_full_lift_sequence(runner, alerts, spy, stub, cap)
        test_second_lift(runner, alerts, spy, stub)
    finally:
        alerts.lift = real_lift

    # ---- 5. Optional real MPU ----
    if args.real_mpu:
        test_real_mpu(runner, alerts, spy)

    # ---- cleanup ----
    spy.restore()
    if alerts.speech is not None:
        try:
            alerts.speech.stop()
        except Exception:
            pass

    ok = runner.summary()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
