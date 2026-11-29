#!/usr/bin/env python3
"""
test_antitheft_live.py -- interactive live anti-theft demo with MPU telemetry.

Shows:
  * Live MPU-6050 readings (x/y/z, magnitude, deviation from 1g) and a
    bar that fills as deviation approaches LIFT_THRESHOLD_G.
  * Alarm state: is theft active? which level fired? countdown to next?
  * Audio state: which TTS engine, queue length, currently playing?
  * Every announcement, timestamped, printed as it fires.
  * Every TTS error captured (not just the first, unlike alert_system.py).

Run it, then physically lift and wiggle/tilt the robot:
  - Watch the deviation bar. It must cross `thr=30%` for at least 150 ms.
  - Level 1 plays immediately; L2 at 10 s; L3 at 25/40/55 s; then silent.
  - Put down -> audio cuts off, alarm clears.
  - Lift again -> fresh Level 1.

Runs until Ctrl+C.
"""
import sys
import math
import time
import argparse

from alert_system import (
    MedPalAlertSystem,
    THEFT_LEVEL_2_AFTER,
    THEFT_LEVEL_3_AFTER,
    THEFT_LEVEL_3_REPEAT,
    LIFT_THRESHOLD_G,
    LIFT_CONFIRM_SEC,
    G_MS2,
)


def ts():
    return time.strftime("%H:%M:%S")


# ============================================================
# MPU monitor -- hooks I2C reads, remembers latest values
# ============================================================
class MPUMonitor:
    def __init__(self, lift):
        self.lift = lift
        self.last_read = {'x': 0.0, 'y': 0.0, 'z': 0.0,
                          'mag': 0.0, 'deviation': 0.0}
        self.history = []           # last 30 deviation samples
        self._orig = lift.sensor.get_accel_data
        lift.sensor.get_accel_data = self._hooked

    def _hooked(self):
        try:
            a = self._orig()
        except Exception:
            return {'x': 0.0, 'y': 0.0, 'z': 0.0}
        try:
            x, y, z = a['x'], a['y'], a['z']
            mag = math.sqrt(x * x + y * y + z * z)
            dev = abs(mag - G_MS2) / G_MS2
            self.last_read = {'x': x, 'y': y, 'z': z,
                              'mag': mag, 'deviation': dev}
            self.history.append(dev)
            if len(self.history) > 30:
                self.history.pop(0)
        except Exception:
            pass
        return a

    def restore(self):
        try:
            self.lift.sensor.get_accel_data = self._orig
        except Exception:
            pass


# ============================================================
# Audio monitor -- captures say() calls and TTS errors
# ============================================================
class AudioMonitor:
    def __init__(self, speech):
        self.speech = speech
        self.say_calls = []
        self.errors = []           # [(t, engine, msg)]

        if speech is None:
            return

        self._orig_say = speech.say
        speech.say = self._hooked_say

        # Wrap speak backends to catch every failure (alert_system.py
        # only prints the FIRST one, then sets _warned_playback=True
        # and stays silent). We want to see every error.
        for attr in ("_speak_piper_std", "_speak_piper_plus", "_speak_espeak"):
            orig = getattr(speech, attr, None)
            if orig is not None:
                setattr(speech, attr, self._wrap_speak(attr, orig))

    def _hooked_say(self, text, blocking=False):
        self.say_calls.append((time.time(), text))
        return self._orig_say(text, blocking=blocking)

    def _wrap_speak(self, name, orig):
        def wrapper(text):
            try:
                return orig(text)
            except Exception as e:
                self.errors.append((time.time(), name, str(e)))
                raise
        return wrapper

    def restore(self):
        if self.speech is None:
            return
        try:
            self.speech.say = self._orig_say
        except Exception:
            pass

    def status(self):
        if self.speech is None:
            return "DISABLED: no TTS engine"
        if not self.speech.enabled:
            return "MUTED: speech.enabled = False"
        eng = self.speech.engine or "?"
        try:
            with self.speech._lock:
                q = len(self.speech._queue)
            proc = getattr(self.speech, "_current_proc", None)
        except Exception:
            q, proc = "?", None
        busy = "playing" if proc is not None else "idle"
        errs = f"  {len(self.errors)} err" if self.errors else ""
        return f"{eng}  queue={q}  {busy}{errs}"


# ============================================================
# Live monitor -- hooks each announce, prints timestamped
# ============================================================
class LiveMonitor:
    def __init__(self, alerts):
        self.alerts = alerts
        self.was_active = False
        self.level_log = []
        self.lift_start_wall = None
        self.cap = MedPalAlertSystem.THEFT_LEVEL_3_MAX_REPEATS

        self._orig = {
            "L1": alerts.announce_anti_theft_level_1,
            "L2": alerts.announce_anti_theft_level_2,
            "L3": alerts.announce_anti_theft_level_3,
        }
        alerts.announce_anti_theft_level_1 = self._wrap("L1", self._orig["L1"])
        alerts.announce_anti_theft_level_2 = self._wrap("L2", self._orig["L2"])
        alerts.announce_anti_theft_level_3 = self._wrap("L3", self._orig["L3"])

    def _wrap(self, label, fn):
        def wrapper():
            now = time.time()
            start = self.alerts._theft_start_time or now
            elapsed = now - start
            self.level_log.append((label, now, elapsed))
            # Clear the live status area, then print the event
            sys.stdout.write("\r\033[K")   # wipe live line
            sys.stdout.flush()
            if label == "L1":
                desc = 'L1  -- "Excuse me. This is MedPal..."'
            elif label == "L2":
                desc = 'L2  -- "Warning. Still being lifted..."'
            else:
                n = sum(1 for x in self.level_log if x[0] == "L3")
                cap_s = self.cap if self.cap >= 0 else "inf"
                desc = f'L3 (#{n}/{cap_s})  -- "Emergency! Help!"'
            print(f"[{ts()}]   >> {desc}   t=+{elapsed:.2f}s", flush=True)
            fn()
        return wrapper

    def restore(self):
        self.alerts.announce_anti_theft_level_1 = self._orig["L1"]
        self.alerts.announce_anti_theft_level_2 = self._orig["L2"]
        self.alerts.announce_anti_theft_level_3 = self._orig["L3"]

    def update(self):
        active = self.alerts._theft_active
        if active and not self.was_active:
            self.was_active = True
            self.level_log = []
            self.lift_start_wall = self.alerts._theft_start_time or time.time()
            sys.stdout.write("\r\033[K")
            print(f"[{ts()}] >>> LIFT DETECTED -- alarm armed", flush=True)
        elif not active and self.was_active:
            elapsed = 0.0
            if self.lift_start_wall:
                elapsed = time.time() - self.lift_start_wall
            self.was_active = False
            self.lift_start_wall = None
            sys.stdout.write("\r\033[K")
            print(f"[{ts()}] >>> LIFT ENDED at t=+{elapsed:.2f}s -- cleared",
                  flush=True)

    def live_line(self, mpu, audio):
        r = mpu.last_read
        dev = r['deviation']
        thr = LIFT_THRESHOLD_G

        # Deviation bar: [####......] thr=30%
        bar_len = 16
        filled = min(bar_len, int((dev / thr) * bar_len))
        bar = "#" * filled + "." * (bar_len - filled)

        # Lift state
        if self.alerts._theft_active:
            state = "ALARM"
        elif getattr(self.alerts.lift, "lifted", False):
            state = "lift?"
        else:
            state = "idle "

        # Alarm detail
        if self.alerts._theft_active and self.alerts._theft_start_time:
            el = time.time() - self.alerts._theft_start_time
            lvl = self.alerts._theft_levels_fired
            if lvl < 2:
                nxt, name = THEFT_LEVEL_2_AFTER, "L2"
            elif self.cap >= 0 and (lvl - 2) >= self.cap:
                nxt, name = None, "cap"
            else:
                idx = max(0, lvl - 2)
                nxt = THEFT_LEVEL_3_AFTER + idx * THEFT_LEVEL_3_REPEAT
                name = f"L3#{idx + 1}"
            if nxt is None:
                alarm = f"L{lvl} t=+{el:.1f}s CAP(silent)"
            else:
                alarm = f"L{lvl} t=+{el:.1f}s next {name} in {max(0, nxt-el):.1f}s"
        else:
            alarm = "no lift"

        a = audio.status()

        return (f"\r  MPU x={r['x']:+5.2f} y={r['y']:+5.2f} z={r['z']:+5.2f} "
                f"|g|={r['mag']:4.2f} dev={dev*100:4.1f}% "
                f"[{bar}] thr={thr*100:.0f}%  "
                f"{state} | {alarm} | {a}\033[K")


# ============================================================
# Main
# ============================================================
def main():
    p = argparse.ArgumentParser(description="Live anti-theft demo with MPU telemetry")
    p.add_argument("--duration", type=int, default=0,
                   help="auto-stop after N seconds (0 = until Ctrl+C)")
    p.add_argument("--no-audio", action="store_true",
                   help="mute TTS to test MPU-only")
    p.add_argument("--refresh", type=float, default=0.2,
                   help="live-line refresh interval (default 0.2s)")
    args = p.parse_args()

    print("=" * 72)
    print("  MedPal anti-theft LIVE test (with MPU telemetry)")
    print("=" * 72)

    alerts = MedPalAlertSystem()

    # ---- Audio diagnostics ----
    print(f"\n[{ts()}] Audio diagnostics:")
    if alerts.speech is None:
        print("  speech:        NONE  (no TTS engine available)")
        print("  => lift will fire, but nothing will play")
        print("  => run: python3 test_audio.py")
    else:
        print(f"  engine:        {alerts.speech.engine}")
        print(f"  model:         {alerts.speech.model_path}")
        print(f"  enabled:       {alerts.speech.enabled}")
        print(f"  audio device:  {alerts.speech.audio_device}")
        if args.no_audio:
            alerts.speech.enabled = False
            print("  -> MUTED by --no-audio")
        elif not alerts.speech.enabled:
            # Shouldn't happen unless something set it False -- fix it
            print("  -> WARNING: enabled was False, forcing ON for this test")
            alerts.speech.enabled = True
        else:
            print("  -> audio is ON")

    # ---- MPU diagnostics ----
    print(f"\n[{ts()}] MPU diagnostics:")
    if alerts.lift is None:
        print("  sensor:        NOT FOUND")
        print("  => run: i2cdetect -y 1  (expect '68' at 0x68)")
        return 1
    print(f"  sensor:        MPU-6050 @ 0x68")
    print(f"  gravity basis: {G_MS2} m/s^2")
    print(f"  threshold:     {LIFT_THRESHOLD_G * 100:.0f}% deviation from 1g")
    print(f"  confirm time:  {LIFT_CONFIRM_SEC * 1000:.0f} ms")
    print("  NOTE: a static lift barely changes |g|. You must")
    print("        WIGGLE or TILT the robot for detection to fire.")

    # ---- Setup monitors ----
    mpu = MPUMonitor(alerts.lift)
    audio = AudioMonitor(alerts.speech)
    monitor = LiveMonitor(alerts)

    # ---- Schedule ----
    cap = MedPalAlertSystem.THEFT_LEVEL_3_MAX_REPEATS
    print(f"\n[{ts()}] Escalation schedule:")
    print(f"             L1   at t =  0s")
    print(f"             L2   at t = {THEFT_LEVEL_2_AFTER:.0f}s")
    for r in range(cap):
        t = THEFT_LEVEL_3_AFTER + r * THEFT_LEVEL_3_REPEAT
        print(f"             L3#{r+1} at t = {t:.0f}s")
    print(f"             silence after {cap} L3 plays")

    print()
    print("=" * 72)
    print("  Lift the robot, then WIGGLE / TILT it side-to-side.")
    print("  Watch `dev=` go above 30% and the bar fill.")
    print("  Ctrl+C to stop.")
    print("=" * 72)
    print()

    start = time.monotonic()
    last_refresh = 0.0
    last_err = 0

    try:
        while True:
            if args.duration and (time.monotonic() - start) >= args.duration:
                sys.stdout.write("\r\033[K")
                print(f"\n[auto-stop] {args.duration}s reached")
                break

            alerts.check_lift()
            monitor.update()

            # Any new TTS errors?
            if audio.errors and len(audio.errors) > last_err:
                for t_, eng, msg in audio.errors[last_err:]:
                    sys.stdout.write("\r\033[K")
                    print(f"[{ts()}] !! TTS ERROR ({eng}): {msg}", flush=True)
                last_err = len(audio.errors)

            now = time.monotonic()
            if now - last_refresh >= args.refresh:
                last_refresh = now
                sys.stdout.write(monitor.live_line(mpu, audio))
                sys.stdout.flush()

            time.sleep(0.05)   # 20 Hz check_lift

    except KeyboardInterrupt:
        sys.stdout.write("\r\033[K")
        print("\n\n[stopped by user]")

    finally:
        sys.stdout.write("\r\033[K")
        print()
        monitor.restore()
        audio.restore()
        mpu.restore()

        if alerts.speech is not None:
            try:
                alerts.speech.interrupt()
                alerts.speech.stop()
            except Exception:
                pass

        # ---- Summary ----
        print("=" * 72)
        if monitor.level_log:
            print("  Last lift summary:")
            for label, wall, elapsed in monitor.level_log:
                print(f"    {label:<4} fired at t=+{elapsed:.3f}s")
        else:
            print("  No lift was detected this session.")
            print("  If you DID lift the robot, the MPU never crossed the")
            print("  threshold. Try wiggling/tilting more aggressively.")

        if audio.errors:
            print(f"\n  Audio errors ({len(audio.errors)}):")
            for t_, eng, msg in audio.errors[:5]:
                print(f"    {eng}: {msg[:100]}")
        elif audio.speech is None:
            print("\n  Audio: no engine (nothing could have played)")
        elif audio.say_calls:
            print(f"\n  Audio: {len(audio.say_calls)} say() call(s), 0 errors")
        else:
            print("\n  Audio: no say() calls were made")
        print("=" * 72)

    return 0


if __name__ == "__main__":
    sys.exit(main())
