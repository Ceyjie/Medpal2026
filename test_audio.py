#!/usr/bin/env python3
"""
test_audio.py -- diagnose the MedPal TTS audio pipeline.

Checks each stage in order so we can pinpoint exactly where "no sound"
breaks:
    1a.  The configured AUDIO_DEVICE (aplay -D plughw:CARD=Device,DEV=0)
    1b.  The ALSA default device (aplay with no -D)
    2.   The SpeechAnnouncer TTS engine selection
    3.   Direct TTS generation (piper → WAV)
    4.   Full SpeechAnnouncer.say() (audible)
    5.   Interrupt behaviour (audible cut-off)

Run as:  python3 test_audio.py

Exit 0 = audio pipeline is healthy, exit 1 = a stage failed.
"""

import os
import sys
import time
import shutil
import subprocess
import tempfile

from alert_system import SpeechAnnouncer, AUDIO_DEVICE


def section(name):
    print(f"\n{'=' * 55}")
    print(f"  {name}")
    print(f"{'=' * 55}")


# ------------------------------------------------------------
# Stage 1a -- configured device
# ------------------------------------------------------------
def play_test_tone(device):
    """Play ~1.5 s of 440 Hz. Returns (ok, error_message)."""
    if shutil.which("speaker-test") is None:
        return _play_wav_fallback(device)

    cmd = ["speaker-test", "-t", "sine", "-f", "440", "-l", "1"]
    if device:
        cmd += ["-D", device]
    try:
        r = subprocess.run(cmd, capture_output=True, timeout=15)
    except FileNotFoundError:
        return False, "speaker-test not found"
    except subprocess.TimeoutExpired:
        return False, "speaker-test timed out"
    if r.returncode == 0:
        return True, ""
    err = (r.stderr.decode("utf-8", errors="replace").strip()[-400:]
           if r.stderr else "(no stderr)")
    return False, err


def _play_wav_fallback(device):
    """If speaker-test isn't installed, use a small generated WAV."""
    try:
        import numpy as np
        import wave
    except ImportError:
        return False, "neither speaker-test nor numpy available"

    sr = 22050
    duration = 1.0
    n = int(sr * duration)
    t = np.linspace(0, duration, n, endpoint=False)
    sig = (np.sin(2 * np.pi * 440 * t) * 0.4 * 32767).astype(np.int16)

    path = tempfile.mktemp(suffix=".wav")
    try:
        with wave.open(path, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(sr)
            w.writeframes(sig.tobytes())

        cmd = ["aplay", "-q"]
        if device:
            cmd += ["-D", device]
        cmd.append(path)
        r = subprocess.run(cmd, capture_output=True, timeout=10)
        if r.returncode == 0:
            return True, ""
        err = (r.stderr.decode("utf-8", errors="replace").strip()[-400:]
               if r.stderr else "(no stderr)")
        return False, err
    finally:
        try: os.unlink(path)
        except Exception: pass


def stage_1a_configured_device():
    section("1a. Configured AUDIO_DEVICE")
    print(f"  AUDIO_DEVICE = {AUDIO_DEVICE!r}")

    if shutil.which("aplay") is None:
        print("  FAIL  aplay not installed  (apt install alsa-utils)")
        return False
    print("  PASS  aplay is installed")

    try:
        out = subprocess.check_output(["aplay", "-L"], text=True, timeout=5)
        cards = [l for l in out.splitlines()
                 if l and not l.startswith((" ", "\t"))]
        print(f"  ALSA cards on this system:")
        for c in cards:
            print(f"        {c}")
    except Exception as e:
        print(f"  WARN  aplay -L failed: {e}")

    print(f"\n  Playing test tone on configured device...")
    ok, err = play_test_tone(AUDIO_DEVICE)
    if ok:
        print(f"  PASS  configured device plays")
        return True
    print(f"  FAIL  configured device failed:")
    for line in err.splitlines()[-5:]:
        print(f"        {line}")
    print(f"\n  Set AUDIO_DEVICE in alert_system.py to one of the")
    print(f"  card names listed above, e.g.:")
    print(f"      AUDIO_DEVICE = 'plughw:CARD=<YourCard>,DEV=0'")
    print(f"  or, to use the ALSA default:")
    print(f"      AUDIO_DEVICE = None")
    return False


def stage_1b_default_device():
    section("1b. ALSA default device")
    print("  Playing test tone on default ALSA device (no -D)...")
    ok, err = play_test_tone(None)
    if ok:
        print("  PASS  default ALSA device works")
        print("  >>> If stage 1a failed but this passed, set")
        print("      AUDIO_DEVICE = None in alert_system.py")
        return True
    print(f"  FAIL  default device failed: {err.splitlines()[-1] if err else '?'}")
    return False


# ------------------------------------------------------------
# Stage 2 -- TTS engine
# ------------------------------------------------------------
def stage_2_tts_init():
    section("2. TTS engine selection")
    s = SpeechAnnouncer()
    print(f"  piper-plus available:  {s.piper_plus_ok}")
    print(f"  piper (tts) available: {s.piper_ok}")
    print(f"  espeak-ng available:   {s.espeak_ok}")
    print(f"  sox available:         {s.sox_available}")
    print(f"  model_path:            {s.model_path}")
    print(f"  model_engine:          {s.model_engine}")
    print(f"  SELECTED engine:       {s.engine}")
    print(f"  enabled:               {s.enabled}")
    if not s.enabled:
        print("  FAIL  no TTS engine available -- cannot produce audio")
        return s, False
    print("  PASS  TTS engine selected")
    return s, True


# ------------------------------------------------------------
# Stage 3 -- direct TTS WAV generation
# ------------------------------------------------------------
def stage_3_generate_wav(s):
    section("3. TTS generates WAV")
    if not s.enabled:
        print("  SKIP  no engine")
        return False
    if s.engine == "espeak":
        print("  SKIP  espeak plays directly, no WAV file")
        return True

    raw_wav = "/tmp/medpal_test_raw.wav"
    if os.path.exists(raw_wav):
        try: os.unlink(raw_wav)
        except Exception: pass

    if s.engine == "piper-plus":
        cmd = ["/home/medpal/2026medpal/piper_plus_env/bin/piper-plus",
               "-m", s.model_path, "-f", raw_wav]
    else:
        cmd = ["python3", "-m", "piper",
               "-m", s.model_path, "-f", raw_wav]

    print(f"  Running: {' '.join(cmd[:3])} ...")
    try:
        r = subprocess.run(cmd, input=b"Testing MedPal audio",
                            capture_output=True, timeout=20)
    except Exception as e:
        print(f"  FAIL  subprocess error: {e}")
        return False

    if r.returncode != 0:
        err = r.stderr.decode("utf-8", errors="replace")[:400]
        print(f"  FAIL  TTS exit {r.returncode}:")
        for line in err.splitlines()[-5:]:
            print(f"        {line}")
        return False

    if not os.path.exists(raw_wav):
        print(f"  FAIL  TTS did not create {raw_wav}")
        return False

    size = os.path.getsize(raw_wav)
    print(f"  PASS  created {raw_wav} ({size} bytes)")

    # Try playing the raw file directly
    print(f"  Playing raw TTS WAV through aplay...")
    rc, _ = play_test_tone(AUDIO_DEVICE)  # tone first to confirm device
    cmd_play = ["aplay", "-q"]
    if AUDIO_DEVICE:
        cmd_play += ["-D", AUDIO_DEVICE]
    cmd_play.append(raw_wav)
    try:
        r2 = subprocess.run(cmd_play, capture_output=True, timeout=15)
        if r2.returncode != 0:
            err = r2.stderr.decode("utf-8", errors="replace")[:300]
            print(f"  FAIL  aplay on raw WAV failed:")
            for line in err.splitlines()[-5:]:
                print(f"        {line}")
            return False
        print(f"  PASS  raw WAV played (you should have heard 'Testing MedPal audio')")
    except Exception as e:
        print(f"  FAIL  aplay error: {e}")
        return False
    return True


# ------------------------------------------------------------
# Stage 4 -- end-to-end say()
# ------------------------------------------------------------
def stage_4_say(s):
    section("4. SpeechAnnouncer.say (audible)")
    if not s.enabled:
        print("  SKIP  no engine")
        return False
    print("  >>> LISTEN: 'Testing one two three'")
    s.say("Testing one two three")
    time.sleep(3.5)
    print("  Did you hear it?")
    return True


# ------------------------------------------------------------
# Stage 5 -- interrupt
# ------------------------------------------------------------
def stage_5_interrupt(s):
    section("5. Interrupt behaviour (audible)")
    if not s.enabled:
        print("  SKIP  no engine")
        return False
    print("  >>> LISTEN: long sentence, will CUT OFF at 1.2 s")
    s.say("This is a very long test message that we will interrupt "
          "after one point two seconds. If you can hear the entire "
          "sentence, the interrupt did not work. If it cuts off "
          "partway through, the interrupt is working correctly.")
    time.sleep(1.2)
    print("  >>> interrupt() called now")
    s.interrupt()
    time.sleep(1.5)
    print("  PASS  interrupt sent (you should hear silence)")
    return True


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------
def main():
    print("=" * 55)
    print("  MedPal audio diagnostic")
    print(f"  AUDIO_DEVICE = {AUDIO_DEVICE!r}")
    print("=" * 55)

    results = []
    results.append(("1a configured device", stage_1a_configured_device()))
    results.append(("1b default device",    stage_1b_default_device()))

    s, ok = stage_2_tts_init()
    results.append(("2 engine selection", ok))

    if ok:
        results.append(("3 TTS generates WAV", stage_3_generate_wav(s)))
        results.append(("4 say() audible",     stage_4_say(s)))
        results.append(("5 interrupt audible", stage_5_interrupt(s)))

    if s is not None:
        try: s.stop()
        except Exception: pass

    section("Summary")
    for name, ok in results:
        mark = "PASS" if ok else "FAIL"
        print(f"  [{mark}] {name}")

    fails = [n for n, ok in results if not ok]
    print()
    if not fails:
        print("  Audio pipeline healthy. If the tracker was silent, check:")
        print("    - it was NOT run with the test's default silent mode")
        print("    - speaker/headphones are plugged in and volume > 0")
        return 0

    print(f"  {len(fails)} stage(s) failed.")
    if "1a configured device" in fails and "1b default device" not in fails:
        print("  ACTION: set  AUDIO_DEVICE = None  in alert_system.py")
    elif "1a configured device" in fails and "1b default device" in fails:
        print("  ACTION: audio hardware issue -- no ALSA device can play.")
        print("          Check `aplay -L`, `alsamixer`, speaker, USB dongle.")
    elif "2 engine selection" in fails:
        print("  ACTION: no TTS engine. Check piper / espeak-ng installs.")
    elif "3 TTS generates WAV" in fails:
        print("  ACTION: TTS ran but produced no WAV -- model file missing")
        print("          or piper config phoneme_type mismatch.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
