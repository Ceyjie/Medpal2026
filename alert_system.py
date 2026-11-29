#!/usr/bin/env python3
"""
alert_system.py -- Anti-theft lift detection + offline TTS for MedPal.

Behaviour:
  - Anti-theft is SINGLE-LEVEL: one warning per lift event.
  - check_lift() accepts suppress= from the caller; when True, detection
    is paused for that frame (MainCode3 sets it while following).
  - check_lift() also accepts motors_active= for wheel-bump gating.
  - The warning is never interrupted by a theft-end event, so a brief
    lift still plays the full warning.
  - announce_boot() is available but not called by MainCode3.
"""

import os
import time
import math
import json
import shutil
import threading
import subprocess

try:
    from mpu6050 import mpu6050
    MPU_AVAILABLE = True
except ImportError:
    MPU_AVAILABLE = False
    print("[alerts] mpu6050 not installed -- lift detection disabled")


# ============================================================
# Configuration
# ============================================================
AUDIO_DEVICE = "plughw:CARD=Device,DEV=0"
AUDIO_GAIN_DB = 9

PIPER_PLUS_EXE = "/home/medpal/2026medpal/piper_plus_env/bin/piper-plus"

LIFT_THRESHOLD_G     = float(os.environ.get(
    "MEDPAL_LIFT_THRESHOLD_G", "0.50"))
LIFT_CONFIRM_SEC     = float(os.environ.get(
    "MEDPAL_LIFT_CONFIRM_SEC", "0.40"))
LIFT_COOLDOWN_SEC    = 10.0

THEFT_LEVEL_2_AFTER  = 10.0
THEFT_LEVEL_3_AFTER  = 25.0
THEFT_LEVEL_3_REPEAT = 15.0

G_MS2 = 9.81

BOOT_MARKER_PATH = "/run/medpal_boot_greeting_shown"


# ============================================================
# LiftDetector
# ============================================================
class LiftDetector:
    def __init__(self, address=0x68):
        if not MPU_AVAILABLE:
            raise RuntimeError("mpu6050 module not installed")
        self.sensor = mpu6050(address)
        self.lifted = False
        self._lift_start_time = None
        self._last_alert_time = 0.0
        self._lock = threading.Lock()
        try:
            self.sensor.get_accel_data()
            print(f"[LiftDetector] MPU-6050 ready at 0x{address:02X}")
        except Exception as e:
            raise RuntimeError(f"MPU-6050 not responding: {e}")

    def update(self):
        try:
            a = self.sensor.get_accel_data()
        except Exception:
            return False
        a_total = math.sqrt(a['x']**2 + a['y']**2 + a['z']**2)
        deviation = abs(a_total - G_MS2) / G_MS2
        now = time.time()
        with self._lock:
            if deviation > (LIFT_THRESHOLD_G * 2.0):
                self._lift_start_time = now
                if not self.lifted and (now - self._last_alert_time) > LIFT_COOLDOWN_SEC:
                    self.lifted = True
                    self._last_alert_time = now
                    return True
                return False
            if deviation > LIFT_THRESHOLD_G:
                if self._lift_start_time is None:
                    self._lift_start_time = now
                elif (now - self._lift_start_time) > LIFT_CONFIRM_SEC:
                    if not self.lifted and (now - self._last_alert_time) > LIFT_COOLDOWN_SEC:
                        self.lifted = True
                        self._last_alert_time = now
                        return True
            else:
                self._lift_start_time = None
                self.lifted = False
        return False


# ============================================================
# SpeechAnnouncer
# ============================================================
class SpeechAnnouncer:
    SEARCH_PATHS = [
        "en_US-hfc_female-medium.onnx",
        "en_US-lessac-medium.onnx",
        "en_US-amy-medium.onnx",
        os.path.expanduser("~/.local/share/piper/voices/en_US-lessac-medium.onnx"),
        os.path.expanduser("~/.local/share/piper/en_US-lessac-medium.onnx"),
        os.path.expanduser("~/.cache/piper/en_US-lessac-medium.onnx"),
        os.path.expanduser("~/2026medpal/en_US-lessac-medium.onnx"),
        "/usr/share/piper/en_US-lessac-medium.onnx",
    ]

    def __init__(self, model_path=None,
                 audio_device=AUDIO_DEVICE,
                 gain_db=AUDIO_GAIN_DB,
                 on_before_speak=None):
        self.audio_device = audio_device
        self.gain_db = gain_db
        self._warned_playback = False
        self._warned_timeout = False
        self.on_before_speak = on_before_speak
        self._speaking = False

        self.piper_plus_ok = (os.path.exists(PIPER_PLUS_EXE)
                              and os.access(PIPER_PLUS_EXE, os.X_OK))
        self.piper_ok = self._check_piper_module()
        self.espeak_ok = shutil.which("espeak-ng") is not None

        self.model_path, self.model_engine = self._find_model_and_engine(model_path)

        self.engine = None
        if self.model_path and self.model_engine:
            if self.model_engine == "piper-plus" and self.piper_plus_ok:
                self.engine = "piper-plus"
                print(f"[TTS] engine: piper-plus  model: {os.path.basename(self.model_path)}")
            elif self.model_engine == "piper" and self.piper_ok:
                self.engine = "piper"
                print(f"[TTS] engine: piper-tts  model: {os.path.basename(self.model_path)}")
            elif self.espeak_ok:
                self.engine = "espeak"
                print(f"[TTS] engine: espeak-ng  (model {os.path.basename(self.model_path)} "
                      f"needs {self.model_engine}, unavailable)")
        elif self.espeak_ok:
            self.engine = "espeak"
            print("[TTS] engine: espeak-ng  (no compatible piper model found)")
        else:
            print("[TTS] disabled -- no TTS engine available")

        self.enabled = self.engine is not None

        self.sox_available = shutil.which("sox") is not None
        if self.enabled and not self.sox_available:
            print(f"[TTS] sox not installed -- no {gain_db:+} dB boost")

        self._lock = threading.Lock()
        self._queue = []
        self._running = True

        self._current_proc = None
        self._interrupt_counter = 0

        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    @staticmethod
    def _check_piper_module():
        try:
            import piper  # noqa: F401
            return True
        except ImportError:
            return False

    def _find_model_and_engine(self, explicit):
        candidates = []
        if explicit:
            candidates.append(explicit)
        for p in self.SEARCH_PATHS:
            if p and os.path.exists(p):
                candidates.append(p)
            full = os.path.join("/home/medpal/2026medpal", p)
            if os.path.exists(full) and full not in candidates:
                candidates.append(full)

        for path in candidates:
            engine = self._detect_engine(path)
            if engine:
                return path, engine
        return None, None

    def _detect_engine(self, model_path):
        cfg_path = model_path + ".json"
        phoneme_type = "espeak"

        if os.path.exists(cfg_path):
            try:
                with open(cfg_path) as f:
                    cfg = json.load(f)
                phoneme_type = cfg.get("phoneme_type", "espeak")
            except Exception:
                pass

        if phoneme_type == "multilingual":
            return "piper-plus" if self.piper_plus_ok else None
        else:
            return "piper" if self.piper_ok else None

    def say(self, text, blocking=False):
        if not self.enabled:
            return
        with self._lock:
            self._queue.append((text, blocking))
        if blocking:
            deadline = time.time() + 10.0
            while time.time() < deadline:
                with self._lock:
                    still_queued = any(t == text for t, _ in self._queue)
                if not still_queued:
                    break
                time.sleep(0.05)

    def interrupt(self):
        with self._lock:
            self._queue.clear()
        self._interrupt_counter += 1
        proc = self._current_proc
        if proc is not None:
            try:
                proc.kill()
            except Exception:
                pass

    def stop(self):
        self._running = False
        try:
            self._thread.join(timeout=2.0)
        except Exception:
            pass

    def _worker(self):
        while self._running:
            item = None
            with self._lock:
                if self._queue:
                    item = self._queue.pop(0)
            if item is None:
                time.sleep(0.05)
                continue
            text, _ = item
            self._speaking = True
            try:
                if self.on_before_speak is not None:
                    try:
                        self.on_before_speak()
                    except Exception:
                        pass
                if self.engine == "piper-plus":
                    self._speak_piper_plus(text)
                elif self.engine == "piper":
                    self._speak_piper_std(text)
                elif self.engine == "espeak":
                    self._speak_espeak(text)
            except subprocess.TimeoutExpired:
                if not self._warned_timeout:
                    print(f"[TTS] timeout on: '{text[:40]}'")
                    self._warned_timeout = True
            except Exception as e:
                if not self._warned_playback:
                    print(f"[TTS] speak failed: {e}")
                    self._warned_playback = True
            finally:
                self._speaking = False

    def _run_interruptible(self, cmd, input_data=None, timeout=15):
        my_gen = self._interrupt_counter
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE if input_data is not None else None,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        self._current_proc = proc
        if self._interrupt_counter != my_gen:
            try: proc.kill()
            except Exception: pass
        try:
            out, err = proc.communicate(input=input_data, timeout=timeout)
        except subprocess.TimeoutExpired:
            try: proc.kill()
            except Exception: pass
            try:
                out, err = proc.communicate(timeout=1)
            except Exception:
                out, err = b'', b''
        finally:
            self._current_proc = None
        interrupted = (self._interrupt_counter != my_gen)
        return proc.returncode, out or b'', err or b'', interrupted

    def _speak_piper_plus(self, text):
        raw_wav = "/tmp/medpal_tts_raw.wav"
        boost_wav = "/tmp/medpal_tts.wav"

        rc, _, err, interrupted = self._run_interruptible(
            [PIPER_PLUS_EXE, "-m", self.model_path, "-f", raw_wav],
            input_data=text.encode("utf-8"), timeout=15,
        )
        if interrupted:
            return
        if rc != 0:
            err_str = err.decode("utf-8", errors="replace")[:400]
            print(f"[TTS] piper-plus exit {rc}: {err_str}")
            raise subprocess.CalledProcessError(rc, PIPER_PLUS_EXE)

        play_wav = self._apply_gain(raw_wav, boost_wav)
        self._play(play_wav)

    def _speak_piper_std(self, text):
        raw_wav = "/tmp/medpal_tts_raw.wav"
        boost_wav = "/tmp/medpal_tts.wav"

        rc, _, err, interrupted = self._run_interruptible(
            ["python3", "-m", "piper", "-m", self.model_path, "-f", raw_wav],
            input_data=text.encode("utf-8"), timeout=15,
        )
        if interrupted:
            return
        if rc != 0:
            err_str = err.decode("utf-8", errors="replace")[:400]
            print(f"[TTS] piper exit {rc}: {err_str}")
            raise subprocess.CalledProcessError(rc, "piper")

        play_wav = self._apply_gain(raw_wav, boost_wav)
        self._play(play_wav)

    def _speak_espeak(self, text):
        rc, _, _, interrupted = self._run_interruptible(
            ["espeak-ng", "-s", "155", "-v", "en", text],
            input_data=None, timeout=10,
        )
        if interrupted:
            return
        if rc != 0:
            raise subprocess.CalledProcessError(rc, "espeak-ng")

    def _apply_gain(self, in_wav, out_wav):
        if not self.sox_available or self.gain_db == 0:
            return in_wav
        try:
            subprocess.run(
                ["sox", in_wav, out_wav, "gain", f"+{self.gain_db}"],
                check=True, capture_output=True, timeout=10,
            )
            return out_wav
        except (FileNotFoundError, subprocess.CalledProcessError):
            return in_wav

    def _play(self, wav_path):
        cmd = ["aplay", "-q"]
        if self.audio_device:
            cmd += ["-D", self.audio_device]
        cmd.append(wav_path)
        rc, _, _, interrupted = self._run_interruptible(
            cmd, input_data=None, timeout=15,
        )
        if interrupted:
            return
        if rc != 0:
            raise subprocess.CalledProcessError(rc, "aplay")


# ============================================================
# MedPalAlertSystem
# ============================================================
class MedPalAlertSystem:
    THEFT_LEVEL_3_MAX_REPEATS = 3

    def __init__(self, voice_model=None, mpu_address=0x68):
        self._person_name = None
        self._theft_start_time = None
        self._theft_levels_fired = 0
        self._theft_active = False

        try:
            self.speech = SpeechAnnouncer(model_path=voice_model)
        except Exception as e:
            print(f"[alerts] speech init failed: {e}")
            self.speech = None

        try:
            self.lift = LiftDetector(address=mpu_address)
        except Exception as e:
            print(f"[alerts] lift detector init failed: {e}")
            self.lift = None

    def set_person_name(self, name):
        if name:
            self._person_name = str(name)

    def _say(self, text):
        if self.speech is not None:
            self.speech.say(text)

    def _interrupt_speech(self):
        if self.speech is not None:
            try:
                self.speech.interrupt()
            except Exception:
                pass

    def announce_boot(self):
        """Once-per-boot greeting. Not called by MainCode3."""
        if os.environ.get("MEDPAL_FORCE_GREETING") == "1":
            self._say("MedPal system online. Ready to assist.")
            return
        if os.path.exists(BOOT_MARKER_PATH):
            return
        self._say("MedPal system online. Ready to assist.")
        try:
            with open(BOOT_MARKER_PATH, "w") as f:
                f.write(str(int(time.time())))
        except Exception:
            pass

    def announce_shutdown(self):
        self._say("MedPal shutting down. Goodbye.")

    def announce_low_voltage(self):
        self._say("Warning. Battery voltage is low. Please charge.")

    def announce_person(self):
        if self._person_name:
            self._say(f"I am following {self._person_name}.")
        else:
            self._say("I am following the registered person.")

    def announce_recognition(self, name):
        if not name:
            return
        self._say(f"Hello, {name}!")

    def announce_training_start(self):
        self._say("System training data.")

    def announce_training_complete(self):
        self._say("System train complete.")

    def announce_standby(self):
        self._say("MedPal standing by.")

    def announce_target_switch(self, new_name):
        self.set_person_name(new_name)
        if new_name:
            self._say(f"Now following {new_name}.")

    def announce_anti_theft_level_1(self):
        name = self._person_name or "my registered user"
        self._say(
            "Excuse me. This is MedPal, an assistive medical device. "
            "I have detected that I am being lifted off the ground. "
            "Please place me back down carefully. "
            f"I am following {name}. This is being logged and recorded."
        )

    def announce_anti_theft_level_2(self):
        self._say("Warning. MedPal is still being lifted. "
                  "Put me down immediately.")

    def announce_anti_theft_level_3(self):
        self._say("Emergency! Help! I am being stolen!")

    def announce_anti_theft(self):
        self.announce_anti_theft_level_1()

    def check_lift(self, motors_active=False, suppress=False):
        """
        motors_active=True: wheel bumps look like lift jolts -> skip.
        suppress=True:      full suppression (following) -> skip.
        Once theft is active, detection still runs so put-down clears it.
        """
        if self.lift is None:
            return False
        now = time.time()

        if (motors_active or suppress) and not self._theft_active:
            self.lift._lift_start_time = None
            self.lift.lifted = False
            return False

        if self.lift.update():
            if not self._theft_active:
                self._theft_active = True
                self._theft_start_time = now
                self._theft_levels_fired = 1
                print("[alerts] anti-theft level 1 fired")
                self.announce_anti_theft_level_1()
                return True
            return False

        if self._theft_active:
            if not getattr(self.lift, "lifted", False):
                if (now - self._theft_start_time) > 2.0:
                    print("[alerts] theft event ended")
                    self._theft_active = False
                    self._theft_start_time = None
                    self._theft_levels_fired = 0
                    return False
        return False

    def _fire_next_theft_level(self):
        if self._theft_levels_fired < 1:
            self._theft_levels_fired = 1
            print("[alerts] anti-theft level 1 fired")
            self.announce_anti_theft_level_1()


# ============================================================
# Self-test
# ============================================================
if __name__ == "__main__":
    print("=" * 55)
    print("MedPal alert system self-test")
    print("=" * 55)

    alerts = MedPalAlertSystem()

    print("\n-- person name --")
    alerts.set_person_name("Carl")
    alerts.announce_person()
    time.sleep(4)

    print("\n-- single-level anti-theft lift test --")
    print("   lift the MPU for 1-2 s; the level-1 warning plays.")
    print("   Wait 10s between lifts for the cooldown.")
    t0 = time.time()
    detected = False
    while time.time() - t0 < 20:
        alerts.check_lift()
        if alerts._theft_active and not detected:
            print("   >>> LIFT DETECTED -- level 1 fired <<<")
            detected = True
        if detected and not alerts._theft_active:
            print(f"   >>> LIFT ENDED at t={time.time() - t0:.1f}s <<<")
            break
        time.sleep(0.05)
    if not detected:
        print("   (no lift detected)")

    print("\n-- shutdown --")
    alerts.announce_shutdown()
    time.sleep(4)

    if alerts.speech is not None:
        alerts.speech.stop()
    print("\nDone.")
