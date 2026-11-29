#!/usr/bin/env python3
"""
siren_audio.py -- looping siren sound for MedPal follow mode.

Two modes:
  1. source_wav provided and exists -> normalise it to mono/22050Hz/16-bit
     into wav_path (via sox) on first use, then loop wav_path. Persists
     across reboots because wav_path lives in the project directory.
  2. no source_wav (or missing) -> generate a wail tone at wav_path.

TTS preempts the siren because plughw: is exclusive.
"""

import os
import math
import wave
import shutil
import threading
import subprocess

try:
    import numpy as np
    NP_AVAILABLE = True
except ImportError:
    NP_AVAILABLE = False


def generate_siren_wav(path, duration_s=2.0, sample_rate=22050,
                       lo_hz=600, hi_hz=1500, amplitude=0.35):
    """Write a looping 'wail' WAV. Returns True on success."""
    if not NP_AVAILABLE:
        print("[siren] numpy not available -- cannot generate WAV")
        return False

    n = int(sample_rate * duration_s)
    t = np.arange(n, dtype=np.float64) / sample_rate

    mid = (lo_hz + hi_hz) / 2.0
    half = (hi_hz - lo_hz) / 2.0
    inst_freq = mid + half * np.cos(2.0 * math.pi * t / duration_s - math.pi)

    phase = 2.0 * math.pi * np.cumsum(inst_freq) / sample_rate
    signal = np.sin(phase) * amplitude

    fade = max(1, int(0.05 * sample_rate))
    fade_curve = np.linspace(0.0, 1.0, fade)
    signal[:fade] *= fade_curve
    signal[-fade:] *= fade_curve[::-1]

    pcm = (signal * 32767.0).clip(-32768, 32767).astype(np.int16)

    try:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with wave.open(path, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(sample_rate)
            w.writeframes(pcm.tobytes())
        return True
    except Exception as e:
        print(f"[siren] WAV write failed: {e}")
        return False


class SirenAudio:
    """
    Looping siren through aplay. Thread-based, non-blocking.

    source_wav, if set and exists, is normalised into wav_path on the
    first start() call (sox -> mono/22050Hz/16-bit, peak -3 dB).
    Otherwise a generated tone is written to wav_path.
    """

    def __init__(self, wav_path, device, source_wav=None, gain_db=0):
        self.wav_path = wav_path
        self.source_wav = source_wav
        self.device = device
        self.gain_db = gain_db

        self._proc = None
        self._thread = None
        self._running = False
        self._lock = threading.Lock()
        self._aplay_warned = False
        self._aplay_failures = 0
        self._first_spawn_logged = False

    def _ensure_wav(self):
        # Preferred: user-supplied siren source
        if self.source_wav and os.path.exists(self.source_wav):
            if self._normalise_source():
                return True
        # Already-generated file
        if os.path.exists(self.wav_path) and os.path.getsize(self.wav_path) > 1000:
            return True
        # Generate a tone
        return generate_siren_wav(self.wav_path)

    def _normalise_source(self):
        try:
            # Skip if normalised output is newer than source and non-empty
            if (os.path.exists(self.wav_path)
                    and os.path.getsize(self.wav_path) > 1000
                    and os.path.getmtime(self.wav_path)
                        >= os.path.getmtime(self.source_wav)):
                return True

            if shutil.which("sox"):
                r = subprocess.run(
                    ["sox", self.source_wav, self.wav_path,
                     "channels", "1", "rate", "22050", "norm", "-3"],
                    capture_output=True, timeout=30,
                )
                if r.returncode == 0 and os.path.getsize(self.wav_path) > 1000:
                    print(f"[siren] normalised "
                          f"'{os.path.basename(self.source_wav)}' -> "
                          f"'{self.wav_path}'")
                    return True
                err = r.stderr.decode("utf-8", errors="replace")[:200]
                print(f"[siren] sox failed: {err}")

            # Fallback: copy directly (aplay handles many WAV formats)
            shutil.copy(self.source_wav, self.wav_path)
            print(f"[siren] copied '{os.path.basename(self.source_wav)}' -> "
                  f"'{self.wav_path}' (no sox)")
            return True
        except Exception as e:
            print(f"[siren] normalise source failed: {e}")
            return False

    def _aplay_cmd(self):
        cmd = ["aplay", "-q"]
        if self.device:
            cmd += ["-D", self.device]
        cmd.append(self.wav_path)
        return cmd

    def _loop(self):
        cmd = self._aplay_cmd()
        while True:
            with self._lock:
                if not self._running:
                    return
            try:
                proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                )
            except Exception as e:
                print(f"[siren] aplay spawn failed: {e}")
                print(f"[siren]   cmd: {' '.join(cmd)}")
                with self._lock:
                    self._running = False
                return

            if not self._first_spawn_logged:
                print(f"[siren] launching: {' '.join(cmd)}")
                self._first_spawn_logged = True

            with self._lock:
                self._proc = proc
                stop_now = not self._running

            if stop_now:
                try: proc.kill()
                except Exception: pass
                try: proc.communicate(timeout=1)
                except Exception: pass
                with self._lock:
                    self._proc = None
                return

            try:
                _, err = proc.communicate()
            except Exception:
                try: proc.kill()
                except Exception: pass
                _, err = b''

            rc = proc.returncode
            with self._lock:
                if self._proc is proc:
                    self._proc = None

            if rc < 0:
                return  # killed by stop() or SIGINT

            if rc == 0:
                self._aplay_failures = 0
                continue

            # rc > 0: aplay reported an error
            msg = (err or b'').decode('utf-8', errors='replace').strip()[:400]
            self._aplay_failures += 1
            if not self._aplay_warned:
                print(f"[siren] aplay exit {rc}: {msg}")
                print(f"[siren]   cmd: {' '.join(cmd)}")
                self._aplay_warned = True
            if self._aplay_failures >= 5:
                print("[siren] aplay keeps failing -- disabling siren audio")
                with self._lock:
                    self._running = False
                return
            time.sleep(0.5)

    def start(self):
        if not self._ensure_wav():
            return
        with self._lock:
            if self._running:
                return
            self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        with self._lock:
            was_running = self._running
            self._running = False
            proc = self._proc
            self._proc = None
        if proc is not None:
            try: proc.kill()
            except Exception: pass
            # Wait for the OS to actually release the ALSA device
            # before returning. Otherwise a follow-up aplay (from
            # TTS) hits 'Device or resource busy'.
            try:
                proc.wait(timeout=1.0)
            except Exception:
                pass
        if was_running:
            print("[siren] sound OFF")

    def is_running(self):
        with self._lock:
            return self._running

    def cleanup(self):
        self.stop()
        t = self._thread
        if t is not None:
            try: t.join(timeout=1.0)
            except Exception: pass
            self._thread = None
