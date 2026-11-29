#!/usr/bin/env python3
"""gpio_siren.py -- Pi 5 GPIO relay driver using pinctrl (no Python GPIO deps)."""
import shutil, subprocess, threading

class GPIOSiren:
    def __init__(self, pin=17, active_high=True):
        self.pin = pin
        self.active_high = active_high
        self._available = False
        self._state = False
        self._lock = threading.Lock()

        if not shutil.which("pinctrl"):
            print("[gpio_siren] pinctrl not found -- sudo apt install raspi-utils")
            return

        self._drive(self._off_level())
        self._available = True
        d = "HIGH" if active_high else "LOW"
        print(f"[gpio_siren] ready on GPIO {pin} (pinctrl, on() -> {d})")

    def _on_level(self):  return "dh" if self.active_high else "dl"
    def _off_level(self): return "dl" if self.active_high else "dh"

    def _drive(self, level):
        try:
            subprocess.run(["pinctrl", "set", str(self.pin), "op", level],
                           capture_output=True, timeout=2)
        except Exception as e:
            print(f"[gpio_siren] pinctrl failed: {e}")

    def is_available(self): return self._available
    def is_on(self):
        with self._lock: return self._state
    def on(self):
        if not self._available: return
        with self._lock:
            if self._state: return
            self._drive(self._on_level()); self._state = True
    def off(self):
        if not self._available: return
        with self._lock:
            if not self._state: return
            self._drive(self._off_level()); self._state = False
    def cleanup(self): self.off()
