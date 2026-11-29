#!/usr/bin/env python3
"""
power_button_shutdown.py -- GPIO push button -> play shutdown, then poweroff.

Button wired between BUTTON_PIN and GND, with internal pull-up enabled.
Polls pinctrl at 20 Hz, detects HIGH->LOW (press), requires the pin to
stay LOW for HOLD_TIME_S (debounce), then:

  1. Stops the follow-mode siren (pkill aplay + drive relay off)
  2. Plays the MedPal shutdown TTS announcement
  3. Waits SHUTDOWN_TTS_WAIT_S for it to finish
  4. Drives siren relay off one last time
  5. Calls `systemctl poweroff --no-block`

No gpiozero, no lgpio, no evdev -- only subprocess calls to `pinctrl`.
Works in any Python venv on Pi 5.
"""

import argparse
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from alert_system import MedPalAlertSystem

# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------
BUTTON_PIN            = 27      # BCM GPIO 27 = physical pin 13
SIREN_PIN             = 17      # relay pin from MainCode3.py --siren-pin
POLL_INTERVAL_S       = 0.05    # 20 Hz
HOLD_TIME_S           = 0.30    # button must stay LOW this long
SHUTDOWN_TTS_WAIT_S   = 5.0     # time for "Goodbye" line to play
DEBOUNCE_AFTER_S      = 3.0     # ignore re-triggers within this window


def log(msg):
    print(f"[power_button] {msg}", flush=True)


# ------------------------------------------------------------
# pinctrl helpers
# ------------------------------------------------------------
def setup_button_pin(pin):
    """Configure pin as input with pull-up. Silent on success."""
    try:
        r = subprocess.run(
            ["pinctrl", "set", str(pin), "ip", "pu"],
            capture_output=True, timeout=3, text=True,
        )
        if r.returncode == 0:
            log(f"GPIO {pin} configured: input, pull-up")
            return True
        log(f"pinctrl set failed: {r.stderr.strip()}")
    except Exception as e:
        log(f"pinctrl set error: {e}")
    return False


def read_pin_level(pin):
    """
    Return 1 (HIGH), 0 (LOW), or None on error.
    pinctrl get output looks like:
        27: ip    pu | hi // GPIO27 = input
    """
    try:
        r = subprocess.run(
            ["pinctrl", "get", str(pin)],
            capture_output=True, timeout=2, text=True,
        )
        if r.returncode != 0:
            return None
        parts = r.stdout.split("|")
        if len(parts) >= 2:
            tokens = parts[1].strip().split()
            if tokens:
                tok = tokens[0].lower()
                if tok == "hi":
                    return 1
                if tok == "lo":
                    return 0
    except Exception:
        pass
    return None


def drive_siren_off():
    """Drive the siren relay pin HIGH (active-low = off)."""
    try:
        subprocess.run(
            ["pinctrl", "set", str(SIREN_PIN), "op", "dh"],
            capture_output=True, timeout=2,
        )
    except Exception:
        pass


def stop_siren():
    """Kill any looping aplay and drive the relay off."""
    try:
        subprocess.run(["pkill", "-9", "aplay"],
                       capture_output=True, timeout=2)
    except Exception:
        pass
    drive_siren_off()


# ------------------------------------------------------------
# Shutdown sequence
# ------------------------------------------------------------
def do_shutdown(alerts):
    log("POWER BUTTON pressed -- shutting down")

    # Stop siren first so the shutdown voice has the audio device to itself
    stop_siren()

    # Play the "MedPal shutting down" announcement
    if alerts is not None:
        try:
            alerts.announce_shutdown()
        except Exception as e:
            log(f"WARN announce_shutdown failed: {e}")
        time.sleep(SHUTDOWN_TTS_WAIT_S)
        if alerts.speech is not None:
            try:
                alerts.speech.stop()
            except Exception:
                pass

    # Final safety: drive relay off as late as possible before poweroff
    drive_siren_off()

    log("calling systemctl poweroff")
    subprocess.Popen(
        ["systemctl", "poweroff", "--no-block"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    # Give systemd a moment to begin shutdown, then exit
    time.sleep(2.0)
    sys.exit(0)


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------
def main():
    global BUTTON_PIN, SIREN_PIN

    p = argparse.ArgumentParser()
    p.add_argument("--pin", type=int, default=BUTTON_PIN,
                   help=f"BCM GPIO pin for the button (default {BUTTON_PIN})")
    p.add_argument("--siren-pin", type=int, default=SIREN_PIN,
                   help=f"BCM GPIO pin of the siren relay (default {SIREN_PIN})")
    args = p.parse_args()

    BUTTON_PIN = args.pin
    SIREN_PIN = args.siren_pin

    log(f"starting (button=GPIO{BUTTON_PIN}, siren=GPIO{SIREN_PIN})")

    if not setup_button_pin(BUTTON_PIN):
        log("FATAL: could not configure button pin")
        sys.exit(1)

    initial = read_pin_level(BUTTON_PIN)
    if initial is None:
        log("FATAL: cannot read pin -- pinctrl get failing")
        sys.exit(1)
    if initial != 1:
        log(f"WARN initial pin level = {initial} (expected 1 with pull-up). "
            f"Is a button stuck closed, or is the pin wired to GND?")

    try:
        alerts = MedPalAlertSystem()
    except Exception as e:
        log(f"WARN MedPalAlertSystem init failed: {e}")
        alerts = None

    pressed_since = None
    last_trigger = 0.0

    log("listening for button press...")
    while True:
        level = read_pin_level(BUTTON_PIN)
        now = time.time()

        if level == 0:
            if pressed_since is None:
                pressed_since = now
            elif (now - pressed_since) >= HOLD_TIME_S:
                if (now - last_trigger) >= DEBOUNCE_AFTER_S:
                    last_trigger = now
                    do_shutdown(alerts)
        else:
            pressed_since = None

        time.sleep(POLL_INTERVAL_S)


if __name__ == "__main__":
    main()
