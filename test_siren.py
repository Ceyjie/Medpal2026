#!/usr/bin/env python3
"""
test_siren.py -- isolated test for follow-mode siren speaker + blue light.

Tests:
  1. Light: relay clicks through Pi GPIO (default pin 17, active-low).
  2. Speaker: siren_normalised.wav loops through the USB DAC.
  3. Both: on together, off together.
  4. Preemption: siren pauses when TTS speaks, resumes after.

No tracker, no camera, no MPU, no ESP32 required.

Usage:
    python3 test_siren.py                     # full test (~15 s)
    python3 test_siren.py --active-high       # if relay is active-high
    python3 test_siren.py --pin 27            # different GPIO pin
    python3 test_siren.py --skip-tts          # don't touch SpeechAnnouncer
"""

import argparse
import os
import time
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def section(name):
    print()
    print("=" * 60)
    print(f"  {name}")
    print("=" * 60)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pin", type=int, default=17,
                   help="BCM GPIO pin (default 17 = physical pin 11)")
    p.add_argument("--active-high", action="store_true",
                   help="relay is active-high (default: active-low)")
    p.add_argument("--audio-device", default="plughw:CARD=Device,DEV=0")
    p.add_argument("--skip-tts", action="store_true",
                   help="skip the TTS preemption test")
    args = p.parse_args()

    print("=" * 60)
    print("  MedPal siren + light test")
    print("=" * 60)
    print(f"  GPIO pin:      {args.pin}")
    print(f"  Active-high:   {args.active_high}")
    print(f"  Audio device:  {args.audio_device}")

    # ---- 1. Light ----
    section("1. LIGHT (relay on GPIO)")
    try:
        from gpio_siren import GPIOSiren
    except ImportError as e:
        print(f"  FAIL  cannot import gpio_siren: {e}")
        return 1

    light = GPIOSiren(pin=args.pin, active_high=args.active_high)
    if not light.is_available():
        print("  FAIL  GPIOSiren unavailable")
        print("        Try: pip install lgpio gpiozero (inside venv)")
        print("        Or:  apt install -y raspi-utils gpiod")
        return 1

    print("  >>> WATCH: the blue light / relay")
    for i in range(3):
        print(f"      cycle {i+1}/3  ON", flush=True)
        light.on()
        time.sleep(1.2)
        print(f"      cycle {i+1}/3  OFF", flush=True)
        light.off()
        time.sleep(0.6)

    ans = input("  Did the light turn ON and OFF 3 times? [y/N] ").strip().lower()
    if ans != "y":
        print("  FAIL  light did not respond")
        print(f"        Try --active-high if you haven't already")
        print(f"        Or --pin <other> if GPIO {args.pin} is wrong")
        light.cleanup()
        return 1
    print("  PASS  light works")

    # ---- 2. Speaker ----
    section("2. SPEAKER (looping siren WAV)")
    try:
        from siren_audio import SirenAudio
    except ImportError as e:
        print(f"  FAIL  cannot import siren_audio: {e}")
        light.cleanup()
        return 1

    source = os.path.join(HERE, "siren_source.wav")
    normalised = os.path.join(HERE, "siren_normalised.wav")

    siren = SirenAudio(
        wav_path=normalised,
        device=args.audio_device,
        source_wav=source if os.path.exists(source) else None,
    )

    print("  >>> LISTEN: siren for ~6 seconds")
    siren.start()
    time.sleep(6.0)
    siren.stop()

    ans = input("  Did you hear the siren loop? [y/N] ").strip().lower()
    if ans != "y":
        print("  FAIL  speaker did not play")
        print(f"        Test aplay directly:")
        print(f"          aplay -D {args.audio_device} {normalised}")
        siren.cleanup()
        light.cleanup()
        return 1
    print("  PASS  speaker works")

    # ---- 3. Both together ----
    section("3. BOTH together (mimics follow-mode ON)")
    print("  >>> WATCH + LISTEN: light on, siren looping for 5 s")
    light.on()
    siren.start()
    time.sleep(5.0)
    siren.stop()
    light.off()
    print("  >>> Both should now be OFF")
    time.sleep(1.0)

    ans = input("  Did both go ON, then both go OFF? [y/N] ").strip().lower()
    if ans != "y":
        print("  FAIL  combined test did not work")
        siren.cleanup()
        light.cleanup()
        return 1
    print("  PASS  combined works")

    # ---- 4. Preemption (optional) ----
    if not args.skip_tts:
        section("4. Preemption (TTS overrides siren)")
        try:
            from alert_system import MedPalAlertSystem, AUDIO_DEVICE
        except ImportError as e:
            print(f"  SKIP  cannot import alert_system: {e}")
        else:
            alerts = MedPalAlertSystem(mpu_address=0x99)   # non-existent
            if alerts.speech is None:
                print("  SKIP  no SpeechAnnouncer")
            else:
                # Install the same callback the tracker uses
                state = {"speaker_on": False}
                def stop_siren_for_tts():
                    if siren.is_running():
                        siren.stop()
                        state["speaker_on"] = False
                alerts.speech.on_before_speak = stop_siren_for_tts

                print("  Starting siren...")
                siren.start()
                time.sleep(1.5)
                print("  >>> LISTEN: siren should cut off, then TTS voice")
                alerts.speech.say(
                    "Testing preemption. "
                    "The siren should have stopped before this message.",
                    blocking=True)
                time.sleep(3.5)

                still_playing = siren.is_running()
                if still_playing:
                    print("  FAIL  siren did not stop for TTS")
                else:
                    print("  PASS  siren preempted by TTS")
                try: alerts.speech.stop()
                except Exception: pass

    # ---- Cleanup ----
    section("Cleanup")
    siren.cleanup()
    light.cleanup()
    print("  done.")
    print()
    print("=" * 60)
    print("  ALL TESTS PASSED")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n\ninterrupted by user")
        try:
            from gpio_siren import GPIOSiren
            GPIOSiren().cleanup()
        except Exception: pass
        sys.exit(130)
    except Exception as e:
        print(f"\nFATAL: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
