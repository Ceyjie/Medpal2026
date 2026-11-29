#!/usr/bin/env python3
"""
test_servo.py -- isolated servo test for MedPal.

Talks directly to the ESP32 via SerialMotors (SV:OPEN / SV:CLOSE /
SV:<deg> commands). No tracker, no camera, no depth, no anti-theft.

Sections:
  1. Connection check (PING/PONG)
  2. Open / close cycle (3x)
  3. Angle sweep (0 -> 180 -> 0, 20 deg steps)
  4. Interactive prompt (type 'o' / 'c' / 0-180 / 'q')

Usage:
    python3 test_servo.py              # full test
    python3 test_servo.py --auto       # no y/N prompts, automatic
    python3 test_servo.py --port /dev/ttyUSB0
"""

import argparse
import sys
import time

try:
    from serial_motors import SerialMotors
except ImportError as e:
    print(f"FATAL: cannot import SerialMotors: {e}")
    sys.exit(1)


def section(name):
    print()
    print("=" * 60)
    print(f"  {name}")
    print("=" * 60)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", default=None,
                   help="ESP32 serial port (default: autodetect)")
    p.add_argument("--auto", action="store_true",
                   help="no interactive y/N prompts")
    p.add_argument("--baud", type=int, default=115200)
    args = p.parse_args()

    print("=" * 60)
    print("  MedPal servo test")
    print("=" * 60)
    if args.port:
        print(f"  Port:  {args.port}")
    else:
        print(f"  Port:  autodetect (/dev/ttyUSB* or /dev/ttyACM*)")
    print(f"  Baud:  {args.baud}")
    print(f"  Mode:  {'auto' if args.auto else 'interactive'}")

    # ------------------------------------------------------------
    # 1. Connection
    # ------------------------------------------------------------
    section("1. ESP32 connection")
    motors = SerialMotors(port=args.port, baud=args.baud)
    if not motors.available:
        print("  FAIL  ESP32 not reachable.")
        print("        Common causes:")
        print("          - firmware in boot loop (check dmesg / USB cable)")
        print("          - wrong port (ls /dev/ttyUSB* /dev/ttyACM*)")
        print("          - ESP32 not powered")
        print("        If the ESP32 boots into 'Incorrect MD5 checksum'")
        print("        repeatedly, the firmware needs to be re-flashed.")
        return 1
    print(f"  PASS  ESP32 connected")

    try:
        # ------------------------------------------------------------
        # 2. Open / close cycle
        # ------------------------------------------------------------
        section("2. Open / close cycle")
        print("  >>> WATCH: the servo arm")
        for i in range(3):
            print(f"      cycle {i+1}/3  OPEN")
            motors.servo_open()
            time.sleep(1.2)
            print(f"      cycle {i+1}/3  CLOSE")
            motors.servo_close()
            time.sleep(0.8)

        if not args.auto:
            ans = input("  Did the servo open and close 3 times? [y/N] ").strip().lower()
            if ans != "y":
                print("  FAIL  servo did not respond to OPEN/CLOSE")
                print("        If the ESP32 printed 'OK SV:OPEN' / 'OK SV:CLOSE'")
                print("        but the servo didn't move:")
                print("          - check servo power (usually 5V, not 3.3V)")
                print("          - check signal wire to the ESP32 pin")
                print("          - servo may need external BEC if it stalls under load")
                print("          - try manually sending 'SV:90' from a serial")
                print("            terminal and watching the arm")
                motors.servo_close()
                motors.cleanup()
                return 1
        print("  PASS  open/close works")

        # ------------------------------------------------------------
        # 3. Angle sweep
        # ------------------------------------------------------------
        section("3. Angle sweep (0 -> 180 -> 0)")
        print("  >>> WATCH: the servo arm sweeping smoothly")
        for deg in range(0, 181, 20):
            print(f"      angle = {deg:3d}")
            motors.servo_angle(deg)
            time.sleep(0.35)
        for deg in range(180, -1, -20):
            print(f"      angle = {deg:3d}")
            motors.servo_angle(deg)
            time.sleep(0.35)

        if not args.auto:
            ans = input("  Did the arm sweep smoothly to 180 and back? [y/N] ").strip().lower()
            if ans != "y":
                print("  FAIL  sweep failed")
                print("        If it moved but not smoothly, the servo may be")
                print("        mechanically strained or underpowered.")
                print("        If it didn't move at all, that's the same")
                print("        wiring/power issue as step 2.")
                motors.servo_close()
                motors.cleanup()
                return 1
        print("  PASS  sweep works")

        # ------------------------------------------------------------
        # 4. Interactive
        # ------------------------------------------------------------
        if not args.auto:
            section("4. Interactive control")
            print("  Commands:")
            print("    o       -> servo_open()")
            print("    c       -> servo_close()")
            print("    0..180  -> servo_angle(N)")
            print("    q       -> quit")
            print()
            while True:
                try:
                    cmd = input("  servo> ").strip().lower()
                except (KeyboardInterrupt, EOFError):
                    print()
                    break
                if not cmd:
                    continue
                if cmd == "q":
                    break
                if cmd == "o":
                    motors.servo_open()
                    print("    -> opened")
                elif cmd == "c":
                    motors.servo_close()
                    print("    -> closed")
                else:
                    try:
                        deg = int(cmd)
                    except ValueError:
                        print(f"    ? unknown command: {cmd}")
                        continue
                    if not (0 <= deg <= 180):
                        print(f"    ! angle must be 0-180, got {deg}")
                        continue
                    motors.servo_angle(deg)
                    print(f"    -> angle {deg}")

        # ------------------------------------------------------------
        # Cleanup
        # ------------------------------------------------------------
        section("Cleanup")
        print("  closing servo + releasing serial")
        motors.servo_close()
        time.sleep(0.3)
        motors.cleanup()
        print("  done.")
        print()
        print("=" * 60)
        print("  ALL TESTS PASSED")
        print("=" * 60)
        return 0

    except KeyboardInterrupt:
        print("\n\n[interrupted]")
        try: motors.servo_close()
        except Exception: pass
        try: motors.cleanup()
        except Exception: pass
        return 130
    except Exception as e:
        print(f"\nFATAL: {e}")
        try: motors.cleanup()
        except Exception: pass
        return 1


if __name__ == "__main__":
    sys.exit(main())
