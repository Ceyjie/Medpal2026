#!/usr/bin/env python3
"""test_alerts.py -- Verify TTS + lift detection"""
import time
from alert_system import MedPalAlertSystem

alerts = MedPalAlertSystem()
print("Init done. Testing all voices...")

alerts.announce_boot()
time.sleep(3)

alerts.set_person_name("Shann")
alerts.announce_person()
time.sleep(3)

alerts.announce_low_voltage()
time.sleep(3)

print("Lift the MPU-6050 now (within 10 seconds)...")
lift_detected = False
t0 = time.time()
while time.time() - t0 < 10:
    if alerts.check_lift():
        print("  -> LIFT DETECTED")
        lift_detected = True
        break
    time.sleep(0.05)

if not lift_detected:
    print("  (no lift detected -- try picking it up more firmly)")

alerts.announce_shutdown()
time.sleep(2)
alerts.speech.stop()
print("Done.")
