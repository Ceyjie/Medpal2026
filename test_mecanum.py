#!/usr/bin/env python3
import serial
import time
import sys
import glob

# --- Configuration ---
BAUD_RATE = 115200
TEST_TIME = 2.0  # Seconds to hold each movement

def find_esp32():
    ports = glob.glob('/dev/ttyUSB*') + glob.glob('/dev/ttyACM*')
    if not ports:
        print("❌ ERROR: No ESP32 found. Check USB cable.")
        sys.exit(1)
    return ports[0]

def send_cmd(ser, cmd, description, secs=TEST_TIME):
    print(f"▶️  Testing: {description:20s} (Command: {cmd})")
    
    # Watchdog is 500ms, so we must resend the command rapidly
    start_time = time.time()
    while time.time() - start_time < secs:
        ser.write((cmd + "\n").encode())
        time.sleep(0.2) # Send every 200ms
        
    ser.write(b"S\n") # Stop
    time.sleep(1.0)   # Pause before next test

def main():
    port = find_esp32()
    print(f"🔌 Connecting to ESP32 on {port}...")
    
    try:
        ser = serial.Serial(port, BAUD_RATE, timeout=1)
        time.sleep(2) # Wait for ESP32 to boot
        ser.reset_input_buffer()
    except Exception as e:
        print(f"❌ Failed to open port: {e}")
        sys.exit(1)

    print("\n" + "="*50)
    print("🏎️  MECANUM MOTOR TEST SUITE")
    print("="*50)
    print("⚠️  WARNING: LIFT THE ROBOT OFF THE GROUND NOW!")
    print("   (You have 5 seconds...)")
    time.sleep(5)
    print("\nStarting tests...\n")

    try:
        # 1. Standard Directions (30% speed)
        send_cmd(ser, "F:30", "FORWARD (All wheels fwd)")
        send_cmd(ser, "B:30", "BACKWARD (All wheels back)")
        send_cmd(ser, "L:30", "TURN LEFT (Spin CCW)")
        send_cmd(ser, "R:30", "TURN RIGHT (Spin CW)")
        
        # 2. Strafing
        send_cmd(ser, "Q:30", "STRAFE LEFT (Slide left)")
        send_cmd(ser, "E:30", "STRAFE RIGHT (Slide right)")

        # 3. Diagonals
        send_cmd(ser, "Z:30", "DIAGONAL FL (Front-Left)")
        send_cmd(ser, "X:30", "DIAGONAL FR (Front-Right)")

        # 4. Test the new M: (Mixed Vector) Command with Ramping
        print("\n" + "-"*50)
        print("🧪 Testing NEW M: Command (Ramping & Vectors)")
        print("-"*50)
        
        # Test Smooth Forward Acceleration
        print("▶️  Smooth Forward (Watch it ramp up from 0 to 60%)")
        send_cmd(ser, "M:60,0,0", "M: Forward 60%")
        
        # Test Forward + Right Strafe (Mecanum Magic)
        print("▶️  Moving Forward + Strafe Right at the same time")
        send_cmd(ser, "M:40,40,0", "M: Fwd+Right 40%")
        
        # Test Spin + Strafe
        print("▶️  Spinning CW while Strafing Left")
        send_cmd(ser, "M:0,-30,30", "M: Strafe L + Spin CW")

        print("\n✅ All tests complete. Stopping motors.")
        ser.write(b"S\n")

    except KeyboardInterrupt:
        print("\n🛑 Test interrupted by user.")
        ser.write(b"S\n")
    finally:
        ser.close()
        print("Serial port closed.")

if __name__ == "__main__":
    main()
