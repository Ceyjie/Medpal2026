#!/usr/bin/env python3
import time
from mpu6050 import mpu6050

# Initialize sensor at default I2C address 0x68
sensor = mpu6050(0x68)

print("MPU-6050 Test Started. Press Ctrl+C to exit.\n")

try:
    while True:
        # Read data
        accel = sensor.get_accel_data()
        gyro = sensor.get_gyro_data()
        temp = sensor.get_temp()

        # Format and print
        print(f"Temp: {temp:.1f} C")
        print(f"Accel: X={accel['x']:.2f} Y={accel['y']:.2f} Z={accel['z']:.2f} g")
        print(f"Gyro:  X={gyro['x']:.2f} Y={gyro['y']:.2f} Z={gyro['z']:.2f} deg/s")
        print("-" * 30)
        
        time.sleep(0.5)

except KeyboardInterrupt:
    print("\nTest stopped.")