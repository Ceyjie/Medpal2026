#!/usr/bin/env python3
"""
mpu_3d_visualizer.py -- Real-time 3D visualization of MPU-6050 orientation.
Uses a Complementary Filter to fuse accelerometer and gyroscope data.
"""

import time
import math
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d import Axes3D
from mpu6050 import mpu6050

# --- Configuration ---
SENSOR_ADDRESS = 0x68
UPDATE_INTERVAL_MS = 50  # 20 Hz refresh rate
ALPHA = 0.98             # Complementary filter weight (gyro vs accel)

# Initialize sensor
sensor = mpu6050(SENSOR_ADDRESS)

# Calibrate gyro (measure bias while still)
print("[Calibration] Keep the sensor perfectly still...")
gyro_bias = {'x': 0.0, 'y': 0.0, 'z': 0.0}
for _ in range(100):
    g = sensor.get_gyro_data()
    gyro_bias['x'] += g['x']
    gyro_bias['y'] += g['y']
    gyro_bias['z'] += g['z']
    time.sleep(0.01)
gyro_bias['x'] /= 100
gyro_bias['y'] /= 100
gyro_bias['z'] /= 100
print(f"[Calibration] Bias: X={gyro_bias['x']:.2f}, Y={gyro_bias['y']:.2f}, Z={gyro_bias['z']:.2f}")

# Initial orientation angles (degrees)
roll = 0.0
pitch = 0.0
yaw = 0.0  # Yaw will drift over time (no magnetometer)

# Setup 3D plot
fig = plt.figure(figsize=(8, 8))
ax = fig.add_subplot(111, projection='3d')
ax.set_xlim(-1.5, 1.5)
ax.set_ylim(-1.5, 1.5)
ax.set_zlim(-1.5, 1.5)
ax.set_xlabel('X')
ax.set_ylabel('Y')
ax.set_zlabel('Z')
ax.set_title("MPU-6050 3D Orientation (Complementary Filter)")

# Define a simple cube (vertices and edges)
vertices = np.array([
    [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
    [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]
])
edges = [
    (0, 1), (1, 2), (2, 3), (3, 0), # bottom
    (4, 5), (5, 6), (6, 7), (7, 4), # top
    (0, 4), (1, 5), (2, 6), (3, 7)  # sides
]

# Initial plot lines
lines = [ax.plot([], [], [], color='b', linewidth=2)[0] for _ in edges]

def rotation_matrix(roll, pitch, yaw):
    """Convert Euler angles to a 3D rotation matrix."""
    r = np.radians(roll)
    p = np.radians(pitch)
    y = np.radians(yaw)
    
    Rz = np.array([[np.cos(y), -np.sin(y), 0], [np.sin(y), np.cos(y), 0], [0, 0, 1]])
    Ry = np.array([[np.cos(p), 0, np.sin(p)], [0, 1, 0], [-np.sin(p), 0, np.cos(p)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(r), -np.sin(r)], [0, np.sin(r), np.cos(r)]])
    
    return Rz @ Ry @ Rx

def update(frame):
    global roll, pitch, yaw
    
    # Read raw data
    accel = sensor.get_accel_data()
    gyro = sensor.get_gyro_data()
    
    # Subtract gyro bias
    gx = gyro['x'] - gyro_bias['x']
    gy = gyro['y'] - gyro_bias['y']
    gz = gyro['z'] - gyro_bias['z']
    
    # Convert gyro to deg/s (MPU6050 is typically 131 LSB/(deg/s) for ±250 scale)
    # The library often returns deg/s directly. If values are huge, uncomment below:
    # gx /= 131.0; gy /= 131.0; gz /= 131.0
    
    # Calculate angles from accelerometer (gravity)
    accel_roll = math.atan2(accel['y'], accel['z']) * 180 / math.pi
    accel_pitch = math.atan2(-accel['x'], math.sqrt(accel['y']**2 + accel['z']**2)) * 180 / math.pi
    
    # Complementary filter
    dt = UPDATE_INTERVAL_MS / 1000.0
    roll = ALPHA * (roll + gx * dt) + (1 - ALPHA) * accel_roll
    pitch = ALPHA * (pitch + gy * dt) + (1 - ALPHA) * accel_pitch
    yaw += gz * dt  # Yaw drifts without magnetometer
    
    # Apply rotation to cube
    R = rotation_matrix(roll, pitch, yaw)
    rotated_vertices = vertices @ R.T
    
    # Update plot lines
    for i, (start, end) in enumerate(edges):
        xs = [rotated_vertices[start, 0], rotated_vertices[end, 0]]
        ys = [rotated_vertices[start, 1], rotated_vertices[end, 1]]
        zs = [rotated_vertices[start, 2], rotated_vertices[end, 2]]
        lines[i].set_data(xs, ys)
        lines[i].set_3d_properties(zs)
        
    ax.set_title(f"Roll: {roll:.1f}° | Pitch: {pitch:.1f}° | Yaw: {yaw:.1f}°")
    return lines

# Start animation
ani = FuncAnimation(fig, update, interval=UPDATE_INTERVAL_MS, blit=False)
plt.show()
