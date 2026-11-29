#!/usr/bin/env python3
"""
test_depth.py -- Standalone test for Orbbec Astra Pro (raw driver).
"""
import time
import argparse
import numpy as np
import cv2
from astra_raw import AstraIRCamera

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--show", action="store_true", help="Show live colorized depth window")
    args = ap.parse_args()

    print("=" * 50)
    print("Astra Pro Raw Depth Test")
    print("=" * 50)

    print("Opening camera...")
    try:
        cam = AstraIRCamera()
        cam.open()
    except Exception as e:
        print(f"\n❌ FAILED TO OPEN: {e}")
        print("\nTroubleshooting:")
        print("1. Unplug the USB cable, wait 10s, plug it back in.")
        print("2. Run: lsusb | grep -i orbbec")
        print("3. Check udev rules: sudo cp rules/*.rules /etc/udev/rules.d/")
        return

    print("✅ Camera opened successfully!")
    print("Warming up (flushing buffers)...")
    time.sleep(2.0)
    for _ in range(10):
        cam.read_depth_mm()

    print("\nReading depth frames... (Press Ctrl+C to stop)")
    print(f"{'Frame':<6} | {'Valid Pixels':<15} | {'Center (mm)':<12} | {'FPS':<5}")
    print("-" * 50)

    frame_count = 0
    t_start = time.time()
    last_print = t_start

    try:
        while True:
            d = cam.read_depth_mm()
            if d is None:
                print("Received None frame")
                time.sleep(0.1)
                continue

            frame_count += 1
            
            # 1. Calculate statistics
            valid = d[d > 0]
            valid_pct = (valid.size / d.size) * 100
            
            # Center 31x31 ROI
            h, w = d.shape
            cy, cx = h // 2, w // 2
            roi = d[cy-15:cy+15, cx-15:cx+15]
            roi_valid = roi[roi > 0]
            center_mm = np.median(roi_valid) if roi_valid.size > 0 else 0

            # 2. Print to terminal (limit to 1 Hz so it doesn't flood)
            now = time.time()
            if now - last_print >= 1.0:
                fps = frame_count / (now - t_start)
                print(f"{frame_count:<6} | {valid_pct:>5.1f}% ({valid.size:>6}) | {center_mm:>8.0f}     | {fps:>4.1f}")
                last_print = now

            # 3. Optional live window
            if args.show:
                # Colorize: 0=blue, 4000=red
                d_vis = np.clip(d, 0, 4000) / 4000.0 * 255.0
                d_vis = d_vis.astype(np.uint8)
                col = cv2.applyColorMap(d_vis, cv2.COLORMAP_TURBO)
                col[d <= 0] = (0, 0, 0)
                
                # Draw crosshair
                cv2.drawMarker(col, (cx, cy), (255, 255, 255), cv2.MARKER_CROSS, 20, 2)
                cv2.rectangle(col, (cx-15, cy-15), (cx+15, cy+15), (255, 255, 255), 1)
                
                # Text overlay
                text = f"Center: {center_mm:.0f} mm" if center_mm > 0 else "Center: NO READING"
                cv2.putText(col, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
                cv2.imshow("Depth Test (ESC to quit)", col)
                if cv2.waitKey(1) & 0xFF == 27: # ESC
                    break

    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        cam.close()
        cv2.destroyAllWindows()
        print("Camera closed.")

if __name__ == "__main__":
    main()
