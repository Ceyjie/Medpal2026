#!/usr/bin/env python3
"""
astra_click_measure.py -- Live depth viewer with click-to-measure + filters.
"""
import os
# FORCE X11 BACKEND (Fixes the Wayland/Qt plugin error)
os.environ["QT_QPA_PLATFORM"] = "xcb" 

import argparse
import time
from collections import deque
import numpy as np
import cv2
from astra_raw import AstraIRCamera

CLICK_X, CLICK_Y = 320, 240
ROI_R = 15

def on_mouse(event, x, y, flags, param):
    global CLICK_X, CLICK_Y
    if event == cv2.EVENT_LBUTTONDOWN:
        CLICK_X, CLICK_Y = x, y

def main():
    global CLICK_X, CLICK_Y
    
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--min-mm", type=float, default=400)
    ap.add_argument("--max-mm", type=float, default=8000)
    ap.add_argument("--history", type=int, default=10, help="Frames to average (temporal noise)")
    ap.add_argument("--blur", type=int, default=7, help="Spatial blur size (no odd/even limit now)")
    args = ap.parse_args()

    print("[camera] opening Astra Pro...")
    cam = AstraIRCamera()
    cam.open()
    time.sleep(2.0)
    for _ in range(10): cam.read_depth_mm() # Flush

    win_name = "Astra Pro - Click to Measure"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win_name, on_mouse)

    frame_buffer = deque(maxlen=args.history)

    print("Ready! Click to measure. 'q' to quit.")

    try:
        while True:
            raw = cam.read_depth_mm()
            if raw is None:
                continue

            # 1. Scale and Filter
            d_frame = raw.astype(np.float32) * args.scale
            mask = (d_frame >= args.min_mm) & (d_frame <= args.max_mm)
            d_frame[~mask] = 0

            # 2. Temporal Smoothing (Median of N frames)
            frame_buffer.append(d_frame)
            d_smooth = np.median(np.stack(frame_buffer), axis=0).astype(np.float32)

            # 3. Spatial Smoothing (Masked Box Filter)
            # We blur the depth map and the valid-mask separately to prevent 
            # zeros (deadzones) from dragging the edge values down into black halos.
            valid_mask = (d_smooth > 0).astype(np.float32)
            d_mean = cv2.blur(d_smooth, (args.blur, args.blur))
            mask_mean = cv2.blur(valid_mask, (args.blur, args.blur))
            
            d_final = np.zeros_like(d_smooth)
            # Only accept the blurred value if at least 10% of neighbors were valid
            good = mask_mean > 0.1
            d_final[good] = d_mean[good] / mask_mean[good]

            # 4. Colorize
            d_vis = np.clip(d_final, 0, 4000)
            d_vis = (d_vis / 4000.0 * 255).astype(np.uint8)
            vis = cv2.applyColorMap(d_vis, cv2.COLORMAP_TURBO)
            vis[d_final == 0] = (0, 0, 0) # Black out invalid pixels

            # 5. Crosshair
            cv2.circle(vis, (CLICK_X, CLICK_Y), ROI_R, (255, 255, 255), 1)
            cv2.drawMarker(vis, (CLICK_X, CLICK_Y), (255, 255, 255), 
                           cv2.MARKER_CROSS, 20, 2)

            # 6. Measure
            h, w = d_final.shape
            y1, y2 = max(0, CLICK_Y - ROI_R), min(h, CLICK_Y + ROI_R + 1)
            x1, x2 = max(0, CLICK_X - ROI_R), min(w, CLICK_X + ROI_R + 1)
            roi = d_final[y1:y2, x1:x2]
            valid = roi[roi > 0]

            # 7. HUD
            if valid.size > 0:
                dist = float(np.median(valid))
                color = (0, 0, 255) if dist < 600 else (0, 255, 255) if dist < 1500 else (0, 255, 0)
                text = f"{dist:6.0f} mm  ({dist/1000:.2f} m)"
            else:
                color = (0, 0, 255)
                text = "  NO READING  "

            cv2.rectangle(vis, (10, 10), (350, 50), (0, 0, 0), -1)
            cv2.putText(vis, text, (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2, cv2.LINE_AA)
            
            valid_pct = 100.0 * (d_final > 0).sum() / d_final.size
            cv2.putText(vis, f"Valid: {valid_pct:.1f}% | Scale: {args.scale} | Blur: {args.blur}", 
                        (15, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

            cv2.imshow(win_name, vis)
            if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
                break

    except KeyboardInterrupt:
        pass
    finally:
        cam.close()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
