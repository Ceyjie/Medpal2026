#!/usr/bin/env python3
"""
pyorbbec_raw_depth.py -- Raw depth using pyorbbecsdk (The Old Code).
"""
import os
os.environ["QT_QPA_PLATFORM"] = "xcb" 

import sys
import time
import argparse
import threading
import numpy as np
import cv2

sys.path.append('/home/medpal/pyorbbecsdk_v1/build')
try:
    from pyorbbecsdk import Pipeline, Config, OBSensorType, OBFormat
except ImportError as e:
    print(f"FATAL: pyorbbecsdk not found. {e}")
    sys.exit(1)

def choose_depth_profile(profiles):
    """Pick the best available profile (Y16 > Y12 > Y11)."""
    try:
        y16 = OBFormat.Y16
    except Exception:
        y16 = None

    # Try direct Y16 request
    if y16 is not None:
        for w, h, fps in [(640, 480, 30), (320, 240, 30), (640, 480, 15), (320, 240, 15)]:
            try:
                return profiles.get_video_stream_profile(w, h, y16, fps)
            except Exception:
                continue

    # Enumerate and find Y16, Y12, or Y11
    try:
        n = profiles.get_count()
    except Exception:
        n = 0

    for i in range(n):
        try:
            pr = profiles.get_stream_profile_by_index(i)
            vp = pr.as_video_stream_profile()
            fmt = str(vp.get_format())
            if "Y16" in fmt or "Y12" in fmt or "Y11" in fmt:
                print(f"[profile] Selected {vp.get_width()}x{vp.get_height()}@{vp.get_fps()} fmt={fmt}")
                return vp
        except Exception:
            continue

    raise RuntimeError("No suitable Y16/Y12/Y11 depth profile found")

class DepthCapture:
    def __init__(self):
        self.pipeline = Pipeline()
        self.config = Config()
        
        try:
            profiles = self.pipeline.get_stream_profile_list(OBSensorType.DEPTH_SENSOR)
            vp = choose_depth_profile(profiles)
            self.config.enable_stream(vp)
            self.pipeline.start(self.config)
        except Exception as e:
            print(f"FATAL: Failed to start pipeline: {e}")
            print("  This is the ARM64 USB endpoint timeout.")
            raise e

        self.latest_depth = None
        self.lock = threading.Lock()
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        while self.running:
            try:
                frames = self.pipeline.wait_for_frames(1000)
                if not frames:
                    continue
                df = frames.get_depth_frame()
                if not df:
                    continue
                
                # Get raw data and reshape to uint16
                w, h = df.get_width(), df.get_height()
                data = np.frombuffer(df.get_data(), dtype=np.uint16)
                
                if data.size >= h * w:
                    # SDK already unpacked Y11/Y12 to mm
                    arr = data[:h * w].reshape(h, w).astype(np.float32)
                    with self.lock:
                        self.latest_depth = arr
            except Exception:
                time.sleep(0.1)

    def read(self):
        with self.lock:
            return None if self.latest_depth is None else self.latest_depth.copy()

    def stop(self):
        self.running = False
        try:
            self.thread.join(1.0)
        except Exception:
            pass
        try:
            self.pipeline.stop()
        except Exception:
            pass

def main():
    print("[camera] opening Astra Pro via pyorbbecsdk...")
    try:
        cam = DepthCapture()
    except Exception:
        print("\n--- EXITING ---")
        print("Your Pi 5 cannot run this script. Use astra_raw_depth.py instead.")
        return

    win_name = "Astra Pro (pyorbbecsdk) - Raw"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    print("Press 'q' or ESC to quit.")

    try:
        while True:
            raw = cam.read()
            if raw is None:
                time.sleep(0.01)
                continue

            # Colorize (simple scaling)
            d_vis = np.clip(raw, 0, 4000)
            d_vis = (d_vis / 4000.0 * 255).astype(np.uint8)
            vis = cv2.applyColorMap(d_vis, cv2.COLORMAP_JET)
            vis[raw == 0] = (0, 0, 0) # Black out invalid pixels

            cv2.putText(vis, "pyorbbecsdk Raw Depth", (10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            cv2.imshow(win_name, vis)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), 27):
                break

    except KeyboardInterrupt:
        pass
    finally:
        cam.stop()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
