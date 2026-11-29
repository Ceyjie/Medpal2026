#!/usr/bin/env python3
"""
bench_depth_live.py -- Live Astra Pro depth viewer + accuracy logger.

Side-by-side view: color camera (/dev/video0) + colorized depth map.
Center 31x31 ROI is sampled every frame; press SPACE to capture a
sample of N frames at the current ground-truth distance, press g to
set that distance. End the session with a per-distance MAE summary
and a CSV log.

Controls (interactive):
  g          set ground-truth distance in mm (e.g. 1000)
  SPACE      start capture (samples 2s), SPACE again to finish & log
  r          undo last capture
  s          write CSV now
  c          toggle color panel on/off
  q / ESC    quit
"""

import os, sys, time, argparse, threading, csv
from collections import deque
from pathlib import Path
import numpy as np
import cv2

sys.path.append('/home/medpal/pyorbbecsdk_v1/build')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    from pyorbbecsdk import Pipeline, Config, OBSensorType, OBFormat
except ImportError:
    print("FATAL: pyorbbecsdk not installed"); sys.exit(1)


# ---------------- depth profile (mirrors the tracker) ----------------
def choose_depth_profile(profiles):
    try:
        y16 = OBFormat.Y16
    except Exception:
        y16 = None
    if y16 is not None:
        for w, h, fps in [(320, 240, 15), (320, 240, 30),
                          (640, 480, 15), (640, 480, 30),
                          (160, 120, 15), (160, 120, 30)]:
            try:
                return profiles.get_video_stream_profile(w, h, y16, fps)
            except Exception:
                continue
    try:
        n = profiles.get_count()
    except Exception:
        n = 0
    for i in range(n):
        try:
            pr = profiles.get_stream_profile_by_index(i)
            vp = pr.as_video_stream_profile()
            fmt = None
            try: fmt = vp.get_format()
            except Exception:
                try: fmt = pr.get_format()
                except Exception: pass
            if y16 is not None and fmt == y16:
                return vp
        except Exception:
            continue
    try:
        return profiles.get_default_video_stream_profile()
    except Exception:
        return None


# ---------------- capture threads ----------------
class DepthCapture:
    def __init__(self):
        self.pipeline = Pipeline()
        self.cfg = Config()
        profiles = self.pipeline.get_stream_profile_list(OBSensorType.DEPTH_SENSOR)
        prof = choose_depth_profile(profiles)
        if prof is None:
            raise RuntimeError("no usable depth profile")
        self.cfg.enable_stream(prof)
        self.pipeline.start(self.cfg)
        self.latest = None
        self.lock = threading.Lock()
        self.frames_ok = 0
        self.errors = 0
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        while self.running:
            try:
                frames = self.pipeline.wait_for_frames(1000)
                if not frames: continue
                df = frames.get_depth_frame()
                if not df: continue
                w, h = df.get_width(), df.get_height()
                data = np.frombuffer(df.get_data(), dtype=np.uint16)
                if data.size >= h * w:
                    arr = data[:h*w].reshape(h, w).astype(np.float32)
                    with self.lock:
                        self.latest = arr
                        self.frames_ok += 1
            except Exception:
                self.errors += 1
                time.sleep(0.1)

    def read(self):
        with self.lock:
            return None if self.latest is None else self.latest.copy()

    def stop(self):
        self.running = False
        try: self.thread.join(1.0)
        except Exception: pass
        try: self.pipeline.stop()
        except Exception: pass


class ColorCapture:
    def __init__(self):
        self.cap = None; self.idx = None
        for i in (1, 0, 2, 3):
            c = cv2.VideoCapture(i)
            if c.isOpened():
                c.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                c.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                self.cap, self.idx = c, i; break
            c.release()
        if self.cap is None:
            raise RuntimeError("no color camera")
        self.latest = None
        self.lock = threading.Lock()
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        while self.running:
            ret, f = self.cap.read()
            if ret:
                with self.lock:
                    self.latest = f
            else:
                time.sleep(0.01)

    def read(self):
        with self.lock:
            return None if self.latest is None else self.latest.copy()

    def stop(self):
        self.running = False
        try: self.thread.join(1.0)
        except Exception: pass
        self.cap.release()


# ---------------- visualization helpers ----------------
def colorize_depth(d, max_mm=4000):
    d8 = np.clip(d, 0, max_mm) / max_mm * 255.0
    d8 = d8.astype(np.uint8)
    col = cv2.applyColorMap(d8, cv2.COLORMAP_JET)
    col[d <= 0] = (0, 0, 0)
    return col


def sample_roi(d, cx, cy, r=15):
    h, w = d.shape
    y1, y2 = max(0, cy-r), min(h, cy+r+1)
    x1, x2 = max(0, cx-r), min(w, cx+r+1)
    roi = d[y1:y2, x1:x2]
    valid = roi[roi > 0]
    if valid.size == 0:
        return None, 0.0, roi
    return float(np.median(valid)), valid.size / roi.size, roi


def put(img, text, pos, color=(255, 255, 255), scale=0.55, thick=2):
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX,
                scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX,
                scale, color, thick, cv2.LINE_AA)


# ---------------- CSV / summary ----------------
def save_csv(path, rows):
    if not rows: return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows: w.writerow(r)


def print_summary(rows):
    by_gt = {}
    for r in rows:
        by_gt.setdefault(int(r["ground_mm"]), []).append(r)
    print(f"\n{'ground':>8} {'n':>3} {'med':>8} {'mean_err':>10} "
          f"{'mean_|err|':>11} {'mean_std':>9}")
    all_abs = []
    for gt in sorted(by_gt):
        rs = by_gt[gt]
        meds = [r["median_mm"] for r in rs]
        errs = [r["error_mm"] for r in rs]
        abs_e = [r["abs_error_mm"] for r in rs]
        stds = [r["std_mm"] for r in rs if "std_mm" in r]
        all_abs.extend(abs_e)
        print(f"{gt:>8} {len(rs):>3} {np.median(meds):>8.0f} "
              f"{np.mean(errs):>+10.1f} {np.mean(abs_e):>11.1f} "
              f"{np.mean(stds) if stds else 0:>9.1f}")
    if all_abs:
        print(f"\nOverall MAE: {np.mean(all_abs):.1f} mm "
              f"({len(all_abs)} samples)")


# ---------------- main ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="run")
    ap.add_argument("--max-mm", type=float, default=4000,
                    help="colormap saturation (mm)")
    ap.add_argument("--no-color", action="store_true")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--duration", type=float, default=0,
                    help="stop after N seconds")
    ap.add_argument("--auto-capture", type=float, default=0,
                    help="headless: capture every N seconds")
    ap.add_argument("--ground-mm", type=float, default=None,
                    help="headless: fixed ground truth for auto-capture")
    ap.add_argument("--capture-secs", type=float, default=2.0,
                    help="interactive: length of SPACE capture window")
    ap.add_argument("--save-video", default=None)
    ap.add_argument("--save-csv", default=None)
    args = ap.parse_args()

    print("[depth] opening Orbbec...")
    try:
        depth = DepthCapture()
    except Exception as e:
        print(f"depth failed: {e}")
        print("  sudo systemctl stop medpal")
        return 1

    color = None
    if not args.no_color:
        try:
            color = ColorCapture()
            print(f"[color] /dev/video{color.idx}")
        except Exception as e:
            print(f"[color] unavailable: {e}")

    # wait for first frames
    t0 = time.time()
    while time.time() - t0 < 5:
        if depth.read() is not None: break
        time.sleep(0.1)
    else:
        print("no depth frames in 5s"); depth.stop()
        if color: color.stop()
        return 1
    print("[depth] flowing")

    # ---- state ----
    ground_mm = args.ground_mm
    if ground_mm is not None:
        print(f"ground truth = {ground_mm} mm")

    captures = []
    cur_capture = None          # {"t0":float, "ground_mm":float, "vals":[]}
    cur_vals = deque(maxlen=int(60 * args.capture_secs))
    roll_vals = deque(maxlen=30)
    frame_times = deque(maxlen=60)

    ts = time.strftime("%Y%m%d_%H%M%S")
    csv_path = args.save_csv or f"bench_depth_{args.label}_{ts}.csv"

    vw = None
    vw_size = None
    if args.save_video:
        print(f"recording -> {args.save_video}")

    if not args.headless:
        win = f"depth live [{args.label}]"
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        print("controls: g=ground SPACE=capture r=undo s=save c=toggle q=quit")

    last_autocap_t = time.time()
    t_start = time.time()

    try:
        while True:
            d = depth.read()
            if d is None:
                time.sleep(0.005)
                continue

            now = time.time()
            frame_times.append(now)
            wall = now - t_start

            dh, dw = d.shape
            cx, cy = dw // 2, dh // 2
            med, valid_frac, roi = sample_roi(d, cx, cy, r=15)
            if med is not None:
                roll_vals.append(med)
                if cur_capture is not None:
                    cur_vals.append(med)

            # ---- depth view ----
            vis = colorize_depth(d, args.max_mm)
            cv2.drawMarker(vis, (cx, cy), (255, 255, 255),
                           cv2.MARKER_CROSS, 24, 2)
            cv2.rectangle(vis, (cx-15, cy-15), (cx+15, cy+15),
                          (255, 255, 255), 1)
            # resize to fixed panel height (keep aspect)
            panel_h = 480
            pw = int(dw * panel_h / dh)
            vis = cv2.resize(vis, (pw, panel_h),
                             interpolation=cv2.INTER_NEAREST)

            # ---- HUD on depth panel ----
            put(vis, f"depth {dw}x{dh}", (10, 24), (200, 200, 200), 0.55, 1)
            if med is not None:
                put(vis, f"center {med:6.0f} mm", (10, 52),
                    (0, 255, 255), 0.75, 2)
                put(vis, f"valid  {valid_frac*100:5.1f}%",
                    (10, 78), (0, 200, 255), 0.55, 1)
            else:
                put(vis, "center: NO READING", (10, 52),
                    (0, 0, 255), 0.75, 2)

            if ground_mm is not None:
                put(vis, f"ground {int(ground_mm)} mm",
                    (10, 104), (200, 200, 200), 0.55, 1)
                if med is not None:
                    err = med - ground_mm
                    col = (0, 255, 0) if abs(err) < 15 else \
                          (0, 200, 255) if abs(err) < 50 else (0, 0, 255)
                    put(vis, f"error {err:+6.0f} mm",
                        (10, 130), col, 0.55, 1)

            if roll_vals:
                put(vis, f"rolling {np.median(roll_vals):6.0f} mm",
                    (10, 156), (150, 255, 150), 0.55, 1)

            nz = int((d > 0).sum())
            put(vis, f"nonzero {100.0*nz/d.size:5.1f}%",
                (10, 182), (180, 220, 180), 0.5, 1)

            if len(frame_times) > 1:
                span = frame_times[-1] - frame_times[0]
                fps = (len(frame_times) - 1) / span if span > 0 else 0
                put(vis, f"{fps:5.1f} fps", (10, 208),
                    (180, 180, 180), 0.5, 1)

            if cur_capture is not None:
                remaining = args.capture_secs - (now - cur_capture["t0"])
                if remaining > 0:
                    put(vis, f"CAPTURING {remaining:4.1f}s  "
                             f"n={len(cur_vals)}",
                        (10, 234), (255, 200, 0), 0.55, 2)
                else:
                    # auto-finish
                    if cur_vals:
                        arr = np.array(cur_vals)
                        med_c = float(np.median(arr))
                        err = med_c - cur_capture["ground_mm"]
                        row = {
                            "t": time.strftime("%Y-%m-%d %H:%M:%S"),
                            "label": args.label,
                            "ground_mm": cur_capture["ground_mm"],
                            "median_mm": round(med_c, 1),
                            "mean_mm": round(float(arr.mean()), 1),
                            "std_mm": round(float(arr.std()), 1),
                            "min_mm": round(float(arr.min()), 1),
                            "max_mm": round(float(arr.max()), 1),
                            "error_mm": round(err, 1),
                            "abs_error_mm": round(abs(err), 1),
                            "n_frames": len(arr),
                        }
                        captures.append(row)
                        print(f"  #{len(captures)}: gt={int(cur_capture['ground_mm'])}mm  "
                              f"med={row['median_mm']}  err={row['error_mm']:+}  std={row['std_mm']}")
                    cur_capture = None

            # ---- assemble final display ----
            if color is not None and not args.no_color:
                c = color.read()
                if c is not None:
                    ch, cw = c.shape[:2]
                    target_h = panel_h
                    target_w = int(cw * target_h / ch)
                    c_disp = cv2.resize(c, (target_w, target_h))
                    put(c_disp, f"color /dev/video{color.idx}",
                        (10, 24), (200, 200, 200), 0.55, 1)
                    display = np.hstack([c_disp, vis])
                else:
                    display = vis
            else:
                display = vis

            # ---- video writer ----
            if args.save_video:
                size = (display.shape[1], display.shape[0])
                if vw is None or vw_size != size:
                    if vw is not None: vw.release()
                    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                    vw = cv2.VideoWriter(args.save_video, fourcc, 10.0, size)
                    vw_size = size
                vw.write(display)

            # ---- headless auto-capture ----
            if (args.headless and args.auto_capture > 0
                    and ground_mm is not None
                    and (now - last_autocap_t) >= args.auto_capture):
                last_autocap_t = now
                if med is not None:
                    err = med - ground_mm
                    row = {
                        "t": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "label": args.label,
                        "ground_mm": ground_mm,
                        "median_mm": round(med, 1),
                        "error_mm": round(err, 1),
                        "abs_error_mm": round(abs(err), 1),
                        "valid_pct": round(valid_frac*100, 1),
                        "nonzero_pct": round(100.0*nz/d.size, 2),
                    }
                    captures.append(row)
                    print(f"[{row['t']}] gt={int(ground_mm)} "
                          f"med={row['median_mm']} "
                          f"err={row['error_mm']:+} "
                          f"valid={row['valid_pct']}%")

            # ---- interactive window ----
            if not args.headless:
                try:
                    cv2.imshow(win, display)
                    key = cv2.waitKey(1) & 0xFF
                except cv2.error as e:
                    print(f"window lost: {e} -- headless")
                    args.headless = True
                    continue

                if key in (ord('q'), 27):
                    break
                elif key == ord('g'):
                    try: cv2.destroyWindow(win)
                    except Exception: pass
                    v = input("Ground truth (mm): ").strip()
                    try:
                        ground_mm = float(v) if v else None
                    except ValueError:
                        print("not a number; unchanged")
                    if ground_mm is not None:
                        print(f"ground truth = {ground_mm} mm")
                elif key == ord(' '):
                    if ground_mm is None:
                        print("press g to set ground truth first"); continue
                    if cur_capture is None:
                        cur_capture = {"t0": now, "ground_mm": ground_mm}
                        cur_vals.clear()
                        print(f"capturing {args.capture_secs:.1f}s at "
                              f"gt={int(ground_mm)}mm...")
                    else:
                        if cur_vals:
                            arr = np.array(cur_vals)
                            med_c = float(np.median(arr))
                            err = med_c - cur_capture["ground_mm"]
                            row = {
                                "t": time.strftime("%Y-%m-%d %H:%M:%S"),
                                "label": args.label,
                                "ground_mm": cur_capture["ground_mm"],
                                "median_mm": round(med_c, 1),
                                "mean_mm": round(float(arr.mean()), 1),
                                "std_mm": round(float(arr.std()), 1),
                                "min_mm": round(float(arr.min()), 1),
                                "max_mm": round(float(arr.max()), 1),
                                "error_mm": round(err, 1),
                                "abs_error_mm": round(abs(err), 1),
                                "n_frames": len(arr),
                            }
                            captures.append(row)
                            print(f"  #{len(captures)}: gt={int(cur_capture['ground_mm'])}mm  "
                                  f"med={row['median_mm']}  err={row['error_mm']:+}  std={row['std_mm']}")
                        cur_capture = None
                elif key == ord('r'):
                    if captures:
                        print(f"removed {captures.pop()}")
                elif key == ord('s'):
                    save_csv(csv_path, captures)
                    print(f"saved {len(captures)} rows -> {csv_path}")
                elif key == ord('c'):
                    args.no_color = not args.no_color
                    if args.no_color and color:
                        color.stop(); color = None
                    elif not args.no_color and color is None:
                        try:
                            color = ColorCapture()
                        except Exception as e:
                            print(f"color reopen failed: {e}")
                            args.no_color = True

            # ---- duration exit ----
            if args.duration and wall >= args.duration:
                break

    except KeyboardInterrupt:
        pass
    finally:
        if not args.headless:
            try: cv2.destroyAllWindows()
            except Exception: pass
        if vw is not None:
            vw.release()
            print(f"video -> {args.save_video}")
        depth.stop()
        if color: color.stop()

        if captures:
            save_csv(csv_path, captures)
            print(f"\n{len(captures)} captures -> {csv_path}")
            print_summary(captures)
        else:
            print("\nno captures recorded")

    return 0

if __name__ == "__main__":
    sys.exit(main())
