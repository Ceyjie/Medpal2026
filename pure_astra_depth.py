#!/usr/bin/env python3
"""
pure_astra_depth.py -- standalone Orbbec Astra Pro depth tool.

No tracker, no Coral, no recognition -- just the sensor.

What it does:
  - Opens the Astra Pro depth pipeline.
  - Accepts Y16 directly, or Y11/Y12 via the SDK's default unpacking
    (OB_PROP_SDK_DEPTH_FRAME_UNPACK_BOOL=3007, on by default), so the
    frames we receive are always uint16 millimetres.
  - Prints every available depth profile on startup, and which one it picked.
  - Live side-by-side view: color camera (optional) + colorized depth.
  - Center 31x31 ROI sampled every frame; live median, valid%, min/max.
  - Press 'g' to set a ground-truth distance, SPACE to capture 2s of frames
    at that distance. Each capture is logged with median, std, error.
  - CSV output + optional annotated MP4 + optional raw .npy frames.
  - Headless mode for unattended runs (--headless --duration N).

Examples:
  # Live interactive view (stop medpal first!)
  sudo systemctl stop medpal
  python3 pure_astra_depth.py

  # Headless: 60s run at 1m, log every 3s, no display needed
  python3 pure_astra_depth.py --headless --duration 60 \
      --ground-mm 1000 --auto-capture 3 --save-csv ~/bench/run.csv

  # Record annotated video + raw frames for later analysis
  python3 pure_astra_depth.py --save-video ~/bench/run.mp4 \
      --save-npy ~/bench/frames

  # Just inspect profiles and quit
  python3 pure_astra_depth.py --inspect

Controls (interactive window focused):
  q / ESC   quit
  s         save current depth frame (.npy raw + .png colorized)
  SPACE     capture 2s at current ground truth
  g         set ground truth (mm) — opens a terminal prompt
  r         undo last capture
  h         toggle HUD
  v         toggle video recording
  m         cycle colormap

About Y11/Y12:
  The Astra Pro (OpenNI2 firmware, e.g. RD108C-009) exposes only packed
  Y11/Y12 depth profiles. The Orbbec SDK unpacks those to uint16 mm
  before handing frames to the application, provided the default
  device property OB_PROP_SDK_DEPTH_FRAME_UNPACK_BOOL (3007) is on.
  It is on by default in every SDK build, so reading the returned
  buffer as np.uint16 gives correct distances. If you ever see
  nonsense values (all zeros, huge outliers), check that property.
"""

import os, sys, time, argparse, threading, csv
from collections import deque
from pathlib import Path
import numpy as np
import cv2

# ---- Orbbec SDK ----
sys.path.append('/home/medpal/pyorbbecsdk_v1/build')
try:
    from pyorbbecsdk import Pipeline, Config, OBSensorType, OBFormat
except ImportError as e:
    print(f"FATAL: pyorbbecsdk not available: {e}")
    print("  Check /home/medpal/pyorbbecsdk_v1/build on sys.path")
    sys.exit(1)


# ============================================================
# Profile selection
# ============================================================
def enumerate_profiles(profiles):
    """Return list of (vp, w, h, fps, fmt) for every profile."""
    out = []
    try:
        n = profiles.get_count()
    except Exception as e:
        print(f"[profile] cannot enumerate: {e}")
        return out
    for i in range(n):
        try:
            pr = profiles.get_stream_profile_by_index(i)
            vp = pr.as_video_stream_profile()
            fmt = vp.get_format()
            w, h = vp.get_width(), vp.get_height()
            fps = vp.get_fps()
            out.append((vp, w, h, fps, fmt))
        except Exception as e:
            print(f"[profile]   #{i}: {e}")
    return out


def _fmt_tag(fmt):
    """Return a short string like 'Y16' / 'Y12' / 'Y11' / str(fmt)."""
    s = str(fmt)
    for tag in ("Y16", "Y12", "Y11", "Y10", "Z16"):
        if tag in s:
            return tag
    return s


def choose_depth_profile(profiles):
    """
    Pick the best depth profile available.

    Preference: Y16 > Y12 > Y11 > anything else.

    For Y11/Y12 the SDK auto-unpacks to uint16 mm because the default
    value of OB_PROP_SDK_DEPTH_FRAME_UNPACK_BOOL (3007) is True. The
    buffer returned by DepthFrame.get_data() is therefore already
    millimetres, safe to np.frombuffer(..., np.uint16).

    Within the winning format tier, prefer the largest resolution.
    """
    try:
        y16 = OBFormat.Y16
    except Exception:
        y16 = None

    # 1) Try direct Y16 request first (best case, no unpack needed)
    if y16 is not None:
        for w, h, fps in [(320, 240, 15), (320, 240, 30),
                          (640, 480, 15), (640, 480, 30),
                          (160, 120, 15), (160, 120, 30)]:
            try:
                vp = profiles.get_video_stream_profile(w, h, y16, fps)
                print(f"[profile] direct Y16 hit: {w}x{h}@{fps}")
                return vp, (w, h, fps), y16
            except Exception:
                continue

    # 2) Enumerate and bucket by format tier
    all_profiles = enumerate_profiles(profiles)
    tiers = {"Y16": [], "Y12": [], "Y11": [], "other": []}
    for (vp, w, h, fps, fmt) in all_profiles:
        tag = _fmt_tag(fmt)
        if tag == "Y16":
            tiers["Y16"].append((vp, (w, h, fps), fmt))
        elif tag == "Y12":
            tiers["Y12"].append((vp, (w, h, fps), fmt))
        elif tag == "Y11":
            tiers["Y11"].append((vp, (w, h, fps), fmt))
        else:
            tiers["other"].append((vp, (w, h, fps), fmt))

    def _pick_largest(lst):
        if not lst:
            return None
        return max(lst, key=lambda c: c[1][0] * c[1][1])

    for tier_name in ("Y16", "Y12", "Y11", "other"):
        best = _pick_largest(tiers[tier_name])
        if best is not None:
            vp, geom, fmt = best
            tag = _fmt_tag(fmt)
            note = ("direct" if tier_name == "Y16"
                    else "SDK will unpack to uint16 mm")
            print(f"[profile] using {geom[0]}x{geom[1]}@{geom[2]} "
                  f"fmt={tag} ({note})")
            return vp, geom, fmt

    # 3) Absolute last resort: SDK default
    try:
        vp = profiles.get_default_video_stream_profile()
        vp = vp.as_video_stream_profile()
        w, h = vp.get_width(), vp.get_height()
        fps = vp.get_fps()
        fmt = vp.get_format()
        print(f"[profile] WARNING: falling back to SDK default "
              f"{w}x{h}@{fps} fmt={_fmt_tag(fmt)}")
        return vp, (w, h, fps), fmt
    except Exception as e:
        raise RuntimeError(
            f"No depth profile available and SDK default failed: {e}"
        )


# ============================================================
# Camera -- threaded depth + optional color
# ============================================================
class AstraDepth:
    def __init__(self):
        self.pipeline = Pipeline()
        self.config = Config()
        profiles = self.pipeline.get_stream_profile_list(
            OBSensorType.DEPTH_SENSOR)

        # log every profile the device exposes
        allp = enumerate_profiles(profiles)
        print(f"[profile] device has {len(allp)} depth profile(s):")
        for i, (_, w, h, fps, fmt) in enumerate(allp):
            print(f"[profile]   #{i}: {w}x{h}@{fps} "
                  f"fmt={_fmt_tag(fmt)}")

        vp, geom, fmt = choose_depth_profile(profiles)
        self.w, self.h, self.fps = geom
        self.fmt_tag = _fmt_tag(fmt)
        self.config.enable_stream(vp)
        self.pipeline.start(self.config)

        self.latest = None
        self.lock = threading.Lock()
        self.frames_ok = 0
        self.frames_err = 0
        self.no_frame = 0
        self.last_err = None
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        while self.running:
            try:
                frames = self.pipeline.wait_for_frames(1000)
                if not frames:
                    self.no_frame += 1
                    continue
                df = frames.get_depth_frame()
                if not df:
                    self.no_frame += 1
                    continue
                w, h = df.get_width(), df.get_height()
                data = np.frombuffer(df.get_data(), dtype=np.uint16)
                if data.size >= h * w:
                    arr = data[:h * w].reshape(h, w).astype(np.float32)
                    with self.lock:
                        self.latest = arr
                        self.frames_ok += 1
            except Exception as e:
                self.frames_err += 1
                self.last_err = str(e)
                time.sleep(0.1)

    def read(self):
        with self.lock:
            return None if self.latest is None else self.latest.copy()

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


class AstraColor:
    def __init__(self):
        self.cap = None
        self.idx = None
        for i in (1, 0, 2, 3):
            c = cv2.VideoCapture(i)
            if c.isOpened():
                c.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                c.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                self.cap, self.idx = c, i
                break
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
        try:
            self.thread.join(1.0)
        except Exception:
            pass
        self.cap.release()


# ============================================================
# Visualisation
# ============================================================
COLORMAPS = [
    ("JET",     cv2.COLORMAP_JET),
    ("TURBO",   cv2.COLORMAP_TURBO if hasattr(cv2, "COLORMAP_TURBO")
                else cv2.COLORMAP_JET),
    ("VIRIDIS", cv2.COLORMAP_VIRIDIS),
    ("BONE",    cv2.COLORMAP_BONE),
]


def colorize_depth(d, max_mm, cmap=cv2.COLORMAP_JET):
    d8 = np.clip(d, 0, max_mm) / max_mm * 255.0
    d8 = d8.astype(np.uint8)
    col = cv2.applyColorMap(d8, cmap)
    col[d <= 0] = (0, 0, 0)
    return col


def put(img, text, pos, color=(255, 255, 255), scale=0.55, thick=2):
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX,
                scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX,
                scale, color, thick, cv2.LINE_AA)


# ============================================================
# Sampling
# ============================================================
def roi_stats(d, cx, cy, r=15):
    h, w = d.shape
    y1, y2 = max(0, cy - r), min(h, cy + r + 1)
    x1, x2 = max(0, cx - r), min(w, cx + r + 1)
    roi = d[y1:y2, x1:x2]
    valid = roi[roi > 0]
    if valid.size == 0:
        return dict(median=None, mean=None, std=None,
                    vmin=None, vmax=None, valid_pct=0.0, n=0)
    return dict(
        median=float(np.median(valid)),
        mean=float(valid.mean()),
        std=float(valid.std()),
        vmin=float(valid.min()),
        vmax=float(valid.max()),
        valid_pct=100.0 * valid.size / roi.size,
        n=int(valid.size),
    )


def full_stats(d):
    valid = d[d > 0]
    if valid.size == 0:
        return dict(nonzero=0, pct=0.0, median=None, mean=None)
    return dict(
        nonzero=int(valid.size),
        pct=100.0 * valid.size / d.size,
        median=float(np.median(valid)),
        mean=float(valid.mean()),
    )


# ============================================================
# CSV / summary
# ============================================================
def save_csv(path, rows):
    if not rows:
        return
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow(r)


def print_summary(rows):
    if not rows:
        print("\nno captures")
        return
    by_gt = {}
    for r in rows:
        by_gt.setdefault(int(r["ground_mm"]), []).append(r)

    print(f"\n{'ground':>8} {'n':>3} {'median':>8} "
          f"{'mean_err':>10} {'mean_|err|':>11} {'mean_std':>9}")
    all_abs = []
    for gt in sorted(by_gt):
        rs = by_gt[gt]
        meds = [r["median_mm"] for r in rs]
        errs = [r["error_mm"] for r in rs]
        abs_e = [r["abs_error_mm"] for r in rs]
        stds = [r["std_mm"] for r in rs if r.get("std_mm") is not None]
        all_abs.extend(abs_e)
        print(f"{gt:>8} {len(rs):>3} {np.median(meds):>8.0f} "
              f"{np.mean(errs):>+10.1f} {np.mean(abs_e):>11.1f} "
              f"{np.mean(stds) if stds else 0:>9.1f}")
    if all_abs:
        print(f"\nOverall MAE: {np.mean(all_abs):.1f} mm  "
              f"({len(all_abs)} captures)")


# ============================================================
# Capture helpers
# ============================================================
def finish_capture(captures, state, vals, label):
    if not vals:
        print("  capture empty -- discarded")
        return None
    arr = np.array(vals)
    med = float(np.median(arr))
    err = med - state["ground_mm"]
    row = dict(
        t=time.strftime("%Y-%m-%d %H:%M:%S"),
        label=label,
        ground_mm=state["ground_mm"],
        median_mm=round(med, 1),
        mean_mm=round(float(arr.mean()), 1),
        std_mm=round(float(arr.std()), 1),
        min_mm=round(float(arr.min()), 1),
        max_mm=round(float(arr.max()), 1),
        error_mm=round(err, 1),
        abs_error_mm=round(abs(err), 1),
        n_frames=len(arr),
    )
    captures.append(row)
    print(f"  #{len(captures)}: gt={int(state['ground_mm'])}mm  "
          f"med={row['median_mm']}  "
          f"err={row['error_mm']:+}  "
          f"std={row['std_mm']}")
    return row


def save_frame(d, outdir, tag):
    Path(outdir).mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    npz = os.path.join(outdir, f"{tag}_{ts}.npy")
    np.save(npz, d.astype(np.uint16))
    png = os.path.join(outdir, f"{tag}_{ts}.png")
    col = colorize_depth(d, 4000)
    cv2.imwrite(png, col)
    return npz, png


# ============================================================
# Inspect mode
# ============================================================
def run_inspect():
    print("[inspect] opening Orbbec pipeline...")
    p = Pipeline()
    profiles = p.get_stream_profile_list(OBSensorType.DEPTH_SENSOR)
    allp = enumerate_profiles(profiles)
    print(f"\nDepth profiles ({len(allp)}):")
    for i, (_, w, h, fps, fmt) in enumerate(allp):
        print(f"  #{i}: {w}x{h}@{fps}  fmt={_fmt_tag(fmt)}")

    try:
        vp, geom, fmt = choose_depth_profile(profiles)
        print(f"\nChosen: {geom[0]}x{geom[1]}@{geom[2]}  "
              f"fmt={_fmt_tag(fmt)}")
    except Exception as e:
        print(f"\nNo usable profile: {e}")
        return 1

    # streaming smoke test
    try:
        cfg = Config()
        cfg.enable_stream(vp)
        p.start(cfg)
        frames_seen = 0
        sample_median = None
        for _ in range(30):
            fs = p.wait_for_frames(5000)
            if not fs:
                continue
            df = fs.get_depth_frame()
            if not df:
                continue
            frames_seen += 1
            if sample_median is None:
                w, h = df.get_width(), df.get_height()
                data = np.frombuffer(df.get_data(), dtype=np.uint16)
                if data.size >= h * w:
                    arr = data[:h * w].reshape(h, w).astype(np.float32)
                    valid = arr[arr > 0]
                    if valid.size > 0:
                        sample_median = float(np.median(valid))
        p.stop()
        print(f"\nStreaming test: {frames_seen}/30 frames OK")
        if sample_median is not None:
            print(f"Sample full-frame median: {sample_median:.0f} mm")
        return 0 if frames_seen > 0 else 1
    except Exception as e:
        print(f"\nStreaming test failed: {e}")
        return 1


# ============================================================
# Main
# ============================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="run")
    ap.add_argument("--max-mm", type=float, default=4000)
    ap.add_argument("--no-color", action="store_true")
    ap.add_argument("--inspect", action="store_true",
                    help="print profiles and quit")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--duration", type=float, default=0,
                    help="stop after N seconds (0 = forever)")
    ap.add_argument("--auto-capture", type=float, default=0,
                    help="headless: capture every N seconds")
    ap.add_argument("--capture-secs", type=float, default=2.0,
                    help="interactive: length of SPACE capture")
    ap.add_argument("--ground-mm", type=float, default=None,
                    help="initial ground truth for headless mode")
    ap.add_argument("--save-csv", default=None)
    ap.add_argument("--save-video", default=None)
    ap.add_argument("--save-npy", default=None,
                    help="folder for raw .npy frames (saved on 's' key)")
    args = ap.parse_args()

    if args.inspect:
        return run_inspect()

    # ---- open hardware ----
    try:
        depth = AstraDepth()
    except Exception as e:
        print(f"FATAL: {e}")
        print("  sudo systemctl stop medpal")
        return 1

    color = None
    if not args.no_color:
        try:
            color = AstraColor()
            print(f"[color] /dev/video{color.idx}")
        except Exception as e:
            print(f"[color] unavailable: {e}")

    # wait for first depth frame
    t0 = time.time()
    while time.time() - t0 < 5:
        if depth.read() is not None:
            break
        time.sleep(0.05)
    else:
        print("no depth frames in 5s")
        depth.stop()
        if color:
            color.stop()
        return 1
    print("[depth] flowing")

    # ---- state ----
    ground_mm = args.ground_mm
    if ground_mm is not None:
        print(f"ground truth = {ground_mm} mm")

    captures = []
    cur_capture = None
    cur_vals = []
    roll_vals = deque(maxlen=30)
    frame_times = deque(maxlen=60)

    cmap_idx = 0
    show_hud = True
    recording = False
    vw = None
    vw_size = None

    ts = time.strftime("%Y%m%d_%H%M%S")
    csv_path = args.save_csv or f"depth_{args.label}_{ts}.csv"

    if not args.headless:
        win = f"pure_astra_depth [{args.label}]"
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        print("controls: q=quit s=save SPACE=capture g=ground "
              "r=undo h=HUD v=record m=cmap")

    t_start = time.time()
    last_autocap = time.time()
    last_status = 0.0

    try:
        while True:
            d = depth.read()
            if d is None:
                time.sleep(0.005)
                continue

            now = time.time()
            wall = now - t_start
            frame_times.append(now)

            dh, dw = d.shape
            cx, cy = dw // 2, dh // 2
            rs = roi_stats(d, cx, cy, r=15)
            fs = full_stats(d)

            if rs["median"] is not None:
                roll_vals.append(rs["median"])
                if cur_capture is not None:
                    cur_vals.append(rs["median"])

            # auto-finish accumulate capture
            if (cur_capture is not None
                    and (now - cur_capture["t0"]) >= args.capture_secs):
                finish_capture(captures, cur_capture, cur_vals, args.label)
                cur_capture = None
                cur_vals = []

            # ---- build depth panel ----
            cmap = COLORMAPS[cmap_idx][1]
            vis = colorize_depth(d, args.max_mm, cmap)
            cv2.drawMarker(vis, (cx, cy), (255, 255, 255),
                           cv2.MARKER_CROSS, 24, 2)
            cv2.rectangle(vis, (cx - 15, cy - 15),
                          (cx + 15, cy + 15), (255, 255, 255), 1)
            panel_h = 480
            pw = int(dw * panel_h / dh)
            vis = cv2.resize(vis, (pw, panel_h),
                             interpolation=cv2.INTER_NEAREST)

            # ---- HUD ----
            if show_hud:
                put(vis, f"depth {dw}x{dh}  {depth.fps}fps  "
                         f"{depth.fmt_tag}",
                    (10, 24), (200, 200, 200), 0.55, 1)
                if rs["median"] is not None:
                    put(vis, f"center  {rs['median']:6.0f} mm",
                        (10, 52), (0, 255, 255), 0.75, 2)
                    put(vis, f"valid   {rs['valid_pct']:5.1f}%",
                        (10, 78), (0, 200, 255), 0.55, 1)
                else:
                    put(vis, "center  NO READING", (10, 52),
                        (0, 0, 255), 0.75, 2)

                put(vis, f"nonzero {fs['pct']:5.1f}%  "
                         f"({fs['nonzero']}/{d.size})",
                    (10, 104), (180, 220, 180), 0.5, 1)

                if ground_mm is not None:
                    put(vis, f"ground  {int(ground_mm)} mm",
                        (10, 130), (200, 200, 200), 0.55, 1)
                    if rs["median"] is not None:
                        err = rs["median"] - ground_mm
                        ec = (0, 255, 0) if abs(err) < 15 else \
                             (0, 200, 255) if abs(err) < 50 else \
                             (0, 0, 255)
                        put(vis, f"error   {err:+6.0f} mm",
                            (10, 156), ec, 0.55, 1)

                if roll_vals:
                    put(vis, f"rolling {np.median(roll_vals):6.0f} mm",
                        (10, 182), (150, 255, 150), 0.55, 1)

                if len(frame_times) > 1:
                    span = frame_times[-1] - frame_times[0]
                    fps = (len(frame_times) - 1) / span if span > 0 else 0
                    put(vis, f"{fps:5.1f} fps  "
                             f"ok={depth.frames_ok}",
                        (10, 208), (180, 180, 180), 0.5, 1)

                put(vis, f"range 0-{int(args.max_mm)}mm  "
                         f"cmap {COLORMAPS[cmap_idx][0]}",
                    (10, 232), (180, 180, 180), 0.5, 1)

                if cur_capture is not None:
                    remain = args.capture_secs - (now - cur_capture["t0"])
                    put(vis, f"CAPTURING {remain:4.1f}s  "
                             f"n={len(cur_vals)}",
                        (10, 258), (255, 200, 0), 0.6, 2)
                if recording:
                    put(vis, "REC", (vis.shape[1] - 60, 24),
                        (0, 0, 255), 0.6, 2)

            # ---- optional color panel ----
            if color is not None and not args.no_color:
                c = color.read()
                if c is not None:
                    ch = c.shape[0]
                    tw = int(c.shape[1] * panel_h / ch)
                    c_disp = cv2.resize(c, (tw, panel_h))
                    display = np.hstack([c_disp, vis])
                else:
                    display = vis
            else:
                display = vis

            # ---- video writer ----
            if recording:
                size = (display.shape[1], display.shape[0])
                if vw is None or vw_size != size:
                    if vw is not None:
                        vw.release()
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    vw = cv2.VideoWriter(args.save_video, fourcc, 10.0, size)
                    vw_size = size
                vw.write(display)

            # ---- headless auto-capture ----
            if (args.headless and args.auto_capture > 0
                    and ground_mm is not None
                    and (now - last_autocap) >= args.auto_capture
                    and rs["median"] is not None):
                last_autocap = now
                err = rs["median"] - ground_mm
                row = dict(
                    t=time.strftime("%Y-%m-%d %H:%M:%S"),
                    label=args.label,
                    ground_mm=ground_mm,
                    median_mm=round(rs["median"], 1),
                    mean_mm=round(rs["mean"], 1),
                    std_mm=round(rs["std"], 1),
                    min_mm=round(rs["vmin"], 1),
                    max_mm=round(rs["vmax"], 1),
                    error_mm=round(err, 1),
                    abs_error_mm=round(abs(err), 1),
                    valid_pct=round(rs["valid_pct"], 1),
                    nonzero_pct=round(fs["pct"], 2),
                    n_frames=1,
                )
                captures.append(row)
                print(f"[{row['t']}] gt={int(ground_mm)}  "
                      f"med={row['median_mm']}  "
                      f"err={row['error_mm']:+}  "
                      f"valid={row['valid_pct']}%  "
                      f"nz={row['nonzero_pct']}%")

            # ---- 1 Hz status print (headless) ----
            if args.headless and (now - last_status) >= 1.0:
                last_status = now
                med_s = (f"{rs['median']:.0f}mm"
                         if rs["median"] is not None else "-")
                print(f"[depth] {dw}x{dh} "
                      f"nonzero={fs['pct']:.1f}% "
                      f"center={med_s} "
                      f"ok={depth.frames_ok}")

            # ---- interactive ----
            if not args.headless:
                try:
                    cv2.imshow(win, display)
                    key = cv2.waitKey(1) & 0xFF
                except cv2.error as e:
                    print(f"window lost: {e}")
                    args.headless = True
                    continue

                if key in (ord("q"), 27):
                    break
                elif key == ord("s"):
                    if args.save_npy:
                        npz, png = save_frame(d, args.save_npy, args.label)
                        print(f"saved {npz}  {png}")
                    else:
                        print("set --save-npy to enable frame saving")
                elif key == ord(" "):
                    if ground_mm is None:
                        print("press g to set ground truth first")
                        continue
                    if cur_capture is None:
                        cur_capture = {"t0": now, "ground_mm": ground_mm}
                        cur_vals = []
                        print(f"capturing {args.capture_secs:.1f}s "
                              f"at gt={int(ground_mm)}mm...")
                    else:
                        finish_capture(captures, cur_capture,
                                       cur_vals, args.label)
                        cur_capture = None
                        cur_vals = []
                elif key == ord("g"):
                    try:
                        cv2.destroyWindow(win)
                    except Exception:
                        pass
                    v = input("Ground truth (mm): ").strip()
                    try:
                        ground_mm = float(v) if v else None
                    except ValueError:
                        print("not a number; unchanged")
                    if ground_mm is not None:
                        print(f"ground truth = {ground_mm} mm")
                elif key == ord("r"):
                    if captures:
                        print(f"removed {captures.pop()}")
                elif key == ord("h"):
                    show_hud = not show_hud
                elif key == ord("m"):
                    cmap_idx = (cmap_idx + 1) % len(COLORMAPS)
                    print(f"cmap: {COLORMAPS[cmap_idx][0]}")
                elif key == ord("v"):
                    if not args.save_video:
                        print("set --save-video to enable recording")
                    else:
                        recording = not recording
                        print(f"recording: {'ON' if recording else 'OFF'}")
                        if not recording and vw is not None:
                            vw.release()
                            vw = None
                            vw_size = None

            # ---- duration ----
            if args.duration and wall >= args.duration:
                break

    except KeyboardInterrupt:
        pass
    finally:
        if not args.headless:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass
        if vw is not None:
            vw.release()
            print(f"video -> {args.save_video}")
        depth.stop()
        if color:
            color.stop()

        if captures:
            save_csv(csv_path, captures)
            print(f"\n{len(captures)} captures -> {csv_path}")
            print_summary(captures)
        else:
            print("\nno captures recorded")

    return 0


if __name__ == "__main__":
    try:
        sys.exit(main() or 0)
    except KeyboardInterrupt:
        sys.exit(130)
