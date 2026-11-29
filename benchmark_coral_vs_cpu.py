#!/usr/bin/env python3
"""
benchmark_coral_vs_cpu.py

Compares Google Coral Edge TPU vs CPU for the MedPal detection/recognition
pipeline, and separately measures Orbbec Astra Pro depth accuracy
(indoor vs outdoor).

Modes
=====
  --mode detect   Face + body detection on a folder of captured images.
                  Reports FPS, detection rate, mean detection count.
  --mode recog    Same images, plus ArcFace + centroid-gallery classifier.
                  Reports recognition accuracy + mean confidence.
  --mode depth    Capture depth for N seconds at one or more distances,
                  report median / error / nonzero%.

Run examples
============
  # Detection only: Coral vs CPU on a folder of faces/bodies
  python3 benchmark_coral_vs_cpu.py --mode detect \
      --images ~/bench/images

  # Full recognition: images/<person>/*.jpg layout, or --person
  python3 benchmark_coral_vs_cpu.py --mode recog \
      --images ~/bench/faces --person Alice

  # Depth at 3 distances, indoor
  sudo systemctl stop medpal      # free the USB device first
  python3 benchmark_coral_vs_cpu.py --mode depth \
      --label indoor --distances 500,1000,1500 --duration 5

  # Depth outdoor (shade first, then direct sun)
  python3 benchmark_coral_vs_cpu.py --mode depth \
      --label outdoor --distances 500,1000,1500 --duration 5

Outputs: one CSV per run (bench_<mode>_<label>_<timestamp>.csv)
"""

import os, sys, time, csv, argparse, threading, pickle
from pathlib import Path
from statistics import mean, stdev

os.environ.setdefault("ORT_LOGGING_LEVEL", "3")
os.environ["OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS"] = "0"

import cv2
import numpy as np

sys.path.append('/home/medpal/pyorbbecsdk_v1/build')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# -------- optional dependencies --------
TFLITE_OK = False
CORAL_OK = False
try:
    from tflite_runtime.interpreter import Interpreter, load_delegate
    TFLITE_OK = True
    try:
        load_delegate('libedgetpu.so.1')
        CORAL_OK = True
    except Exception:
        pass
except ImportError:
    pass

try:
    from pyorbbecsdk import Pipeline, Config, OBSensorType, OBFormat
    ORBBEC_OK = True
except ImportError:
    ORBBEC_OK = False

try:
    from scrfd_detector import SCRFDDetector
    from arcface_embedder import ArcFaceEmbedder
    RECOG_DEPS_OK = True
except ImportError:
    RECOG_DEPS_OK = False

try:
    import config
except ImportError:
    config = None

def _cfg(name, default=None):
    return getattr(config, name, default) if config else default

DEFAULTS = {
    "face_model": _cfg("CORAL_FACE_DETECTION_MODEL"),
    "face_labels": _cfg("CORAL_FACE_LABELS"),
    "body_model": _cfg("CORAL_DETECTION_MODEL"),
    "body_labels": _cfg("CORAL_LABELS"),
    "face_conf":  _cfg("CONF_THRES", 0.50),
    "body_conf":  _cfg("BODY_CONF_THRES", 0.60),
    "arcface":    _cfg("ARCFACE_MODEL_PATH"),
    "scrfd":      _cfg("SCRFD_MODEL_PATH"),
    "svm":        _cfg("SVM_MODEL_PATH"),
    "face_thres": _cfg("FACE_SVM_CONFIDENCE_THRES", 0.55),
    "frame_w":    _cfg("FRAME_W", 640),
    "frame_h":    _cfg("FRAME_H", 480),
}

# -------- model helpers --------
def cpu_model_path(coral_path):
    if not coral_path:
        raise RuntimeError("model path not configured")
    cpu = coral_path.replace('_edgetpu', '')
    if not os.path.exists(cpu):
        raise FileNotFoundError(
            f"CPU version not found: {cpu}\n"
            f"Need both Coral and CPU files. Coral path was: {coral_path}")
    return cpu

# -------- Y16 depth profile (mirrors tracker) --------
def choose_depth_profile(profiles):
    y16 = None
    try:
        y16 = OBFormat.Y16
    except Exception:
        pass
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

# -------- detection wrapper --------
class Detector:
    """TFLite wrapper. use_coral toggles Edge TPU delegate."""
    def __init__(self, model_path, label_path, conf_thres, use_coral,
                 person_class_only=False):
        if not TFLITE_OK:
            raise RuntimeError("tflite_runtime not available")
        self.conf_thres = conf_thres
        self.person_class_only = person_class_only
        self.labels = []
        if label_path and os.path.exists(label_path):
            with open(label_path) as f:
                self.labels = [l.strip() for l in f.readlines()]
        self.person_idx = 0
        for i, n in enumerate(self.labels):
            if n.lower() == "person":
                self.person_idx = i
                break

        if use_coral:
            if not CORAL_OK:
                raise RuntimeError("Coral Edge TPU not available")
            dlg = load_delegate('libedgetpu.so.1')
            self.interp = Interpreter(model_path, experimental_delegates=[dlg])
            self.backend = "coral"
            self.model_path = model_path
        else:
            p = cpu_model_path(model_path)
            self.interp = Interpreter(p)
            self.backend = "cpu"
            self.model_path = p

        self.interp.allocate_tensors()
        self.in_det = self.interp.get_input_details()
        self.out_det = self.interp.get_output_details()
        self.in_shape = self.in_det[0]['shape']

    def infer(self, frame):
        h, w = frame.shape[:2]
        th, tw = self.in_shape[1], self.in_shape[2]
        resized = cv2.resize(frame, (tw, th))
        inp = np.expand_dims(resized, 0).astype(np.uint8)
        self.interp.set_tensor(self.in_det[0]['index'], inp)
        self.interp.invoke()
        boxes = self.interp.tensor(self.out_det[0]['index'])()
        classes = self.interp.tensor(self.out_det[1]['index'])()
        scores = self.interp.tensor(self.out_det[2]['index'])()
        out = []
        for i in range(int(scores[0].shape[0])):
            s = float(scores[0][i])
            if s < self.conf_thres:
                continue
            c = int(classes[0][i])
            if self.person_class_only and c != self.person_idx:
                continue
            y1, x1, y2, x2 = boxes[0][i]
            out.append((int(x1 * w), int(y1 * h),
                        int((x2 - x1) * w), int((y2 - y1) * h), s, c))
        return out

# -------- compact face recognizer --------
class FaceRecognizer:
    def __init__(self, model_path, thres):
        self.available = False
        self.thres = thres
        if not model_path or not os.path.exists(model_path):
            return
        try:
            with open(model_path, 'rb') as f:
                data = pickle.load(f)
        except Exception:
            return
        if data.get("model_type") != "centroid_gallery":
            return
        self.names = list(data["names"])
        self.centroids = np.asarray(data["centroids"], dtype=np.float32)
        self.galleries = [np.asarray(g, dtype=np.float32) for g in data["galleries"]]
        self.p10 = np.asarray(data["stats_p10"], dtype=np.float32)
        self.p50 = np.asarray(data["stats_p50"], dtype=np.float32)
        self.p90 = np.asarray(data["stats_p90"], dtype=np.float32)
        self.available = True

    def predict(self, emb, top_k=3):
        if not self.available or emb is None:
            return None, -1.0
        q = emb.astype(np.float32); q = q / (np.linalg.norm(q) + 1e-9)
        best, idx = -1.0, -1
        for i, (c, g) in enumerate(zip(self.centroids, self.galleries)):
            sc = float(c @ q); sims = g @ q
            k = min(top_k, len(sims))
            top = np.partition(sims, -k)[-k:]
            comb = 0.7 * float(top.mean()) + 0.3 * sc
            if comb > best:
                best, idx = comb, i
        if idx < 0:
            return None, -1.0
        name = self.names[idx]
        p10, p50, p90 = float(self.p10[idx]), float(self.p50[idx]), float(self.p90[idx])
        if best >= p50:
            conf = 0.75 + 0.20 * min(1.0, (best - p50) / max(p90 - p50, 1e-6))
        elif best >= p10:
            conf = 0.55 + 0.20 * (best - p10) / max(p50 - p10, 1e-6)
        else:
            conf = 0.55 * float(np.exp(-2.0 * (p10 - best) / max(p50 - p10, 1e-6)))
        return (name, conf) if conf >= self.thres else (None, conf)

# -------- depth capture --------
class DepthCapture:
    def __init__(self):
        if not ORBBEC_OK:
            raise RuntimeError("pyorbbecsdk not available")
        self.pipeline = Pipeline()
        self.cfg = Config()
        profiles = self.pipeline.get_stream_profile_list(OBSensorType.DEPTH_SENSOR)
        prof = choose_depth_profile(profiles)
        if prof is None:
            raise RuntimeError("no usable depth profile")
        self.cfg.enable_stream(prof)
        self.pipeline.start(self.cfg)
        self.latest = None
        self.frames_ok = 0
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
                    self.latest = data[:h*w].reshape(h, w).astype(np.float32)
                    self.frames_ok += 1
            except Exception:
                time.sleep(0.1)

    def read(self):
        return self.latest

    def stop(self):
        self.running = False
        try: self.thread.join(1.0)
        except Exception: pass
        try: self.pipeline.stop()
        except Exception: pass

# -------- image iteration --------
def list_images(root):
    root = Path(root)
    exts = {'.jpg', '.jpeg', '.png'}
    return sorted(p for p in root.rglob('*') if p.suffix.lower() in exts)

def build_labeled(images_root, default_person):
    root = Path(images_root)
    subs = [d for d in root.iterdir() if d.is_dir()]
    out = []
    if subs:
        for d in subs:
            for p in list_images(d):
                out.append((p, d.name))
    else:
        for p in list_images(root):
            out.append((p, default_person or "unknown"))
    return out

# -------- summary / csv --------
def print_summary(title, rows, keys):
    print(f"\n=== {title} ===")
    hdr = " ".join(f"{k:>14}" for k in keys)
    print(f"{'backend':<8} {hdr}")
    for r in rows:
        print(f"{r['backend']:<8} " +
              " ".join(f"{r[k]:>14.2f}" if isinstance(r[k], (int, float))
                       else f"{r[k]:>14}" for k in keys))

def write_csv(prefix, label, rows):
    ts = time.strftime("%Y%m%d_%H%M%S")
    fn = f"{prefix}_{label or 'run'}_{ts}.csv"
    if not rows: return
    with open(fn, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows: w.writerow(r)
    print(f"\nWrote {fn}")

# -------- benchmark: detection --------
def run_detect(args):
    imgs = list_images(args.images)
    if not imgs:
        print(f"no images in {args.images}"); return 1
    print(f"{len(imgs)} images")

    backends = []
    for name, coral in [("coral", True), ("cpu", False)]:
        try:
            d = Detector(args.face_model or DEFAULTS["face_model"],
                         args.face_labels or DEFAULTS["face_labels"],
                         args.face_conf, coral)
            backends.append((name, d))
        except Exception as e:
            print(f"[{name}] unavailable: {e}")
    if not backends:
        print("no usable backends"); return 1

    rows = []
    for name, det in backends:
        lat, cnt = [], []
        for i, p in enumerate(imgs):
            img = cv2.imread(str(p))
            if img is None: continue
            if i < 3: det.infer(img)              # warmup
            t0 = time.perf_counter()
            ds = det.infer(img)
            lat.append((time.perf_counter() - t0) * 1000)
            cnt.append(len(ds))
        if not lat:
            continue
        det_rate = sum(1 for c in cnt if c > 0) / len(cnt)
        rows.append(dict(
            backend=name, n=len(lat),
            fps=1000.0 / mean(lat),
            mean_ms=mean(lat),
            std_ms=stdev(lat) if len(lat) > 1 else 0.0,
            p50_ms=float(np.percentile(lat, 50)),
            p95_ms=float(np.percentile(lat, 95)),
            det_rate=det_rate * 100.0,
            avg_dets=mean(cnt),
        ))
    print_summary("Detection", rows,
                  ["fps", "mean_ms", "p50_ms", "p95_ms", "det_rate", "avg_dets"])
    write_csv("bench_detect", args.label, rows)
    return 0

# -------- benchmark: recognition --------
def run_recog(args):
    if not RECOG_DEPS_OK:
        print("ArcFace / SCRFD not importable"); return 1
    pairs = build_labeled(args.images, args.person)
    if not pairs:
        print(f"no images in {args.images}"); return 1
    print(f"{len(pairs)} labeled images")

    arc = ArcFaceEmbedder(args.arcface or DEFAULTS["arcface"])
    scrfd = SCRFDDetector(args.scrfd or DEFAULTS["scrfd"],
                          input_size=640, conf_thres=0.5, iou_thres=0.4)
    clf = FaceRecognizer(args.svm or DEFAULTS["svm"], DEFAULTS["face_thres"])
    if not clf.available:
        print("classifier not loaded -- train first (train_face_svm.py)")
        return 1

    rows = []
    for backend_name, coral in [("coral", True), ("cpu", False)]:
        try:
            det = Detector(args.face_model or DEFAULTS["face_model"],
                           args.face_labels or DEFAULTS["face_labels"],
                           args.face_conf, coral)
        except Exception as e:
            print(f"[{backend_name}] unavailable: {e}"); continue

        correct = total = missed = 0
        confs = []
        lat = []
        for i, (p, expected) in enumerate(pairs):
            img = cv2.imread(str(p))
            if img is None: continue
            if i < 3: det.infer(img)
            t0 = time.perf_counter()
            faces = det.infer(img)
            if not faces:
                lat.append((time.perf_counter() - t0) * 1000)
                missed += 1; total += 1
                continue
            # largest face
            fx, fy, fw, fh, _, _ = max(faces, key=lambda f: f[2] * f[3])
            fx = max(0, fx); fy = max(0, fy)
            crop = img[fy:fy + fh, fx:fx + fw]
            if crop.size == 0:
                lat.append((time.perf_counter() - t0) * 1000)
                missed += 1; total += 1
                continue
            # SCRFD landmarks within a padded region
            pad = int(0.25 * max(fw, fh))
            rx1 = max(0, fx - pad); ry1 = max(0, fy - pad)
            rx2 = min(img.shape[1], fx + fw + pad)
            ry2 = min(img.shape[0], fy + fh + pad)
            region = img[ry1:ry2, rx1:rx2]
            dets = scrfd.infer(region) if region.size else []
            emb = None
            if dets:
                cx, cy = (rx2 - rx1) / 2.0, (ry2 - ry1) / 2.0
                def dist(d):
                    dx, dy, dw, dh, _, _ = d
                    return ((dx + dw/2 - cx)**2 + (dy + dh/2 - cy)**2)
                _, _, _, _, _, lm = min(dets, key=dist)
                lm = lm.copy().astype(np.float32)
                lm[:, 0] += rx1 - fx
                lm[:, 1] += ry1 - fy
                try:
                    emb = arc.embed(crop, landmarks=lm)
                except ValueError:
                    emb = None
            name, conf = clf.predict(emb) if emb is not None else (None, -1.0)
            total += 1
            if name is not None and name.lower() == expected.lower():
                correct += 1
                confs.append(conf)
            lat.append((time.perf_counter() - t0) * 1000)

        if total == 0:
            continue
        rows.append(dict(
            backend=backend_name, n=total,
            fps=1000.0 / mean(lat),
            mean_ms=mean(lat),
            p50_ms=float(np.percentile(lat, 50)),
            p95_ms=float(np.percentile(lat, 95)),
            recognition_acc=100.0 * correct / total,
            missed=missed,
            mean_conf=mean(confs) * 100.0 if confs else 0.0,
        ))
    print_summary("Recognition", rows,
                  ["fps", "mean_ms", "p50_ms", "p95_ms",
                   "recognition_acc", "missed", "mean_conf"])
    write_csv("bench_recog", args.label, rows)
    return 0

# -------- benchmark: depth --------
def run_depth(args):
    if not ORBBEC_OK:
        print("pyorbbecsdk not available"); return 1
    print("Checking for other users of the camera...")
    print("If 'medpal' is running, stop it first: sudo systemctl stop medpal")
    if not args.no_prompt:
        input("Press Enter to continue...")

    try:
        cap = DepthCapture()
    except Exception as e:
        print(f"depth pipeline failed: {e}"); return 1
    time.sleep(1.0)  # let a few frames arrive

    rows = []
    try:
        for dist_mm in args.distances:
            if not args.no_prompt:
                input(f"\nPlace flat target at {dist_mm} mm. Press Enter...")
            else:
                time.sleep(1.0)
            print(f"  capturing {args.duration:.1f}s at {dist_mm} mm...")
            frames = []
            t0 = time.time()
            while time.time() - t0 < args.duration:
                d = cap.read()
                if d is not None:
                    frames.append(d.copy())
                time.sleep(0.05)
            if not frames:
                print("  no frames captured"); continue
            med = np.median(np.stack(frames), axis=0)
            h, w = med.shape
            cx, cy = w // 2, h // 2
            roi = med[max(0, cy - 15):cy + 16, max(0, cx - 15):cx + 16]
            vals = roi[roi > 0]
            if vals.size == 0:
                print("  ROI all zero -- target not reflecting / too close")
                continue
            median_mm = float(np.median(vals))
            row = dict(
                label=args.label or "run",
                distance_mm=dist_mm,
                frames=len(frames),
                roi_median_mm=median_mm,
                roi_mean_mm=float(vals.mean()),
                roi_std_mm=float(vals.std()),
                roi_min_mm=float(vals.min()),
                roi_max_mm=float(vals.max()),
                error_mm=median_mm - dist_mm,
                abs_error_mm=abs(median_mm - dist_mm),
                nonzero_pct=100.0 * float((roi > 0).sum()) / roi.size,
                fullframe_nonzero_pct=100.0 * float((med > 0).sum()) / med.size,
            )
            rows.append(row)
            print(f"  → median={median_mm:.0f}mm  "
                  f"err={row['error_mm']:+.0f}mm  "
                  f"std={row['roi_std_mm']:.1f}mm  "
                  f"nz={row['nonzero_pct']:.1f}%")

        if rows:
            print(f"\n=== Depth ({args.label or 'run'}) ===")
            print(f"{'target':>8} {'median':>8} {'err':>8} {'|err|':>8} "
                  f"{'std':>8} {'nz%':>8}")
            for r in rows:
                print(f"{r['distance_mm']:>8} {r['roi_median_mm']:>8.0f} "
                      f"{r['error_mm']:>+8.0f} {r['abs_error_mm']:>8.0f} "
                      f"{r['roi_std_mm']:>8.1f} {r['nonzero_pct']:>8.1f}")
            mae = mean(r['abs_error_mm'] for r in rows)
            print(f"\nMAE: {mae:.1f} mm  across {len(rows)} distances")
            write_csv("bench_depth", args.label, rows)
    finally:
        cap.stop()
    return 0

# -------- CLI --------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["detect", "recog", "depth"], required=True)
    ap.add_argument("--images", help="folder of captured images")
    ap.add_argument("--person", help="expected name for all images "
                                     "(or use images/<person>/*.jpg)")
    ap.add_argument("--label", help="label for CSV (e.g. indoor / outdoor)")
    ap.add_argument("--face-model", default=None)
    ap.add_argument("--face-labels", default=None)
    ap.add_argument("--face-conf", type=float, default=DEFAULTS["face_conf"])
    ap.add_argument("--arcface", default=None)
    ap.add_argument("--scrfd", default=None)
    ap.add_argument("--svm", default=None)
    ap.add_argument("--distances", default="500,1000,1500",
                    help="comma-separated mm for depth mode")
    ap.add_argument("--duration", type=float, default=5.0)
    ap.add_argument("--no-prompt", action="store_true",
                    help="depth mode: don't wait for Enter between distances")
    args = ap.parse_args()

    if args.distances:
        args.distances = [int(d.strip()) for d in args.distances.split(",")]

    if args.mode in ("detect", "recog") and not args.images:
        ap.error("--images required for detect/recog")

    if args.mode == "detect":
        sys.exit(run_detect(args))
    if args.mode == "recog":
        sys.exit(run_recog(args))
    if args.mode == "depth":
        sys.exit(run_depth(args))

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\ninterrupted")
        sys.exit(130)