#!/usr/bin/env python3
"""
bench_coral.py -- Coral Edge TPU benchmark with live feedback.

Runs face + body detection (and optional ArcFace recognition) on the
Coral delegate. Modes:

  --live              camera stream with FPS / latency HUD
  --live-recog        same, plus name + confidence per face
  --images FOLDER     offline benchmark on a folder of captured images

Extras:
  --duration N        (live) auto-quit after N seconds
  --show              (images) show annotated frames in a window
  --save-annotated D  (images/live) write annotated JPEGs to D

Examples:
  python3 bench_coral.py --live
  python3 bench_coral.py --live-recog --duration 30
  python3 bench_coral.py --images ~/bench/images --save-annotated ~/bench/out
"""

import os, sys, time, csv, argparse, pickle
from pathlib import Path
from collections import deque
from statistics import mean, stdev

os.environ.setdefault("ORT_LOGGING_LEVEL", "3")
import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ---------------- tflite (CPU) ----------------
try:
    from tflite_runtime.interpreter import Interpreter
    print("[cpu] tflite_runtime loaded (no delegate)")
except Exception as e:
    print(f"FATAL: tflite_runtime not available: {e}")
    sys.exit(1)
_DELEGATE = None

try:
    from scrfd_detector import SCRFDDetector
    from arcface_embedder import ArcFaceEmbedder
    RECOG_DEPS = True
except ImportError as e:
    print(f"WARNING: recognition deps missing: {e}")
    RECOG_DEPS = False

import config
def _cfg(n, d=None): return getattr(config, n, d)

FACE_MODEL = _cfg("CORAL_FACE_DETECTION_MODEL")
FACE_LABELS = _cfg("CORAL_FACE_LABELS")
BODY_MODEL  = _cfg("CORAL_DETECTION_MODEL")
BODY_LABELS = _cfg("CORAL_LABELS")
ARCFACE     = _cfg("ARCFACE_MODEL_PATH")
SCRFD_PATH  = _cfg("SCRFD_MODEL_PATH")
SVM_PATH    = _cfg("SVM_MODEL_PATH")
FACE_THRES  = _cfg("FACE_SVM_CONFIDENCE_THRES", 0.55)
FRAME_W     = _cfg("FRAME_W", 640)
FRAME_H     = _cfg("FRAME_H", 480)

def _scrfd_in():
    v = _cfg("SCRFD_INPUT_SIZE", (640, 640))
    return (v, v) if isinstance(v, int) else v

BACKEND_TAG = "CPU"
BACKEND_COLOR = (0, 165, 255)

# ---------------- Detector ----------------
class Detector:
    def __init__(self, model_path, label_path, conf, person_only=False):
        self.conf = conf
        self.person_only = person_only
        self.labels = []
        if label_path and os.path.exists(label_path):
            with open(label_path) as f:
                self.labels = [l.strip() for l in f.readlines()]
        self.person_idx = 0
        for i, n in enumerate(self.labels):
            if n.lower() == "person":
                self.person_idx = i
                break
        # Prefer a CPU-optimised model; fall back to the _edgetpu file
        # loaded WITHOUT the delegate. The edgetpu file still contains
        # CPU kernels for every op, so this is a valid CPU baseline.
        cpu_path = model_path.replace('_edgetpu', '')
        if os.path.exists(cpu_path):
            self.interp = Interpreter(cpu_path)
            print(f"[cpu] using {os.path.basename(cpu_path)}")
        elif os.path.exists(model_path):
            self.interp = Interpreter(model_path)
            print(f"[cpu] no CPU twin for "
                  f"{os.path.basename(model_path)}; "
                  f"running _edgetpu file without delegate")
        else:
            raise FileNotFoundError(
                f"neither {cpu_path} nor {model_path} exists")
        self.interp.allocate_tensors()
        self.in_det = self.interp.get_input_details()
        self.out_det = self.interp.get_output_details()
        self.in_shape = self.in_det[0]['shape']

    def infer(self, frame):
        h, w = frame.shape[:2]
        th, tw = self.in_shape[1], self.in_shape[2]
        r = cv2.resize(frame, (tw, th))
        inp = np.expand_dims(r, 0).astype(np.uint8)
        self.interp.set_tensor(self.in_det[0]['index'], inp)
        self.interp.invoke()
        boxes   = self.interp.tensor(self.out_det[0]['index'])()
        classes = self.interp.tensor(self.out_det[1]['index'])()
        scores  = self.interp.tensor(self.out_det[2]['index'])()
        out = []
        for i in range(int(scores[0].shape[0])):
            s = float(scores[0][i])
            if s < self.conf: continue
            c = int(classes[0][i])
            if self.person_only and c != self.person_idx: continue
            y1, x1, y2, x2 = boxes[0][i]
            out.append((int(x1*w), int(y1*h),
                        int((x2-x1)*w), int((y2-y1)*h), s, c))
        return out

# ---------------- FaceRecognizer ----------------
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
        self.galleries = [np.asarray(g, dtype=np.float32)
                          for g in data["galleries"]]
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
            sc = float(c @ q)
            sims = g @ q
            k = min(top_k, len(sims))
            top = np.partition(sims, -k)[-k:]
            comb = 0.7 * float(top.mean()) + 0.3 * sc
            if comb > best:
                best, idx = comb, i
        if idx < 0:
            return None, -1.0
        name = self.names[idx]
        p10, p50, p90 = (float(self.p10[idx]), float(self.p50[idx]),
                         float(self.p90[idx]))
        if best >= p50:
            conf = 0.75 + 0.20 * min(1.0, (best - p50) / max(p90 - p50, 1e-6))
        elif best >= p10:
            conf = 0.55 + 0.20 * (best - p10) / max(p50 - p10, 1e-6)
        else:
            conf = 0.55 * float(np.exp(-2.0 * (p10 - best) /
                                       max(p50 - p10, 1e-6)))
        return (name, conf) if conf >= self.thres else (None, conf)

# ---------------- helpers ----------------
def open_cam():
    for idx in (1, 0, 2, 3):
        cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
            print(f"[camera] /dev/video{idx}  "
                  f"{int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
                  f"{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}")
            return cap, idx
        cap.release()
    raise RuntimeError("no camera found -- is medpal running?")

def put(img, text, pos, color=(255, 255, 255), scale=0.55, thick=2):
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX,
                scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX,
                scale, color, thick, cv2.LINE_AA)

def draw_faces(img, faces, labels=None, person_idx=0,
               color=(0, 255, 0), recog=None, show_class=True):
    for i, d in enumerate(faces):
        x, y, w, h, s, c = d
        cv2.rectangle(img, (x, y), (x+w, y+h), color, 2)
        if recog and i in recog and recog[i][0]:
            nm, cf = recog[i]
            tag = f"{nm} {cf*100:.0f}%"
            put(img, tag, (x, max(16, y-8)), (0, 255, 255), 0.6, 2)
        else:
            tag = f"{s:.2f}"
            if show_class and labels and 0 <= c < len(labels) and c != person_idx:
                tag = f"{labels[c]} {s:.2f}"
            put(img, tag, (x, max(16, y-8)), color, 0.5, 2)

def draw_bodies(img, bodies, color=(255, 128, 0)):
    for (x, y, w, h, s, _c) in bodies:
        cv2.rectangle(img, (x, y), (x+w, y+h), color, 2)
        put(img, f"person {s:.2f}", (x, max(16, y-8)), color, 0.5, 2)

def run_recognition(frame, faces, arc, scrfd, clf):
    out = {}
    if arc is None:
        return out
    for i, (fx, fy, fw, fh, _fs, _fc) in enumerate(faces):
        fx = max(0, fx); fy = max(0, fy)
        crop = frame[fy:fy+fh, fx:fx+fw]
        if crop.size == 0: continue
        pad = int(0.25 * max(fw, fh))
        rx1 = max(0, fx-pad); ry1 = max(0, fy-pad)
        rx2 = min(frame.shape[1], fx+fw+pad)
        ry2 = min(frame.shape[0], fy+fh+pad)
        reg = frame[ry1:ry2, rx1:rx2]
        dets = scrfd.infer(reg) if reg.size else []
        if not dets: continue
        cx, cy = (rx2-rx1)/2, (ry2-ry1)/2
        def _d(dd):
            dx, dy, dw, dh, _, _ = dd
            return ((dx+dw/2-cx)**2 + (dy+dh/2-cy)**2)
        _, _, _, _, _, lm = min(dets, key=_d)
        lm = lm.copy().astype(np.float32)
        lm[:, 0] += rx1 - fx
        lm[:, 1] += ry1 - fy
        try:
            emb = arc.embed(crop, landmarks=lm)
        except ValueError:
            continue
        nm, cf = clf.predict(emb)
        out[i] = (nm, cf)
    return out

# ---------------- live mode ----------------
def run_live(args):
    cap, _ = open_cam()
    face_det = Detector(FACE_MODEL, FACE_LABELS, 0.5)
    body_det = Detector(BODY_MODEL, BODY_LABELS, 0.6, person_only=True)

    arc = scrfd = clf = None
    if args.live_recog:
        if not RECOG_DEPS:
            print("recognition deps not available"); cap.release(); return 1
        arc = ArcFaceEmbedder(ARCFACE)
        scrfd = SCRFDDetector(SCRFD_PATH, input_size=_scrfd_in(),
                              conf_thres=0.5, iou_thres=0.4)
        clf = FaceRecognizer(SVM_PATH, FACE_THRES)
        if not clf.available:
            print("classifier not loaded -- recognition disabled")
            arc = scrfd = clf = None

    save_dir = args.save_annotated
    if save_dir: os.makedirs(save_dir, exist_ok=True)

    win = f"bench_{BACKEND_TAG.lower()}"
    print(f"Live. Window: '{win}'. q=quit.")
    frame_times = deque(maxlen=30)
    face_times = deque(maxlen=30)
    body_times = deque(maxlen=30)
    frames, saved = 0, 0
    t_start = time.time()
    last_pause = time.time()

    for _ in range(10):
        cap.read()

    try:
        while True:
            ret, frame = cap.read()
            if not ret: continue
            frames += 1

            t0 = time.perf_counter()
            faces = face_det.infer(frame)
            face_ms = (time.perf_counter() - t0) * 1000
            face_times.append(face_ms)

            t0 = time.perf_counter()
            bodies = body_det.infer(frame)
            body_ms = (time.perf_counter() - t0) * 1000
            body_times.append(body_ms)

            recog = (run_recognition(frame, faces, arc, scrfd, clf)
                     if arc else {})

            now = time.time()
            frame_times.append(now)
            if len(frame_times) > 1:
                span = frame_times[-1] - frame_times[0]
                fps = (len(frame_times) - 1) / span if span > 0 else 0
            else:
                fps = 0

            vis = frame.copy()
            draw_bodies(vis, bodies)
            draw_faces(vis, faces, labels=face_det.labels,
                       recog=recog)

            f_avg = mean(face_times) if face_times else 0
            b_avg = mean(body_times) if body_times else 0
            put(vis, f"{BACKEND_TAG}  {fps:5.1f} FPS", (10, 30),
                BACKEND_COLOR, 0.8, 2)
            put(vis, f"face: {f_avg:5.1f}ms  ({face_ms:5.1f})", (10, 58),
                (200, 200, 200), 0.55, 1)
            put(vis, f"body: {b_avg:5.1f}ms  ({body_ms:5.1f})", (10, 82),
                (200, 200, 200), 0.55, 1)
            put(vis, f"det: {len(faces)} face  {len(bodies)} body",
                (10, 106), (200, 200, 200), 0.55, 1)
            if args.duration:
                remain = max(0, args.duration - (now - t_start))
                put(vis, f"auto-quit in {remain:4.1f}s",
                    (10, 130), (255, 200, 0), 0.55, 1)

            if save_dir and (now - last_pause) >= 0.5:
                last_pause = now
                fn = os.path.join(save_dir,
                                  f"live_{saved:05d}.jpg")
                cv2.imwrite(fn, vis)
                saved += 1

            try:
                cv2.imshow(win, vis)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            except cv2.error as e:
                print(f"display failed: {e} -- use --save-annotated")
                break

            if args.duration and (now - t_start) >= args.duration:
                break

        # summary
        wall = time.time() - t_start
        print(f"\n=== {BACKEND_TAG} live summary ===")
        print(f"  frames:          {frames}")
        print(f"  wall:            {wall:.1f}s")
        print(f"  wall fps:        {frames / wall:.2f}")
        if face_times:
            print(f"  face mean/p95:   {mean(face_times):.2f} / "
                  f"{np.percentile(face_times, 95):.2f} ms")
        if body_times:
            print(f"  body mean/p95:   {mean(body_times):.2f} / "
                  f"{np.percentile(body_times, 95):.2f} ms")
        if saved:
            print(f"  saved:           {saved} frames → {save_dir}")

        ts = time.strftime("%Y%m%d_%H%M%S")
        fn = f"bench_live_{BACKEND_TAG.lower()}_{ts}.csv"
        with open(fn, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["backend", "frames", "wall_s", "wall_fps",
                        "face_mean_ms", "face_p95_ms",
                        "body_mean_ms", "body_p95_ms"])
            w.writerow([BACKEND_TAG, frames, f"{wall:.2f}",
                        f"{frames/wall:.2f}",
                        f"{mean(face_times):.2f}" if face_times else "",
                        f"{np.percentile(face_times,95):.2f}" if face_times else "",
                        f"{mean(body_times):.2f}" if body_times else "",
                        f"{np.percentile(body_times,95):.2f}" if body_times else ""])
        print(f"  wrote            {fn}")
    finally:
        cap.release()
        try: cv2.destroyAllWindows()
        except Exception: pass
    return 0

# ---------------- images mode ----------------
def list_images(root):
    root = Path(root)
    return sorted(p for p in root.rglob("*")
                  if p.suffix.lower() in ('.jpg', '.jpeg', '.png'))

def run_images(args):
    imgs = list_images(args.images)
    if not imgs:
        print(f"no images in {args.images}"); return 1
    print(f"{len(imgs)} images")

    face_det = Detector(FACE_MODEL, FACE_LABELS, 0.5)
    body_det = Detector(BODY_MODEL, BODY_LABELS, 0.6, person_only=True)

    save_dir = args.save_annotated
    if save_dir: os.makedirs(save_dir, exist_ok=True)

    face_lat, body_lat, face_cnt, body_cnt = [], [], [], []
    for i, p in enumerate(imgs):
        img = cv2.imread(str(p))
        if img is None: continue
        if i < 3:  # warmup
            face_det.infer(img); body_det.infer(img)

        t0 = time.perf_counter()
        faces = face_det.infer(img)
        face_lat.append((time.perf_counter() - t0) * 1000)
        face_cnt.append(len(faces))

        t0 = time.perf_counter()
        bodies = body_det.infer(img)
        body_lat.append((time.perf_counter() - t0) * 1000)
        body_cnt.append(len(bodies))

        if save_dir or args.show:
            vis = img.copy()
            draw_bodies(vis, bodies)
            draw_faces(vis, faces, labels=face_det.labels)
            put(vis, f"{BACKEND_TAG}  face {face_lat[-1]:.1f}ms  "
                     f"body {body_lat[-1]:.1f}ms",
                (10, 30), BACKEND_COLOR, 0.7, 2)
            if save_dir:
                cv2.imwrite(os.path.join(save_dir, p.name), vis)
            if args.show:
                try:
                    cv2.imshow("benchmark", vis)
                    if cv2.waitKey(1) & 0xFF == ord('q'): break
                except cv2.error: args.show = False

    if not face_lat:
        print("no images processed"); return 1

    det_rate_f = 100.0 * sum(1 for c in face_cnt if c > 0) / len(face_cnt)
    det_rate_b = 100.0 * sum(1 for c in body_cnt if c > 0) / len(body_cnt)
    total_ms = [f + b for f, b in zip(face_lat, body_lat)]

    print(f"\n=== {BACKEND_TAG} images ({len(face_lat)} frames) ===")
    print(f"  face   mean {mean(face_lat):6.2f}ms   "
          f"p95 {np.percentile(face_lat, 95):6.2f}ms   "
          f"det {det_rate_f:5.1f}%")
    print(f"  body   mean {mean(body_lat):6.2f}ms   "
          f"p95 {np.percentile(body_lat, 95):6.2f}ms   "
          f"det {det_rate_b:5.1f}%")
    print(f"  both   mean {mean(total_ms):6.2f}ms   "
          f"~{1000.0/mean(total_ms):.1f} fps ceiling")

    ts = time.strftime("%Y%m%d_%H%M%S")
    fn = f"bench_images_{BACKEND_TAG.lower()}_{ts}.csv"
    with open(fn, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["backend", "n", "face_mean_ms", "face_p95_ms",
                    "body_mean_ms", "body_p95_ms",
                    "face_det_rate", "body_det_rate",
                    "combined_fps_ceiling"])
        w.writerow([BACKEND_TAG, len(face_lat),
                    f"{mean(face_lat):.2f}",
                    f"{np.percentile(face_lat,95):.2f}",
                    f"{mean(body_lat):.2f}",
                    f"{np.percentile(body_lat,95):.2f}",
                    f"{det_rate_f:.2f}", f"{det_rate_b:.2f}",
                    f"{1000.0/mean(total_ms):.2f}"])
    print(f"  wrote {fn}")
    return 0

# ---------------- main ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--live-recog", action="store_true")
    ap.add_argument("--images")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--save-annotated", default=None)
    ap.add_argument("--duration", type=float, default=0)
    args = ap.parse_args()

    if args.live or args.live_recog:
        return run_live(args)
    if args.images:
        return run_images(args)
    ap.error("pick one of: --live / --live-recog / --images FOLDER")

if __name__ == "__main__":
    try:
        sys.exit(main() or 0)
    except KeyboardInterrupt:
        print("\ninterrupted")
        sys.exit(130)
