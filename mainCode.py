#!/usr/bin/env python3
"""
mainCode.py -- MedPal Mecanum Follow Tracker
"""
import os
import sys
import signal

os.environ.setdefault("ORT_LOGGING_LEVEL", "3")
os.environ["OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS"] = "0"

import cv2
import numpy as np
import pickle
import argparse
import time
import threading
import shutil
import math
import heapq
import subprocess

sys.path.append('/home/medpal/pyorbbecsdk_v1/build')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    from pyorbbecsdk import Pipeline, Config, OBSensorType, OBFormat
    USE_ORBBEC_DEPTH = True
except ImportError:
    USE_ORBBEC_DEPTH = False

CORAL_AVAILABLE = False
CORAL_EDGETPU = False
try:
    from tflite_runtime.interpreter import Interpreter, load_delegate
    CORAL_AVAILABLE = True
    try:
        _test_delegate = load_delegate('libedgetpu.so.1')
        CORAL_EDGETPU = True
        print("Coral Edge TPU delegate loaded successfully")
    except Exception as e:
        print(f"Coral Edge TPU delegate unavailable: {e}")
except ImportError:
    print("tflite_runtime not installed.")

PYCORAL_AVAILABLE = False
try:
    from pycoral.adapters import common as pycoral_common, detect as pycoral_detect
    from pycoral.utils.edgetpu import make_interpreter as pycoral_make_interpreter
    PYCORAL_AVAILABLE = True
    print("PyCoral available")
except ImportError:
    print("PyCoral not installed.")

ONNX_AVAILABLE = False
try:
    import onnxruntime as ort
    ONNX_AVAILABLE = True
    print("onnxruntime available")
except ImportError:
    print("onnxruntime not installed.")

import config
from serial_motors import SerialMotors
from scrfd_detector import SCRFDDetector
from arcface_embedder import ArcFaceEmbedder
from path_planner import PathPlanner
try:
    from alert_system import MedPalAlertSystem
    ALERTS_AVAILABLE = True
except ImportError:
    ALERTS_AVAILABLE = False

from clothing_signature import (
    extract_clothing_signature,
    compare_signatures,
    update_reference_signature,
)

from shared import command_queue, state, frame_lock, frame_holder
from web_server import (start_web_server, set_motors_instance,
                        on_rfid_enrolled, on_rfid_timeout,
                        _load_rfid_persons, _load_auth_uids)


SHOW_LOCAL = False
_stop_event = threading.Event()

def _install_signal_handlers():
    def _handler(signum, frame):
        name = {signal.SIGINT: "SIGINT", signal.SIGTERM: "SIGTERM", signal.SIGHUP: "SIGHUP"}.get(signum, str(signum))
        print(f"\n[signal] {name} received -- shutting down")
        _stop_event.set()
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        try: signal.signal(sig, _handler)
        except Exception: pass

_touch_state = {"servo_open": False, "last_toggle_t": 0.0, "debounce_s": 1.0}

def _choose_depth_profile(profiles):
    y16_const = None
    try: y16_const = OBFormat.Y16
    except Exception: pass
    if y16_const is not None:
        for w, h, fps in [(320, 240, 15), (320, 240, 30), (640, 480, 15), (640, 480, 30)]:
            try:
                vp = profiles.get_video_stream_profile(w, h, y16_const, fps)
                return vp, (w, h, fps), y16_const
            except Exception: continue
    try: n = profiles.get_count()
    except Exception: n = 0
    y16_candidate = None; any_candidate = None
    for i in range(n):
        try:
            pr = profiles.get_stream_profile_by_index(i)
            vp = pr.as_video_stream_profile()
            fmt = vp.get_format()
            w, h = vp.get_width(), vp.get_height()
            fps = vp.get_fps()
            is_y16 = (fmt == y16_const) if y16_const else False
            if is_y16 and y16_candidate is None: y16_candidate = (vp, (w, h, fps), fmt)
            if any_candidate is None: any_candidate = (vp, (w, h, fps), fmt)
        except Exception: continue
    if y16_candidate: return y16_candidate
    if any_candidate: return any_candidate
    try:
        vp = profiles.get_default_video_stream_profile()
        vp = vp.as_video_stream_profile()
        return vp, (vp.get_width(), vp.get_height(), vp.get_fps()), vp.get_format()
    except Exception: return None, None, None

class Camera:
    def __init__(self):
        self.color_cap = None
        for idx in [1, 0, 2]:
            self.color_cap = cv2.VideoCapture(idx)
            if self.color_cap.isOpened(): break
            self.color_cap.release()
        if self.color_cap is None or not self.color_cap.isOpened():
            raise RuntimeError("Cannot open color camera")
        self.color_cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_W)
        self.color_cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_H)
        
        self.color_frame = None; self.depth_frame = None
        self.color_running = True; self.depth_running = False
        self.use_orbbec_depth = False
        self.depth_frames_ok = 0; self.depth_frames_err = 0
        self.depth_no_frames = 0; self.depth_last_error = None

        self.color_thread = threading.Thread(target=self._color_capture, daemon=True)
        self.color_thread.start()

        if USE_ORBBEC_DEPTH:
            try:
                self.depth_pipeline = Pipeline()
                self.depth_config = Config()
                profiles = self.depth_pipeline.get_stream_profile_list(OBSensorType.DEPTH_SENSOR)
                self.depth_profile, geom, fmt = _choose_depth_profile(profiles)
                if self.depth_profile is None:
                    self.use_orbbec_depth = False
                else:
                    print(f"[camera] depth: {geom[0]}x{geom[1]}@{geom[2]}")
                    state["depth_resolution"] = f"{geom[0]}x{geom[1]}@{geom[2]}"
                    self.depth_config.enable_stream(self.depth_profile)
                    self.depth_pipeline.start(self.depth_config)
                    self.depth_running = True
                    self.depth_thread = threading.Thread(target=self._depth_capture, daemon=True)
                    self.depth_thread.start()
                    self.use_orbbec_depth = True
            except Exception as e:
                print(f"Depth pipeline unavailable: {e}")
                self.use_orbbec_depth = False

    def _color_capture(self):
        while self.color_running:
            ret, frame = self.color_cap.read()
            if ret: self.color_frame = frame
            time.sleep(0.01)

    def _depth_capture(self):
        while self.depth_running:
            try:
                frames = self.depth_pipeline.wait_for_frames(1000)
                if not frames: self.depth_no_frames += 1; continue
                df = frames.get_depth_frame()
                if not df: self.depth_no_frames += 1; continue
                w, h = df.get_width(), df.get_height()
                data = np.frombuffer(df.get_data(), dtype=np.uint16)
                if data.size >= h * w:
                    self.depth_frame = data[: h * w].reshape(h, w).astype(np.float32)
                    self.depth_frames_ok += 1
            except Exception as e:
                self.depth_frames_err += 1
                self.depth_last_error = str(e)
                time.sleep(0.1)

    def read_color(self): return self.color_frame
    def read_depth(self): return self.depth_frame
    
    def stop(self):
        self.color_running = False
        try: self.color_thread.join(timeout=1.0)
        except Exception: pass
        self.color_cap.release()
        if self.use_orbbec_depth:
            self.depth_running = False
            try: self.depth_thread.join(timeout=1.0)
            except Exception: pass
            try: self.depth_pipeline.stop()
            except Exception: pass

class FaceDetector:
    def __init__(self, model_path, label_path=None):
        self.labels = []
        if label_path and os.path.exists(label_path):
            with open(label_path) as f: self.labels = [l.strip() for l in f.readlines()]
        self.mode = None; self.engine = None; self.interpreter = None
        if PYCORAL_AVAILABLE:
            try:
                self.engine = pycoral_make_interpreter(model_path)
                self.engine.allocate_tensors()
                self.mode = "pycoral"
                return
            except Exception: pass
        if CORAL_EDGETPU:
            delegate = load_delegate('libedgetpu.so.1')
            self.interpreter = Interpreter(model_path, experimental_delegates=[delegate])
        else:
            cpu_path = model_path.replace('_edgetpu', '')
            self.interpreter = Interpreter(cpu_path)
        self.interpreter.allocate_tensors()
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()
        self.input_shape = self.input_details[0]['shape']
        self.mode = "tflite_runtime"

    def infer(self, frame):
        if self.mode == "pycoral":
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            inp_h, inp_w = pycoral_common.input_size(self.engine)
            pycoral_common.set_input(self.engine, cv2.resize(rgb, (inp_w, inp_h)))
            self.engine.invoke()
            h, w = frame.shape[:2]
            sx, sy = w / inp_w, h / inp_h
            return [(int(o.bbox.xmin*sx), int(o.bbox.ymin*sy), int((o.bbox.xmax-o.bbox.xmin)*sx), int((o.bbox.ymax-o.bbox.ymin)*sy), float(o.score)) for o in pycoral_detect.get_objects(self.engine, score_threshold=config.CONF_THRES)]
        else:
            h, w = frame.shape[:2]
            target_h, target_w = self.input_shape[1], self.input_shape[2]
            input_data = np.expand_dims(cv2.resize(frame, (target_w, target_h)), axis=0).astype(np.uint8)
            self.interpreter.set_tensor(self.input_details[0]['index'], input_data)
            self.interpreter.invoke()
            boxes = self.interpreter.tensor(self.output_details[0]['index'])()
            scores = self.interpreter.tensor(self.output_details[2]['index'])()
            results = []
            for i in range(int(scores[0].shape[0])):
                score = float(scores[0][i])
                if score < config.CONF_THRES: continue
                y1, x1, y2, x2 = boxes[0][i]
                results.append((int(x1*w), int(y1*h), int((x2-x1)*w), int((y2-y1)*h), score))
            return results

class BodyDetector(FaceDetector):
    pass

class BodyReID:
    def __init__(self, model_path):
        self.session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.input_h, self.input_w = 256, 128
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def embed(self, body_crop):
        if body_crop is None or body_crop.size == 0: return None
        img = cv2.resize(body_crop, (self.input_w, self.input_h))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        img = (img - self.mean) / self.std
        img = np.transpose(img, (2, 0, 1))
        img = np.expand_dims(img, 0).astype(np.float32)
        try:
            out = self.session.run(None, {self.input_name: img})[0]
            vec = out.flatten().astype(np.float32)
            return vec / (np.linalg.norm(vec) + 1e-9)
        except Exception: return None

class FaceRecognizer:
    def __init__(self, model_path):
        self.available = False
        if not os.path.exists(model_path): return
        try:
            with open(model_path, "rb") as f: data = pickle.load(f)
            self.names = list(data["names"])
            self.centroids = np.asarray(data["centroids"], dtype=np.float32)
            self.galleries = [np.asarray(g, dtype=np.float32) for g in data["galleries"]]
            self.p10 = np.asarray(data["stats_p10"], dtype=np.float32)
            self.p50 = np.asarray(data["stats_p50"], dtype=np.float32)
            self.p90 = np.asarray(data["stats_p90"], dtype=np.float32)
            self.available = True
        except Exception: pass

    def predict(self, embedding):
        if not self.available or embedding is None: return None, -1.0
        q = embedding.astype(np.float32)
        q = q / (np.linalg.norm(q) + 1e-9)
        best, idx = -1.0, -1
        for i, (cent, gal) in enumerate(zip(self.centroids, self.galleries)):
            sims = gal @ q
            k = min(3, len(sims))
            top = np.partition(sims, -k)[-k:]
            comb = 0.7 * float(top.mean()) + 0.3 * float(cent @ q)
            if comb > best: best, idx = comb, i
        if idx < 0: return None, -1.0
        name = self.names[idx]
        p10, p50, p90 = float(self.p10[idx]), float(self.p50[idx]), float(self.p90[idx])
        if best >= p50: conf = 0.75 + 0.20 * min(1.0, (best - p50) / max(p90 - p50, 1e-6))
        elif best >= p10: conf = 0.55 + 0.20 * (best - p10) / max(p50 - p10, 1e-6)
        else: conf = 0.55 * float(np.exp(-2.0 * (p10 - best) / max(p50 - p10, 1e-6)))
        return (name, conf) if conf >= config.FACE_SVM_CONFIDENCE_THRES else (None, conf)

    def update_gallery(self, name, embedding, confidence):
        if not self.available or name not in self.names or embedding is None or confidence < 0.90: return False
        idx = self.names.index(name)
        g = self.galleries[idx]
        q = embedding.astype(np.float32)
        q = q / (np.linalg.norm(q) + 1e-9)
        if len(g) > 0 and float((g @ q).max()) >= 0.95: return False
        g = np.vstack([g, q])
        if g.shape[0] > 500: g = g[-500:]
        self.galleries[idx] = g
        return True

def iou(boxA, boxB):
    ax1, ay1, aw, ah = boxA; bx1, by1, bw, bh = boxB
    ax2, ay2 = ax1 + aw, ay1 + ah; bx2, by2 = bx1 + bw, by1 + bh
    ix1, iy1 = max(ax1, bx1), max(ay1, by1); ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0

def sample_depth(depth_mm, box, frame_w, frame_h, start_radius=5, max_radius=40):
    if depth_mm is None or box is None: return None
    x, y, w, h = box
    dh, dw = depth_mm.shape[:2]
    dcx, dcy = int((x + w//2) * (dw/frame_w)), int((y + h//2) * (dh/frame_h))
    if not (0 <= dcx < dw and 0 <= dcy < dh): return None
    r = start_radius
    while r <= max_radius:
        roi = depth_mm[max(0, dcy-r):min(dh, dcy+r+1), max(0, dcx-r):min(dw, dcx+r+1)]
        valid = roi[roi > 0]
        if valid.size > 0: return float(np.median(valid))
        r += 5
    return float(depth_mm[dcy, dcx])

def follow_control(person_cx, frame_w, target_distance_mm):
    frame_cx = frame_w // 2
    BACKUP_MM = getattr(config, "BACKUP_MM", 500)
    FOLLOW_MIN_MM = getattr(config, "FOLLOW_MIN_MM", 800)
    FOLLOW_MAX_MM = getattr(config, "FOLLOW_MAX_MM", 1500)
    FAR_MM = getattr(config, "FAR_MM", 2500)

    if target_distance_mm is None:
        vx = 0.0; dist_note = "no_depth"
    elif target_distance_mm < BACKUP_MM:
        vx = -0.55; dist_note = f"backup ({target_distance_mm:.0f}mm)"
    elif target_distance_mm < FOLLOW_MIN_MM:
        vx = 0.0; dist_note = f"hold ({target_distance_mm:.0f}mm)"
    elif target_distance_mm < FOLLOW_MAX_MM:
        vx = 0.55; dist_note = f"follow ({target_distance_mm:.0f}mm)"
    elif target_distance_mm < FAR_MM:
        vx = 0.75; dist_note = f"catch_up ({target_distance_mm:.0f}mm)"
    else:
        vx = 0.95; dist_note = f"far ({target_distance_mm:.0f}mm)"

    vy, omega = 0.0, 0.0
    if person_cx is None:
        align_note = "no_target"
    else:
        offset = person_cx - frame_cx
        deadband = getattr(config, "DEADBAND_PX", 40)
        turn_zone = frame_w // 3
        if abs(offset) <= deadband:
            align_note = "centered"
        elif abs(offset) <= turn_zone:
            frac = abs(offset) / turn_zone
            vy = (0.65 * frac) if offset > 0 else (-0.65 * frac)
            align_note = "strafe_R" if offset > 0 else "strafe_L"
        else:
            frac = min(1.0, abs(offset) / (frame_w / 2))
            omega = (0.55 * frac) if offset > 0 else (-0.55 * frac)
            align_note = "turn_R" if offset > 0 else "turn_L"
    return vx, vy, omega, f"{dist_note} | {align_note}"

class TrackConfirmationCache:
    def __init__(self): self.entries = []
    def update(self, frame_count, box, name, confidence):
        if name != "Unknown" and confidence >= 0.85: self.entries.append((frame_count, box, name))
        self.entries = [e for e in self.entries if frame_count - e[0] <= 60]
    def confirmed_name_for(self, frame_count, box):
        best_name = None; best_iou = 0.0
        for (f, b, name) in self.entries:
            if frame_count - f > 60: continue
            v = iou(b, box)
            if v > best_iou: best_iou = v; best_name = name
        if best_name is not None and best_iou >= 0.4: return best_name
        return None

class AutoSaver:
    def __init__(self, enabled=True):
        self.enabled = enabled; self.recent = {}; self.last_save_t = {}
        self.saved_count = {}; self.saved_direct = {}; self.saved_track = {}
        self.total_saved = 0; self.total_direct = 0; self.total_track = 0

    def maybe_save(self, name, face_crop, embedding, confidence, confirmed_by_track=False):
        if not self.enabled or name is None or embedding is None: return False
        min_conf = 0.60 if confirmed_by_track else 0.92
        if confidence < min_conf: return False
        h, w = face_crop.shape[:2]
        if w < config.ENROLL_MIN_FACE_PX or h < config.ENROLL_MIN_FACE_PX: return False
        gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
        blur_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        if blur_var < config.ENROLL_BLUR_THRES: return False
        now = time.monotonic()
        if now - self.last_save_t.get(name, 0.0) < 3.0: return False
        count = self.saved_count.get(name, 0)
        if count >= 50: return False
        recent = self.recent.get(name, [])
        if recent:
            recent_arr = np.stack(recent)
            if float((recent_arr @ embedding.astype(np.float32)).max()) > 0.90: return False
        person_dir = os.path.join(config.FACE_TRAINING_DIR, name)
        os.makedirs(person_dir, exist_ok=True)
        ts = time.strftime("%Y%m%d_%H%M%S"); seq = count + 1
        tag = "auto_trk" if confirmed_by_track else "auto_dir"
        fname = f"{tag}_{ts}_{seq:03d}.jpg"; fpath = os.path.join(person_dir, fname)
        if cv2.imwrite(fpath, face_crop):
            recent.append(embedding.astype(np.float32))
            if len(recent) > 20: recent.pop(0)
            self.recent[name] = recent; self.last_save_t[name] = now; self.saved_count[name] = count + 1
            self.total_saved += 1
            if confirmed_by_track: self.total_track += 1; self.saved_track[name] = self.saved_track.get(name, 0) + 1
            else: self.total_direct += 1; self.saved_direct[name] = self.saved_direct.get(name, 0) + 1
            return True
        return False

    def summary(self):
        if self.total_saved > 0:
            print(f"Auto-saved {self.total_saved} crops ({self.total_direct} direct, {self.total_track} track).")

class Track:
    def __init__(self, tid, box, name, conf, has_face, frame_count):
        self.id = tid; self.box = box; self.name = name if name is not None else "Unknown"
        self.confidence = conf; self.age = 1; self.lost = 0; self.has_face = has_face
        self.last_face_frame = frame_count if has_face else 0
        self.identity_set_frame = frame_count if has_face else 0
        self.identity_fresh = has_face and (name is not None)
        self.body_signatures = []; self.vx = 0.0; self.vy = 0.0
        self.identity_source = "face" if has_face else "none"
        self.last_scan_frame = -999; self.identity_locked = False
        self.lock_frame = -1; self.lock_source = "none"
        self.last_seen_frame = frame_count; self.last_face_box = None
        self.clothing_sig = None; self.clothing_matches = 0

    def add_signature(self, embedding):
        if embedding is None: return False
        if self.body_signatures:
            q = embedding.astype(np.float32); q = q / (np.linalg.norm(q) + 1e-9)
            stack = np.stack(self.body_signatures)
            if float((stack @ q).max()) >= 0.98: return False
        self.body_signatures.append(embedding.astype(np.float32))
        if len(self.body_signatures) > 10: self.body_signatures.pop(0)
        return True

class SimpleTracker:
    def __init__(self, max_lost=600, debug=False):
        self.max_lost = max_lost; self.debug = debug
        self.tracks = []; self.next_id = 0; self.recently_lost = []; self._last_sig_frame = {}

    def _predict(self, t):
        return (int(t.box[0] + t.vx), int(t.box[1] + t.vy), t.box[2], t.box[3])

    def _match_score(self, boxA, boxB):
        iou_v = iou(boxA, boxB)
        ax, ay, aw, ah = boxA; bx, by, bw, bh = boxB
        d = ((ax + aw/2 - (bx + bw/2))**2 + (ay + ah/2 - (by + bh/2))**2)**0.5
        center_score = max(0.0, 1.0 - d / max(1.0, (aw*aw + ah*ah)**0.5))
        return 0.6 * iou_v + 0.4 * center_score

    def is_face_locked(self, face_box, iou_thresh=0.15):
        for t in self.tracks:
            if not getattr(t, "identity_locked", False): continue
            fb = getattr(t, "last_face_box", None) or t.box
            if iou(face_box, fb) >= iou_thresh: return True
        return False

    def update(self, detections, frame_count):
        for t in self.tracks: t.lost += 1; t.has_face = False
        pairs = []
        for ti, track in enumerate(self.tracks):
            pred_box = self._predict(track)
            lock_bonus = 0.15 if getattr(track, "identity_locked", False) else 0.0
            for di, det in enumerate(detections):
                score = self._match_score(pred_box, det["box"])
                if score >= 0.30: pairs.append((score + lock_bonus, ti, di))
        pairs.sort(reverse=True)

        matched_tracks, matched_dets = set(), set()
        for _, ti, di in pairs:
            if ti in matched_tracks or di in matched_dets: continue
            matched_tracks.add(ti); matched_dets.add(di)
            t = self.tracks[ti]; det = detections[di]

            ox, oy, ow, oh = t.box; nx, ny, nw, nh = det["box"]; a = 0.55
            new_box = (int(a * nx + (1 - a) * ox), int(a * ny + (1 - a) * oy), int(a * nw + (1 - a) * ow), int(a * nh + (1 - a) * oh))
            t.vx = 0.5 * (new_box[0] - t.box[0]) + 0.5 * t.vx
            t.vy = 0.5 * (new_box[1] - t.box[1]) + 0.5 * t.vy
            t.box = new_box

            if det.get("face_box") is not None: t.last_face_box = det["face_box"]
            if det.get("has_face"): t.has_face = True; t.last_face_frame = frame_count

            if det.get("scanned", False):
                t.last_scan_frame = frame_count
                if det.get("name") is not None:
                    candidate = det["name"]
                    conflict = any((other.id != t.id and other.name.casefold() == candidate.casefold() and getattr(other, "identity_locked", False)) for other in self.tracks)
                    if not conflict:
                        t.name = candidate; t.confidence = det.get("conf", 0.0); t.identity_fresh = True; t.identity_source = "face"
                        if t.confidence >= getattr(config, "IDENTITY_LOCK_MIN_CONF", 0.80) and not t.identity_locked:
                            t.identity_locked = True; t.lock_frame = frame_count; t.lock_source = "face"
                else:
                    if not t.identity_locked:
                        t.name = "Unknown"; t.confidence = 0.0; t.identity_fresh = False; t.identity_source = "none"; t.body_signatures = []
            else:
                t.identity_fresh = False
                t.identity_source = "face" if t.identity_locked else ("memory" if t.name != "Unknown" else "none")

            if (t.name != "Unknown" and t.confidence >= 0.85 and det.get("body_embedding") is not None):
                if frame_count - self._last_sig_frame.get(t.id, -999) >= 5:
                    if t.add_signature(det["body_embedding"]): self._last_sig_frame[t.id] = frame_count

            if (getattr(t, "identity_locked", False) and t.name != "Unknown" and det.get("body_crop") is not None):
                sig = extract_clothing_signature(det["body_crop"])
                if sig is not None:
                    t.clothing_sig = update_reference_signature(t.clothing_sig, sig, alpha=0.10)
                    t.clothing_matches += 1

            t.lost = 0; t.last_seen_frame = frame_count; t.age += 1

        for di, det in enumerate(detections):
            if di in matched_dets: continue
            if (not det.get("scanned", False) and not det.get("face_only_proxy", False)):
                bx, by, bw, bh = det["box"]
                if (bw < getattr(config, "MIN_BODY_BOX_W", 60) or bh < getattr(config, "MIN_BODY_BOX_H", 120) or bw * bh < getattr(config, "MIN_BODY_BOX_AREA", 10000)): continue

            new_name = None; new_conf = 0.0
            if det.get("scanned", False):
                candidate = det.get("name")
                if candidate is not None:
                    conflict = any((other.name.casefold() == candidate.casefold() and getattr(other, "identity_locked", False)) for other in self.tracks)
                    if not conflict: new_name = candidate; new_conf = det.get("conf", 0.0)

            t = Track(self.next_id, det["box"], new_name, new_conf, det.get("has_face", False), frame_count)
            if det.get("scanned", False):
                t.identity_source = "face" if new_name else "none"; t.last_scan_frame = frame_count
                if new_name is not None and new_conf >= getattr(config, "IDENTITY_LOCK_MIN_CONF", 0.80):
                    t.identity_locked = True; t.lock_frame = frame_count; t.lock_source = "face"

            if (t.name != "Unknown" and det.get("body_embedding") is not None):
                if t.add_signature(det["body_embedding"]): self._last_sig_frame[t.id] = frame_count

            self.next_id += 1; self.tracks.append(t)

        lock_release = int(getattr(config, "IDENTITY_LOCK_RELEASE_S", 3.0) * getattr(config, "ASSUMED_FPS", 8.0))
        alive = []
        for t in self.tracks:
            if (t.identity_locked and t.lost > lock_release):
                t.identity_locked = False; t.lock_source = "none"; t.name = "Unknown"; t.confidence = 0.0; t.identity_source = "none"; t.identity_fresh = False; t.body_signatures = []

            limit = (self.max_lost if t.name != "Unknown" else 20)
            if t.lost <= limit: alive.append(t)
            else:
                if (t.name != "Unknown" and (t.body_signatures or t.clothing_sig is not None)):
                    self.recently_lost.append((frame_count, t.box, t.name, t.confidence, list(t.body_signatures), t.clothing_sig))
                self._last_sig_frame.pop(t.id, None)
        
        self.tracks = alive
        self.recently_lost = [e for e in self.recently_lost if frame_count - e[0] <= 240]
        return self.tracks

class TargetSelector:
    def __init__(self, follow_name=None):
        self.follow_name = follow_name; self.locked_name = None; self.locked_since = 0

    def set_name(self, name):
        if name != self.follow_name:
            print(f"Target switched to: {name}")
            self.follow_name = name; self.locked_name = None; self.locked_since = 0

    def choose(self, frame_count, tracks):
        candidates = [t for t in tracks if t.name != "Unknown" and t.lost == 0]
        if not candidates: return None
        if self.follow_name is not None:
            wanted = [t for t in candidates if t.name.casefold() == self.follow_name.casefold()]
            if not wanted: return None
            candidates = wanted
        locked = [t for t in candidates if getattr(t, "identity_locked", False)]
        if locked: candidates = locked
        best = max(candidates, key=lambda t: t.confidence)
        if self.locked_name is None: self.locked_name = best.name; self.locked_since = frame_count; return best
        held = [t for t in candidates if t.name == self.locked_name]
        if not held: self.locked_name = best.name; self.locked_since = frame_count; return best
        held_best = max(held, key=lambda t: t.confidence)
        if (frame_count - self.locked_since >= 30 and best.name != self.locked_name and best.confidence - held_best.confidence > 0.08):
            self.locked_name = best.name; self.locked_since = frame_count; return best
        return held_best

def get_sector_distances(depth, person_box, depth_w, depth_h):
    if depth is None: return {"left": np.inf, "center": np.inf, "right": np.inf}
    band = depth[int(depth_h * 0.35):int(depth_h * 0.75), :].copy()
    if person_box is not None:
        x, y, w, h = person_box
        dx1, dx2 = int(x * (depth_w / config.FRAME_W)), int((x + w) * (depth_w / config.FRAME_W))
        band[:, max(0, dx1 - 40):min(depth_w, dx2 + 40)] = 0
    third = depth_w // 3; sectors = {}
    for name, (c1, c2) in [("left", (0, third)), ("center", (third, 2 * third)), ("right", (2 * third, depth_w))]:
        valid = band[:, c1:c2][band[:, c1:c2] > 0]
        sectors[name] = float(np.min(valid)) if valid.size > 0 else np.inf
    return sectors

def calculate_speed(distance_mm):
    if distance_mm is None: return config.FOLLOW_BASE_SPEED
    if distance_mm <= config.REVERSE_DISTANCE_MM: return config.REVERSE_SPEED
    elif distance_mm < config.FOLLOW_MIN_MM: return 0
    else:
        span = max(1.0, config.FOLLOW_MAX_MM - config.FOLLOW_MIN_MM)
        frac = min(1.0, (distance_mm - config.FOLLOW_MIN_MM) / span)
        return int(config.MIN_FOLLOW_SPEED + frac * (config.MAX_FOLLOW_SPEED - config.MIN_FOLLOW_SPEED))

def on_touch(pressed):
    if not pressed: return
    now = time.monotonic()
    if now - _touch_state["last_toggle_t"] < _touch_state["debounce_s"]: return
    if not state.get("person_locked", False): return
    _touch_state["last_toggle_t"] = now
    motors = None
    try:
        from web_server import get_motors
        motors = get_motors()
    except Exception: pass
    if motors is None: return
    if _touch_state["servo_open"]: motors.servo_close(); _touch_state["servo_open"] = False; state["servo_open"] = False
    else: motors.servo_open(); _touch_state["servo_open"] = True; state["servo_open"] = True

def run_enrollment(cam, face_detector, person_name, target_count):
    person_name = person_name.strip()
    if not person_name: return
    person_dir = os.path.join(config.FACE_TRAINING_DIR, person_name)
    os.makedirs(person_dir, exist_ok=True)
    existing = [f for f in os.listdir(person_dir) if f.lower().endswith((".jpg", ".png", ".jpeg"))]
    start_index = len(existing)
    state["enroll_name"] = person_name; state["enroll_captured"] = 0; state["enroll_target"] = target_count
    captured = 0; attempts = 0; max_attempts = target_count * 40; last_saved_gray = None
    local_window = False
    if SHOW_LOCAL:
        try: cv2.namedWindow("Enrollment", cv2.WINDOW_NORMAL); local_window = True
        except Exception: pass
    try:
        while captured < target_count and attempts < max_attempts and not _stop_event.is_set():
            attempts += 1
            frame = cam.read_color()
            if frame is None: time.sleep(0.02); continue
            faces = face_detector.infer(frame)
            best = max(faces, key=lambda f: f[2] * f[3]) if faces else None
            display = frame.copy()
            status_text = "No face detected"; status_color = (0, 0, 255); box_color = (128, 128, 128); blur_var = 0.0
            if best is not None:
                x, y, w, h, conf = best
                x = max(0, x); y = max(0, y); x2 = min(frame.shape[1], x + w); y2 = min(frame.shape[0], y + h)
                face_crop = frame[y:y2, x:x2]
                if face_crop.size > 0:
                    gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
                    blur_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
                    ok_size = (w >= config.ENROLL_MIN_FACE_PX and h >= config.ENROLL_MIN_FACE_PX)
                    ok_blur = blur_var >= config.ENROLL_BLUR_THRES
                    ok_diverse = True
                    if last_saved_gray is not None:
                        ok_diverse = float(np.mean(np.abs(cv2.resize(gray, (64, 64)).astype(np.float32) - last_saved_gray.astype(np.float32)))) >= config.ENROLL_DIVERSITY_PX
                    if ok_size and ok_blur and ok_diverse:
                        if cv2.imwrite(os.path.join(person_dir, f"enroll_{start_index + captured:04d}.jpg"), face_crop):
                            last_saved_gray = cv2.resize(gray, (64, 64)); captured += 1; state["enroll_captured"] = captured
                            box_color = (0, 255, 0); status_text = f"SAVED {captured}/{target_count}"; status_color = (0, 255, 0)
                    else:
                        box_color = (0, 200, 255); status_text = "Skip: " + " / ".join(r for r in [None if ok_size else "small", None if ok_blur else "blurry", None if ok_diverse else "similar"] if r); status_color = (0, 200, 255)
                    cv2.rectangle(display, (x, y), (x2, y2), box_color, 2)
            cv2.putText(display, f"ENROLL: {person_name} {captured}/{target_count}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(display, status_text, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2)
            with frame_lock: frame_holder["frame"] = display
            if local_window:
                try:
                    cv2.imshow("Enrollment", display)
                    if cv2.waitKey(10) & 0xFF == ord('q'): break
                except Exception: local_window = False
            else: time.sleep(0.03)
    finally:
        if local_window: cv2.destroyWindow("Enrollment")
        state["enroll_name"] = None; state["enroll_captured"] = 0; state["enroll_target"] = 0

def run_list_people():
    train_dir = config.FACE_TRAINING_DIR; svm_path = config.SVM_MODEL_PATH; trained_names = []
    if os.path.exists(svm_path):
        try:
            with open(svm_path, "rb") as f: trained_names = list(pickle.load(f).get("names", []))
        except Exception: pass
    if not os.path.isdir(train_dir): return
    for idx, p in enumerate(sorted([d for d in os.listdir(train_dir) if os.path.isdir(os.path.join(train_dir, d))]), start=1):
        crops = len([f for f in os.listdir(os.path.join(train_dir, p)) if f.lower().endswith((".jpg", ".png", ".jpeg"))])
        print(f"  [{idx}] {p:20s} {crops:4d} crops" + ("  [trained]" if p in trained_names else ""))

def run_remove_person(name, delete_auto=False):
    person_dir = os.path.join(config.FACE_TRAINING_DIR, name.strip())
    if not os.path.isdir(person_dir): return
    if delete_auto:
        for f in [f for f in os.listdir(person_dir) if f.startswith(("auto_", "live_"))]: os.remove(os.path.join(person_dir, f))
        return
    shutil.rmtree(person_dir)
    if not [d for d in os.listdir(config.FACE_TRAINING_DIR) if os.path.isdir(os.path.join(config.FACE_TRAINING_DIR, d))] and os.path.exists(config.SVM_MODEL_PATH): os.remove(config.SVM_MODEL_PATH)

def handle_rfid_uid(uid):
    uid = uid.strip().upper()
    if uid not in _load_auth_uids(): return
    person = _load_rfid_persons().get(uid)
    if person: command_queue.put(("follow", person))

def main():
    global SHOW_LOCAL
    parser = argparse.ArgumentParser()
    parser.add_argument("--enroll", metavar="NAME")
    parser.add_argument("--samples", type=int, default=config.ENROLL_DEFAULT_COUNT)
    parser.add_argument("--register-only", metavar="NAME")
    parser.add_argument("--follow", metavar="NAME")
    parser.add_argument("--list-people", action="store_true")
    parser.add_argument("--remove-person", metavar="NAME")
    parser.add_argument("--clear-auto", metavar="NAME")
    parser.add_argument("--test-motors", action="store_true")
    parser.add_argument("--no-auto-save", action="store_true")
    parser.add_argument("--auto-train", action="store_true")
    parser.add_argument("--no-body-reid", action="store_true")
    parser.add_argument("--debug-tracks", action="store_true")
    parser.add_argument("--no-planner", action="store_true")
    parser.add_argument("--web-port", type=int, default=5000)
    parser.add_argument("--no-web", action="store_true")
    parser.add_argument("--show-local", action="store_true")
    args = parser.parse_args()

    SHOW_LOCAL = bool(args.show_local)
    _install_signal_handlers()

    if args.list_people: run_list_people(); return
    if args.remove_person: run_remove_person(args.remove_person, False); return
    if args.clear_auto: run_remove_person(args.clear_auto, True); return

    if args.register_only:
        train_dir = config.FACE_TRAINING_DIR
        if os.path.isdir(train_dir):
            for d in os.listdir(train_dir):
                if os.path.isdir(os.path.join(train_dir, d)): shutil.rmtree(os.path.join(train_dir, d))
        if os.path.exists(config.SVM_MODEL_PATH): os.remove(config.SVM_MODEL_PATH)
        args.enroll = args.register_only

    planner_on = not args.no_planner
    cam = Camera()
    face_detector = FaceDetector(config.CORAL_FACE_DETECTION_MODEL, config.CORAL_FACE_LABELS)
    body_detector = BodyDetector(config.CORAL_DETECTION_MODEL, config.CORAL_LABELS)

    if args.enroll: run_enrollment(cam, face_detector, args.enroll, args.samples); cam.stop(); return
    if args.test_motors:
        motors = SerialMotors()
        try: motors.test_motors()
        except Exception: pass
        try: motors.cleanup()
        except Exception: pass
        cam.stop(); return

    arcface = ArcFaceEmbedder(config.ARCFACE_MODEL_PATH)
    scrfd = SCRFDDetector(config.SCRFD_MODEL_PATH, input_size=config.SCRFD_INPUT_SIZE, conf_thres=config.SCRFD_CONF_THRES, iou_thres=config.SCRFD_IOU_THRES)
    face_recognizer = FaceRecognizer(config.SVM_MODEL_PATH)

    body_reid = None
    if not args.no_body_reid:
        try: body_reid = BodyReID(config.REID_PATH)
        except Exception: pass

    motors = SerialMotors(on_rfid_enrolled=on_rfid_enrolled, on_rfid_timeout=on_rfid_timeout, on_rfid=handle_rfid_uid, on_touch=on_touch)
    set_motors_instance(motors); state["motors_available"] = motors.available

    planner = PathPlanner(cam_height_mm=200, cam_tilt_deg=15, cam_hfov_deg=60, grid_size=60, res_mm=50, robot_radius_mm=200)
    try: planner.load_calibration(os.path.join(os.path.dirname(os.path.abspath(__file__)), "camera_calib.yml"))
    except Exception: pass

    alerts = None
    if ALERTS_AVAILABLE:
        try: alerts = MedPalAlertSystem(); alerts.announce_boot()
        except Exception as e: print(f"[alerts] {e}")

    if not args.no_web: start_web_server(host="0.0.0.0", port=args.web_port)

    follow_name = args.follow.strip() if args.follow else None
    if not face_recognizer.available or not face_recognizer.names:
        print("\nNo classifier / no enrolled people. Cannot follow.")
    
    # Only check if a specific name was passed via --follow
    if follow_name is not None and face_recognizer.names:
        matches = [n for n in face_recognizer.names if n.casefold() == follow_name.casefold()]
        if not matches:
            print(f"'{follow_name}' is not enrolled.")
            follow_name = None
        else:
            follow_name = matches[0]
    else:
        print("\n[system] Waiting for RFID or Web UI to select a person...")

    selector = TargetSelector(follow_name=follow_name)
    state["follow_name"] = follow_name
    auto_saver = AutoSaver(enabled=getattr(config, "AUTO_SAVE_RECOGNIZED_CROPS", True) and not args.no_auto_save)
    tracker = SimpleTracker(max_lost=600, debug=args.debug_tracks)
    following = False; last_drive_status = None; frame_count = 0; track_cache = TrackConfirmationCache()

    face_max_mm = getattr(config, "FACE_RECOGNIZE_MAX_MM", 1200)
    scan_cooldown_frames = int(getattr(config, "FACE_SCAN_COOLDOWN_S", 2.0) * 8)
    min_body_w = getattr(config, "MIN_BODY_BOX_W", 60); min_body_h = getattr(config, "MIN_BODY_BOX_H", 120); min_body_area = getattr(config, "MIN_BODY_BOX_AREA", 10000)
    
    state["manual_cmd"] = None
    state["manual_cmd_t"] = 0.0
    state["person_locked"] = False
    state["person_locked_name"] = None
    last_depth_diag = 0.0

    try:
        while not _stop_event.is_set():
            frame_start = time.monotonic(); frame_count += 1
            
            # --- Command Queue (Moved UP to prevent skip on camera failure) ---
            while not command_queue.empty():
                try: cmd_type, payload = command_queue.get_nowait()
                except Exception: break
                if cmd_type == "motor":
                    if payload == "stop": state["manual_cmd"] = None; state["following"] = False; following = False; state["mode"] = "idle"; motors.stop()
                    else: state["manual_cmd"] = payload; state["manual_cmd_t"] = time.monotonic(); state["following"] = following = False; state["mode"] = "manual"
                elif cmd_type == "servo":
                    if payload == "open": motors.servo_open(); state["servo_open"] = True; _touch_state["servo_open"] = True
                    elif payload == "close": motors.servo_close(); state["servo_open"] = False; _touch_state["servo_open"] = False
                    elif payload == "toggle":
                        if state["servo_open"]: motors.servo_close(); state["servo_open"] = False; _touch_state["servo_open"] = False
                        else: motors.servo_open(); state["servo_open"] = True; _touch_state["servo_open"] = True
                elif cmd_type == "follow":
                    if payload is None: following = False; state["following"] = False; state["follow_name"] = None; selector.set_name(None); motors.stop()
                    else: selector.set_name(payload); state["follow_name"] = payload; state["following"] = True; following = True
                elif cmd_type == "enroll": state["mode"] = f"enroll:{payload['name']}"; run_enrollment(cam, face_detector, payload["name"], payload["samples"]); state["mode"] = "idle"
                elif cmd_type == "train":
                    state["mode"] = "training"; script_dir = os.path.dirname(os.path.abspath(__file__)); train_script = os.path.join(script_dir, "train_face_svm.py")
                    if os.path.exists(train_script):
                        try:
                            proc = subprocess.Popen([sys.executable, train_script], cwd=script_dir, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
                            def _pump(p):
                                for line in p.stdout: print(f"[train] {line.rstrip()}")
                                p.wait()
                                if p.returncode == 0: command_queue.put(("reload_classifier", None))
                            threading.Thread(target=_pump, args=(proc,), daemon=True).start()
                        except Exception: pass
                    state["mode"] = "idle"
                elif cmd_type == "reload_classifier":
                    try: face_recognizer = FaceRecognizer(config.SVM_MODEL_PATH); print(f"[reload] classifier reloaded: {face_recognizer.names}")
                    except Exception as e: print(f"[reload] failed: {e}")

            frame = cam.read_color()
            if frame is None: 
                if frame_count % 10 == 0:
                    dummy = np.zeros((480, 640, 3), dtype=np.uint8)
                    cv2.putText(dummy, "NO CAMERA FEED", (180, 240), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                    with frame_lock: frame_holder["frame"] = dummy
                time.sleep(0.1)
                continue

            depth = cam.read_depth()
            locked_target_name = None
            if selector.follow_name is not None:
                for _t in tracker.tracks:
                    if (_t.name.casefold() == selector.follow_name.casefold() and getattr(_t, "identity_locked", False)): locked_target_name = _t.name; break
            else:
                for _t in tracker.tracks:
                    if getattr(_t, "identity_locked", False): locked_target_name = _t.name; break

            skip_all_scans = (locked_target_name is not None and getattr(config, "SKIP_SCANS_WHEN_LOCKED", True))
            faces = face_detector.infer(frame)
            bodies = [(bx, by, bw, bh, bc) for (bx, by, bw, bh, bc) in body_detector.infer(frame) if (bw >= min_body_w and bh >= min_body_h and bw * bh >= min_body_area)]

            face_recs = []
            for (fx, fy, fw, fh, fconf) in faces:
                fx = max(0, fx); fy = max(0, fy); fx2 = min(frame.shape[1], fx + fw); fy2 = min(frame.shape[0], fy + fh)
                face_crop = frame[fy:fy2, fx:fx2]
                if face_crop.size == 0: continue
                if skip_all_scans: face_recs.append({"box": (fx, fy, fx2 - fx, fy2 - fy), "name": None, "conf": 0.0, "embedding": None, "crop": face_crop, "depth_mm": None, "skipped": True, "scanned": False, "in_cooldown": True}); continue
                face_depth_mm = sample_depth(depth, (fx, fy, fx2 - fx, fy2 - fy), config.FRAME_W, config.FRAME_H)
                if face_depth_mm is not None and face_depth_mm > face_max_mm: face_recs.append({"box": (fx, fy, fx2 - fx, fy2 - fy), "name": None, "conf": 0.0, "embedding": None, "crop": face_crop, "depth_mm": face_depth_mm, "skipped": True, "scanned": False, "in_cooldown": False}); continue
                
                in_cooldown = False
                if tracker.is_face_locked((fx, fy, fw, fh)): in_cooldown = True
                else:
                    face_cx = fx + fw // 2; face_cy = fy + fh // 2; margin_x = max(20, fw // 2); margin_y = max(20, fh // 2)
                    for tr in tracker.tracks:
                        tx, ty, tw, th = tr.box
                        if (tx - margin_x <= face_cx <= tx + tw + margin_x and ty - margin_y <= face_cy <= ty + th + margin_y):
                            if getattr(tr, "identity_locked", False): in_cooldown = True; break
                            if (frame_count - getattr(tr, "last_scan_frame", -999)) < scan_cooldown_frames: in_cooldown = True; break
                if in_cooldown: face_recs.append({"box": (fx, fy, fx2 - fx, fy2 - fy), "name": None, "conf": 0.0, "embedding": None, "crop": face_crop, "depth_mm": face_depth_mm, "skipped": True, "scanned": False, "in_cooldown": True}); continue

                embedding = None; name = None; svm_conf = 0.0
                pad = int(0.25 * max(fw, fh)); rx1 = max(0, fx - pad); ry1 = max(0, fy - pad); rx2 = min(frame.shape[1], fx + fw + pad); ry2 = min(frame.shape[0], fy + fh + pad)
                face_region = frame[ry1:ry2, rx1:rx2]
                dets = (scrfd.infer(face_region) if face_region.size > 0 else [])
                if dets:
                    rc_cx = (rx2 - rx1) / 2.0; rc_cy = (ry2 - ry1) / 2.0
                    def _dist_to_center(d): return ((d[0] + d[2]/2 - rc_cx)**2 + (d[1] + d[3]/2 - rc_cy)**2)
                    _, _, _, _, _, lm_region = min(dets, key=_dist_to_center)
                    lm_crop = lm_region.copy().astype(np.float32); lm_crop[:, 0] += rx1 - fx; lm_crop[:, 1] += ry1 - fy
                    try: embedding = arcface.embed(face_crop, landmarks=lm_crop)
                    except ValueError: pass
                    if embedding is not None: name, svm_conf = face_recognizer.predict(embedding)
                face_recs.append({"box": (fx, fy, fx2 - fx, fy2 - fy), "name": name, "conf": svm_conf, "embedding": embedding, "crop": face_crop, "depth_mm": face_depth_mm, "skipped": False, "scanned": True, "in_cooldown": False})

            body_embs = [body_reid.embed(frame[max(0, by):min(frame.shape[0], by+bh), max(0, bx):min(frame.shape[1], bx+bw)]) if (body_reid and bw > 0 and bh > 0) else None for (bx, by, bw, bh, _) in bodies]

            detections = []; used_faces = set()
            for i, (bx, by, bw, bh, bconf) in enumerate(bodies):
                bx = max(0, bx); by = max(0, by); bx2 = min(frame.shape[1], bx + bw); by2 = min(frame.shape[0], by + bh)
                body_box = (bx, by, bx2 - bx, by2 - by); body_crop = (frame[by:by2, bx:bx2] if by2 > by and bx2 > bx else None)
                best_face = None; best_conf = -1.0
                for fi, fr in enumerate(face_recs):
                    if fi in used_faces: continue
                    fx, fy, fw, fh = fr["box"]
                    if (bx <= fx + fw//2 <= bx + bw and by <= fy + fh//2 <= by + bh):
                        face_conf = (fr["conf"] if fr["name"] is not None else 0.0)
                        if face_conf > best_conf: best_conf = face_conf; best_face = (fi, fr)
                if best_face is not None:
                    used_faces.add(best_face[0]); fr = best_face[1]
                    detections.append({"box": body_box, "name": fr["name"], "conf": fr["conf"], "has_face": True, "scanned": fr.get("scanned", False), "face_box": fr["box"], "face_crop": fr["crop"], "embedding": fr["embedding"], "body_embedding": body_embs[i], "body_crop": body_crop, "face_only_proxy": False})
                else:
                    detections.append({"box": body_box, "name": None, "conf": 0.0, "has_face": False, "scanned": False, "face_box": None, "face_crop": None, "embedding": None, "body_embedding": body_embs[i], "body_crop": body_crop, "face_only_proxy": False})

            for fi, fr in enumerate(face_recs):
                if fi in used_faces or not fr.get("scanned", False) or fr["name"] is None: continue
                fx, fy, fw, fh = fr["box"]; proxy_box = (fx, fy, fw, min(frame.shape[0] - fy, int(fh * 4)))
                detections.append({"box": proxy_box, "name": fr["name"], "conf": fr["conf"], "has_face": True, "scanned": True, "face_box": fr["box"], "face_crop": fr["crop"], "embedding": fr["embedding"], "body_embedding": None, "body_crop": None, "face_only_proxy": True})

            tracks = tracker.update(detections, frame_count)
            for det in detections:
                if (det["has_face"] and det.get("scanned", False) and det["name"] is not None and det["embedding"] is not None):
                    face_recognizer.update_gallery(det["name"], det["embedding"], det["conf"])
                    auto_saver.maybe_save(det["name"], det["face_crop"], det["embedding"], det["conf"], track_cache.confirmed_name_for(frame_count, det["box"]) == det["name"])
                    track_cache.update(frame_count, det["box"], det["name"], det["conf"])

            best_track = selector.choose(frame_count, tracks)
            state["follow_name"] = selector.follow_name; state["following"] = following
            person_locked = (best_track is not None and getattr(best_track, "identity_locked", False) and best_track.name != "Unknown")
            state["person_locked"] = person_locked; state["person_locked_name"] = (best_track.name if person_locked else None)

            best_box = best_track.box if best_track else None
            person_cx = (best_box[0] + best_box[2] // 2) if best_box else None
            target_distance_mm = sample_depth(depth, best_box, config.FRAME_W, config.FRAME_H) if best_box else None
            state["target_distance_mm"] = target_distance_mm
            state["locked_count"] = sum(1 for t in tracks if getattr(t, "identity_locked", False)); state["track_count"] = len(tracks)

            obstacle_sectors = get_sector_distances(depth, best_box, depth.shape[1], depth.shape[0]) if depth is not None else {"left": np.inf, "center": np.inf, "right": np.inf}
            MANUAL_TIMEOUT_S = 0.5

            # --- MOTOR CONTROL ---
            if state.get("mode") == "stopped":
                motors.stop(); last_drive_status = "stopped"
            elif state.get("manual_cmd"):
                age = time.monotonic() - state.get("manual_cmd_t", 0)
                if age > MANUAL_TIMEOUT_S:
                    state["manual_cmd"] = None; state["mode"] = "idle"; motors.stop(); last_drive_status = "manual_timeout"
                else:
                    cmd = state["manual_cmd"]; motors.set_speed(config.FOLLOW_BASE_SPEED)
                    if cmd == "forward": motors.forward(); last_drive_status = "manual_fwd"
                    elif cmd == "backward": motors.backward(); last_drive_status = "manual_back"
                    elif cmd == "left": motors.turn_left(); last_drive_status = "manual_left"
                    elif cmd == "right": motors.turn_right(); last_drive_status = "manual_right"
                    elif cmd == "strafe_left": motors.strafe_left(); last_drive_status = "manual_strafe_L"
                    elif cmd == "strafe_right": motors.strafe_right(); last_drive_status = "manual_strafe_R"
                    elif cmd == "diag_fl": motors.drive(0.7, -0.7, 0); last_drive_status = "manual_diag_FL"
                    elif cmd == "diag_fr": motors.drive(0.7, 0.7, 0); last_drive_status = "manual_diag_FR"
                    elif cmd == "diag_bl": motors.drive(-0.7, -0.7, 0); last_drive_status = "manual_diag_BL"
                    elif cmd == "diag_br": motors.drive(-0.7, 0.7, 0); last_drive_status = "manual_diag_BR"
            elif following:
                if best_box is None: motors.stop(); last_drive_status = "no_target"
                elif (obstacle_sectors["center"] < config.OBSTACLE_STOP_MM): motors.stop(); last_drive_status = f"obstacle_stop ({obstacle_sectors['center']:.0f}mm)"
                else:
                    vx, vy, omega, note = follow_control(person_cx, config.FRAME_W, target_distance_mm)
                    if abs(vx) < 0.02 and abs(vy) < 0.02 and abs(omega) < 0.02: motors.stop()
                    else: motors.drive(vx, vy, omega)
                    last_drive_status = note
            else:
                motors.stop(); last_drive_status = "idle"

            # --- HUD & PUBLISH ---
            for t in tracks:
                x, y, w, h = t.box; is_selected = (best_track is not None and t.id == best_track.id)
                color = (0, 255, 0) if t.name != "Unknown" and t.identity_fresh else (0, 200, 255) if t.name != "Unknown" else (0, 0, 255)
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 3 if is_selected else 2)
                cv2.putText(frame, f"#{t.id} {t.name}: {t.confidence:.2f}", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

                # --- DEPTH CROSSHAIR (Restored) ---
                if is_selected and depth is not None:
                    dh, dw = depth.shape[:2]
                    sx = dw / config.FRAME_W
                    sy = dh / config.FRAME_H
                    dcx = int((x + w // 2) * sx)
                    dcy = int((y + h // 2) * sy)
                    ccx = int(dcx / sx)
                    ccy = int(dcy / sy)
                    cv2.drawMarker(frame, (ccx, ccy), (0, 255, 255), cv2.MARKER_CROSS, 16, 2)
                    cv2.circle(frame, (ccx, ccy), 12, (0, 255, 255), 1)

            cv2.putText(frame, f"Motor: {last_drive_status}", (config.FRAME_W - 320, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.putText(frame, f"Following: {selector.follow_name}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0) if following else (128, 128, 128), 2)

            # --- DEPTH TEXT HUD (Restored) ---
            if depth is not None:
                d_h, d_w = depth.shape[:2]
                nz = int((depth > 0).sum())
                dist_label = f"{target_distance_mm:.0f}mm" if target_distance_mm is not None else "no target dist"
                cv2.putText(frame, f"depth {d_w}x{d_h} nz={nz}  {dist_label}", (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 220, 180), 1)
            else:
                cv2.putText(frame, "DEPTH MISSING", (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)

            # --- CONSOLE DIAGNOSTIC (Restored) ---
            now = time.monotonic()
            if now - last_depth_diag >= 1.0:
                last_depth_diag = now
                if cam.depth_frames_ok == 0:
                    print(f"[depth] NO DEPTH FRAMES YET (none={cam.depth_no_frames} err={cam.depth_frames_err})")
                elif depth is None:
                    print(f"[depth] thread alive (ok={cam.depth_frames_ok}) but read_depth() returned None")
                else:
                    d_h, d_w = depth.shape[:2]
                    nz = int((depth > 0).sum())
                    dlabel = f"{target_distance_mm:.0f}mm" if target_distance_mm is not None else "-"
                    print(f"[depth] {d_w}x{d_h} nonzero={nz}/{depth.size} (ok={cam.depth_frames_ok}) target={dlabel}")

            with frame_lock: frame_holder["frame"] = frame.copy()
            if SHOW_LOCAL:
                try:
                    cv2.imshow("MedPal Face Tracker", frame)
                    if cv2.waitKey(10) & 0xFF == ord('q'): break
                except Exception: SHOW_LOCAL = False; cv2.destroyAllWindows(); continue

            elapsed = time.monotonic() - frame_start
            sleep = max(0, 0.12 - elapsed)
            if sleep > 0: _stop_event.wait(timeout=sleep)

    except KeyboardInterrupt: pass
    finally:
        auto_saver.summary()
        try: motors.stop()
        except Exception: pass
        try: motors.cleanup()
        except Exception: pass
        try: cam.stop()
        except Exception: pass
        try: cv2.destroyAllWindows()
        except Exception: pass

if __name__ == "__main__":
    try: main()
    except FileNotFoundError as e: print(f"\nFATAL: {e}\n"); sys.exit(1)
