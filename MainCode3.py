#!/usr/bin/env python3
"""
MainCode3.py -- MedPal headless follow tracker.

  - Anti-theft (single level), suppressed entirely while following.
  - Manual mecanum commands (strafe + diagonals).
  - Follow-mode siren: USB speaker + Pi 5 GPIO 17 -> relay -> blue light.
  - Speaker pauses for TTS (plughw is exclusive), resumes on next frame.
  - Blue light stays on through TTS (GPIO is independent of audio).
  - No boot greeting.
  - Headless by default (--show-local for a window).
  - Depth via pyorbbecsdk (Y16 preferred; falls back to any candidate with
    a warning if only Y11/Y12 are available -- same behaviour as
    tracker_geminiV3.5.py).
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
from alert_system import MedPalAlertSystem, AUDIO_DEVICE
from siren_audio import SirenAudio
from gpio_siren import GPIOSiren
from clothing_signature import (
    extract_clothing_signature,
    compare_signatures,
    update_reference_signature,
)

from shared import command_queue, state, frame_lock, frame_holder
from web_server import (start_web_server, set_motors_instance,
                        on_rfid_enrolled, on_rfid_timeout,
                        _load_rfid_persons, _load_auth_uids)


# ============================================================
# Headless mode + graceful shutdown
# ============================================================
SHOW_LOCAL = False
_stop_event = threading.Event()


def _install_signal_handlers():
    def _handler(signum, frame):
        name = {signal.SIGINT: "SIGINT",
                signal.SIGTERM: "SIGTERM",
                signal.SIGHUP: "SIGHUP"}.get(signum, str(signum))
        if _stop_event.is_set():
            print(f"\n[signal] {name} again -- forcing exit")
            try:
                import os as _os
                _os._exit(1)
            except Exception:
                pass
        print(f"\n[signal] {name} received -- shutting down")
        _stop_event.set()
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        try:
            signal.signal(sig, _handler)
        except Exception:
            pass


_touch_state = {
    "servo_open": False,
    "last_toggle_t": 0.0,
    "debounce_s": 1.0,
}


# ============================================================
# Depth profile chooser (from tracker_geminiV3.5.py)
# ============================================================
def _choose_depth_profile(profiles):
    """
    Pick a Y16 (raw uint16 millimetres) depth profile, mirroring the
    exact request test_camera.py makes.

    Y12/Y11 are packed formats; reading their bytes with np.uint16 as
    if they were mm produces silently wrong distances. If no Y16 is
    available, we fall back to any candidate and warn loudly -- this
    matches tracker_geminiV3.5.py behaviour.

    Returns (video_profile, (w, h, fps), fmt) or (None, None, None).
    """
    y16_const = None
    try:
        y16_const = OBFormat.Y16
        print(f"[camera] OBFormat.Y16 = {y16_const!r}")
    except Exception as e:
        print(f"[camera] OBFormat.Y16 lookup failed: {e}")

    if y16_const is not None:
        for w, h, fps in [(320, 240, 15), (320, 240, 30),
                          (640, 480, 15), (640, 480, 30),
                          (160, 120, 15), (160, 120, 30)]:
            try:
                vp = profiles.get_video_stream_profile(
                    w, h, y16_const, fps)
                print(f"[camera] direct Y16 hit: {w}x{h}@{fps}")
                return vp, (w, h, fps), y16_const
            except Exception:
                continue

    try:
        n = profiles.get_count()
    except Exception as e:
        print(f"[camera] cannot enumerate profiles: {e}")
        n = 0

    print(f"[camera] no direct Y16 match; enumerating {n} "
          f"depth profile(s):")
    y16_candidate = None
    any_candidate = None
    for i in range(n):
        try:
            pr = profiles.get_stream_profile_by_index(i)
        except Exception as e:
            print(f"[camera]   #{i}: index fail ({e})")
            continue
        try:
            vp = pr.as_video_stream_profile()
        except Exception as e:
            print(f"[camera]   #{i}: not a video profile ({e})")
            continue
        fmt = None
        try:
            fmt = vp.get_format()
        except Exception:
            try:
                fmt = pr.get_format()
            except Exception:
                pass
        try:
            w, h = vp.get_width(), vp.get_height()
            fps = vp.get_fps()
        except Exception:
            w, h, fps = 0, 0, 0
        print(f"[camera]   #{i}: {w}x{h}@{fps} fmt={fmt}")

        is_y16 = False
        if y16_const is not None and fmt is not None:
            try:
                is_y16 = (fmt == y16_const)
            except Exception:
                is_y16 = False

        if is_y16 and y16_candidate is None:
            y16_candidate = (vp, (w, h, fps), fmt)
        if any_candidate is None:
            any_candidate = (vp, (w, h, fps), fmt)

    if y16_candidate is not None:
        print(f"[camera] picked Y16 from enumeration: "
              f"{y16_candidate[1]}")
        return y16_candidate

    if any_candidate is not None:
        print(f"[camera] WARNING: no Y16 profile available; falling "
              f"back to {any_candidate[1]} fmt={any_candidate[2]} -- "
              f"distances will be wrong")
        return any_candidate

    try:
        vp = profiles.get_default_video_stream_profile()
        try:
            vp = vp.as_video_stream_profile()
        except Exception:
            pass
        try:
            fmt = vp.get_format()
        except Exception:
            fmt = None
        w, h = vp.get_width(), vp.get_height()
        fps = vp.get_fps()
        print(f"[camera] WARNING: using SDK default depth profile "
              f"{w}x{h}@{fps} fmt={fmt}")
        return vp, (w, h, fps), fmt
    except Exception as e:
        print(f"[camera] no default depth profile: {e}")
        return None, None, None


# ============================================================
# Camera
# ============================================================
class Camera:
    def __init__(self):
        self.color_cap = None
        for idx in [1, 0, 2]:
            self.color_cap = cv2.VideoCapture(idx)
            if self.color_cap.isOpened():
                print(f"Opened color camera on /dev/video{idx}")
                break
            self.color_cap.release()
        if self.color_cap is None or not self.color_cap.isOpened():
            raise RuntimeError("Cannot open color camera")
        self.color_cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_W)
        self.color_cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_H)
        self.color_frame = None
        self.depth_frame = None
        self.color_running = True
        self.depth_running = False
        self.use_orbbec_depth = False

        self.depth_frames_ok = 0
        self.depth_frames_err = 0
        self.depth_no_frames = 0
        self.depth_last_error = None

        self.color_thread = threading.Thread(
            target=self._color_capture, daemon=True)
        self.color_thread.start()
        print("Using cv2.VideoCapture for color")

        if USE_ORBBEC_DEPTH:
            try:
                self.depth_pipeline = Pipeline()
                self.depth_config = Config()
                profiles = self.depth_pipeline.get_stream_profile_list(
                    OBSensorType.DEPTH_SENSOR)

                self.depth_profile, geom, fmt = _choose_depth_profile(
                    profiles)

                if self.depth_profile is None:
                    print("[camera] no usable depth profile")
                    self.use_orbbec_depth = False
                else:
                    print(f"[camera] depth: {geom[0]}x{geom[1]}"
                          f"@{geom[2]} fmt={fmt}")
                    state["depth_resolution"] = (
                        f"{geom[0]}x{geom[1]}@{geom[2]}")
                    self.depth_config.enable_stream(
                        self.depth_profile)
                    self.depth_pipeline.start(self.depth_config)
                    self.depth_running = True
                    self.depth_thread = threading.Thread(
                        target=self._depth_capture, daemon=True)
                    self.depth_thread.start()
                    self.use_orbbec_depth = True
            except Exception as e:
                print(f"Depth pipeline unavailable: {e}")
                self.use_orbbec_depth = False

    def _color_capture(self):
        while self.color_running:
            ret, frame = self.color_cap.read()
            if ret:
                self.color_frame = frame
            time.sleep(0.01)

    def _depth_capture(self):
        warned_fmt = False
        while self.depth_running:
            try:
                frames = self.depth_pipeline.wait_for_frames(1000)
                if not frames:
                    self.depth_no_frames += 1
                    continue
                df = frames.get_depth_frame()
                if not df:
                    self.depth_no_frames += 1
                    continue

                if not warned_fmt:
                    try:
                        f = df.get_format()
                    except Exception:
                        f = None
                    try:
                        is_y16 = (f == OBFormat.Y16)
                    except Exception:
                        is_y16 = False
                    if f is not None and not is_y16:
                        print(f"[camera] WARNING: depth frame "
                              f"format is {f}, not Y16 -- "
                              f"distances will be wrong")
                    warned_fmt = True

                w, h = df.get_width(), df.get_height()
                data = np.frombuffer(df.get_data(),
                                     dtype=np.uint16)
                if data.size >= h * w:
                    self.depth_frame = data[: h * w].reshape(
                        h, w).astype(np.float32)
                    self.depth_frames_ok += 1
            except Exception as e:
                self.depth_frames_err += 1
                self.depth_last_error = str(e)
                time.sleep(0.1)

    def read_color(self):
        return self.color_frame

    def read_depth(self):
        return self.depth_frame

    def stop(self):
        self.color_running = False
        try:
            self.color_thread.join(timeout=1.0)
        except Exception:
            pass
        self.color_cap.release()
        if self.use_orbbec_depth:
            self.depth_running = False
            try:
                self.depth_thread.join(timeout=1.0)
            except Exception:
                pass
            try:
                self.depth_pipeline.stop()
            except Exception:
                pass


# ============================================================
# Face Detector
# ============================================================
class FaceDetector:
    def __init__(self, model_path, label_path=None):
        if not PYCORAL_AVAILABLE and not CORAL_AVAILABLE:
            raise RuntimeError("FaceDetector needs pycoral or tflite_runtime.")
        self.labels = []
        if label_path and os.path.exists(label_path):
            with open(label_path) as f:
                self.labels = [l.strip() for l in f.readlines()]
        self.mode = None
        self.engine = None
        self.interpreter = None

        if PYCORAL_AVAILABLE:
            try:
                self.engine = pycoral_make_interpreter(model_path)
                self.engine.allocate_tensors()
                self.mode = "pycoral"
                print("FaceDetector: using PyCoral")
                return
            except Exception as e:
                print(f"FaceDetector: PyCoral failed ({e})")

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
        print("FaceDetector: using raw tflite_runtime")

    def infer(self, frame):
        if self.mode == "pycoral":
            return self._infer_pycoral(frame)
        return self._infer_tflite(frame)

    def _infer_pycoral(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        inp_h, inp_w = pycoral_common.input_size(self.engine)
        resized = cv2.resize(rgb, (inp_w, inp_h))
        pycoral_common.set_input(self.engine, resized)
        self.engine.invoke()
        h, w = frame.shape[:2]
        sx, sy = w / inp_w, h / inp_h
        objs = pycoral_detect.get_objects(self.engine,
                                          score_threshold=config.CONF_THRES)
        results = []
        for obj in objs:
            bbox = obj.bbox
            x = int(bbox.xmin * sx); y = int(bbox.ymin * sy)
            bw = int((bbox.xmax - bbox.xmin) * sx)
            bh = int((bbox.ymax - bbox.ymin) * sy)
            results.append((x, y, bw, bh, float(obj.score)))
        return results

    def _infer_tflite(self, frame):
        h, w = frame.shape[:2]
        target_h, target_w = self.input_shape[1], self.input_shape[2]
        resized = cv2.resize(frame, (target_w, target_h))
        input_data = np.expand_dims(resized, axis=0).astype(np.uint8)
        self.interpreter.set_tensor(self.input_details[0]['index'], input_data)
        self.interpreter.invoke()
        boxes = self.interpreter.tensor(self.output_details[0]['index'])()
        classes = self.interpreter.tensor(self.output_details[1]['index'])()
        scores = self.interpreter.tensor(self.output_details[2]['index'])()
        results = []
        for i in range(int(scores[0].shape[0])):
            score = float(scores[0][i])
            if score < config.CONF_THRES:
                continue
            y1, x1, y2, x2 = boxes[0][i]
            x = int(x1 * w); y = int(y1 * h)
            bw = int((x2 - x1) * w); bh = int((y2 - y1) * h)
            results.append((x, y, bw, bh, score))
        return results


# ============================================================
# Body Detector
# ============================================================
class BodyDetector:
    def __init__(self, model_path, label_path=None):
        if not PYCORAL_AVAILABLE and not CORAL_AVAILABLE:
            raise RuntimeError("BodyDetector needs pycoral or tflite_runtime.")
        self.labels = []
        if label_path and os.path.exists(label_path):
            with open(label_path) as f:
                self.labels = [l.strip() for l in f.readlines()]
        self.PERSON_CLASS = 0
        for i, name in enumerate(self.labels):
            if name.strip().lower() == "person":
                self.PERSON_CLASS = i
                break
        self.conf_thres = getattr(config, "BODY_CONF_THRES", 0.60)
        print(f"BodyDetector: person class index = {self.PERSON_CLASS}, "
              f"conf_thres = {self.conf_thres}")

        self.mode = None
        self.engine = None
        self.interpreter = None

        if PYCORAL_AVAILABLE:
            try:
                self.engine = pycoral_make_interpreter(model_path)
                self.engine.allocate_tensors()
                self.mode = "pycoral"
                print("BodyDetector: using PyCoral")
                return
            except Exception as e:
                print(f"BodyDetector: PyCoral failed ({e})")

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
        print("BodyDetector: using raw tflite_runtime")

    def infer(self, frame):
        if self.mode == "pycoral":
            return self._infer_pycoral(frame)
        return self._infer_tflite(frame)

    def _infer_pycoral(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        inp_h, inp_w = pycoral_common.input_size(self.engine)
        resized = cv2.resize(rgb, (inp_w, inp_h))
        pycoral_common.set_input(self.engine, resized)
        self.engine.invoke()
        h, w = frame.shape[:2]
        sx, sy = w / inp_w, h / inp_h
        objs = pycoral_detect.get_objects(self.engine,
                                          score_threshold=self.conf_thres)
        results = []
        for obj in objs:
            if obj.id != self.PERSON_CLASS:
                continue
            bbox = obj.bbox
            x = int(bbox.xmin * sx); y = int(bbox.ymin * sy)
            bw = int((bbox.xmax - bbox.xmin) * sx)
            bh = int((bbox.ymax - bbox.ymin) * sy)
            results.append((x, y, bw, bh, float(obj.score)))
        return results

    def _infer_tflite(self, frame):
        h, w = frame.shape[:2]
        target_h, target_w = self.input_shape[1], self.input_shape[2]
        resized = cv2.resize(frame, (target_w, target_h))
        input_data = np.expand_dims(resized, axis=0).astype(np.uint8)
        self.interpreter.set_tensor(self.input_details[0]['index'], input_data)
        self.interpreter.invoke()
        boxes = self.interpreter.tensor(self.output_details[0]['index'])()
        classes = self.interpreter.tensor(self.output_details[1]['index'])()
        scores = self.interpreter.tensor(self.output_details[2]['index'])()
        results = []
        for i in range(int(scores[0].shape[0])):
            score = float(scores[0][i])
            if score < self.conf_thres:
                continue
            cls_id = int(classes[0][i])
            if cls_id != self.PERSON_CLASS:
                continue
            y1, x1, y2, x2 = boxes[0][i]
            x = int(x1 * w); y = int(y1 * h)
            bw = int((x2 - x1) * w); bh = int((y2 - y1) * h)
            results.append((x, y, bw, bh, score))
        return results


# ============================================================
# Body ReID
# ============================================================
class BodyReID:
    def __init__(self, model_path):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Body ReID model not found: {model_path}")
        if not ONNX_AVAILABLE:
            raise RuntimeError("onnxruntime not installed.")
        self.session = ort.InferenceSession(model_path,
                                            providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        shape = self.session.get_inputs()[0].shape
        self.input_h = 256
        self.input_w = 128
        if len(shape) == 4:
            if isinstance(shape[2], int) and shape[2] > 0: self.input_h = shape[2]
            if isinstance(shape[3], int) and shape[3] > 0: self.input_w = shape[3]
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        print(f"BodyReID: input {self.input_w}x{self.input_h}")

    def embed(self, body_crop):
        if body_crop is None or body_crop.size == 0:
            return None
        img = cv2.resize(body_crop, (self.input_w, self.input_h))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        img = (img - self.mean) / self.std
        img = np.transpose(img, (2, 0, 1))
        img = np.expand_dims(img, 0).astype(np.float32)
        try:
            out = self.session.run(None, {self.input_name: img})[0]
        except Exception as e:
            print(f"BodyReID inference error: {e}")
            return None
        vec = out.flatten().astype(np.float32)
        norm = np.linalg.norm(vec)
        if norm > 0: vec = vec / norm
        return vec


# ============================================================
# Face Recognizer
# ============================================================
class FaceRecognizer:
    MAX_GALLERY = 500
    UPDATE_MIN_CONF = 0.90
    DUP_SIM_THRESH = 0.95

    def __init__(self, model_path):
        self.names = []
        self.centroids = None
        self.galleries = None
        self.stats_p10 = None
        self.stats_p50 = None
        self.stats_p90 = None
        self.available = False

        if not os.path.exists(model_path):
            print(f"FaceRecognizer: no classifier at {model_path}.")
            return
        try:
            with open(model_path, "rb") as f:
                data = pickle.load(f)
        except Exception as e:
            print(f"FaceRecognizer: failed to load ({e})")
            return
        if data.get("model_type") != "centroid_gallery":
            print(f"FaceRecognizer: unexpected type {data.get('model_type')}")
            return
        self.names = list(data["names"])
        self.centroids = np.asarray(data["centroids"], dtype=np.float32)
        self.galleries = [np.asarray(g, dtype=np.float32) for g in data["galleries"]]
        self.stats_p10 = np.asarray(data["stats_p10"], dtype=np.float32)
        self.stats_p50 = np.asarray(data["stats_p50"], dtype=np.float32)
        self.stats_p90 = np.asarray(data["stats_p90"], dtype=np.float32)
        self.available = True
        sizes = [g.shape[0] for g in self.galleries]
        print(f"FaceRecognizer: loaded for {self.names} (galleries: {sizes})")

    def predict(self, embedding, top_k=3):
        if not self.available or embedding is None:
            return None, -1.0
        q = embedding.astype(np.float32)
        q = q / (np.linalg.norm(q) + 1e-9)
        best_combined = -1.0
        best_idx = -1
        for i, (centroid, gallery) in enumerate(zip(self.centroids, self.galleries)):
            score_cent = float(centroid @ q)
            gallery_sims = gallery @ q
            k = min(top_k, len(gallery_sims))
            top = np.partition(gallery_sims, -k)[-k:]
            score_top = float(top.mean())
            combined = 0.7 * score_top + 0.3 * score_cent
            if combined > best_combined:
                best_combined = combined
                best_idx = i
        if best_idx < 0:
            return None, -1.0
        name = self.names[best_idx]
        p10 = float(self.stats_p10[best_idx])
        p50 = float(self.stats_p50[best_idx])
        p90 = float(self.stats_p90[best_idx])
        if best_combined >= p50:
            span = max(p90 - p50, 1e-6)
            frac = min(1.0, (best_combined - p50) / span)
            confidence = 0.75 + 0.20 * frac
        elif best_combined >= p10:
            span = max(p50 - p10, 1e-6)
            frac = (best_combined - p10) / span
            confidence = 0.55 + 0.20 * frac
        else:
            span = max(p50 - p10, 1e-6)
            overshoot = (p10 - best_combined) / span
            confidence = 0.55 * float(np.exp(-2.0 * overshoot))
        if confidence >= config.FACE_SVM_CONFIDENCE_THRES:
            return name, confidence
        return None, confidence

    def update_gallery(self, name, embedding, confidence):
        if not self.available or name not in self.names or embedding is None:
            return False
        if confidence < self.UPDATE_MIN_CONF:
            return False
        idx = self.names.index(name)
        g = self.galleries[idx]
        q = embedding.astype(np.float32)
        q = q / (np.linalg.norm(q) + 1e-9)
        if len(g) > 0 and float((g @ q).max()) >= self.DUP_SIM_THRESH:
            return False
        g = np.vstack([g, q])
        if g.shape[0] > self.MAX_GALLERY:
            g = g[-self.MAX_GALLERY:]
        self.galleries[idx] = g
        return True


# ============================================================
# Helpers
# ============================================================
def iou(boxA, boxB):
    ax1, ay1, aw, ah = boxA
    bx1, by1, bw, bh = boxB
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def sample_depth(depth_mm, box, frame_w, frame_h,
                 start_radius=5, max_radius=40):
    if depth_mm is None or box is None:
        return None
    x, y, w, h = box
    dh, dw = depth_mm.shape[:2]
    sx = dw / frame_w
    sy = dh / frame_h
    cx = x + w // 2
    cy = y + h // 2
    dcx = int(cx * sx)
    dcy = int(cy * sy)
    if not (0 <= dcx < dw and 0 <= dcy < dh):
        return None
    r = start_radius
    while r <= max_radius:
        y1 = max(0, dcy - r); y2 = min(dh, dcy + r + 1)
        x1 = max(0, dcx - r); x2 = min(dw, dcx + r + 1)
        roi = depth_mm[y1:y2, x1:x2]
        valid = roi[roi > 0]
        if valid.size > 0:
            return float(np.median(valid))
        r += 5
    return float(depth_mm[dcy, dcx])


def follow_decision(person_cx, frame_w, target_distance_mm):
    """
    Decide motor action for follow mode.

    Tuning (all overridable via config.py):
      - DEADBAND_PX = 100     -- wide center zone (was 40).
        At 640 px frame width, this is a 200 px (~31%) wide
        "just go straight" band where no turning happens.

      - TURN_MIN_SPEED = 25   -- very gentle turn at deadband edge.
      - TURN_ONLY_SPEED = 40  -- max turn speed at frame edge.

    Turn speed ramps proportionally between those two based on how
    far off-center the person is. Small corrections -> slow turn so
    the camera doesn't swing and lose face tracking. Large
    corrections -> up to 40% to catch up to a fast-walking person.
    """
    reverse_mm      = getattr(config, "REVERSE_DISTANCE_MM", 65)
    follow_min_mm   = getattr(config, "FOLLOW_MIN_MM", 95)
    reverse_speed   = getattr(config, "REVERSE_SPEED", 30)
    follow_base     = getattr(config, "FOLLOW_BASE_SPEED", 40)
    max_speed       = getattr(config, "MAX_SPEED", 100)
    speed_inc       = getattr(config, "SPEED_INCREASE", 10)
    deadband_px     = getattr(config, "DEADBAND_PX", 100)     # was 40
    turn_speed_max  = getattr(config, "TURN_ONLY_SPEED", 40)  # unchanged
    turn_speed_min  = getattr(config, "TURN_MIN_SPEED", 25)   # new
    frame_cx = frame_w // 2

    def _turn_speed(offset):
        """Proportional turn speed: 25% at deadband edge, up to 40% at frame edge."""
        excess = abs(offset) - deadband_px
        max_excess = max(1.0, (frame_w // 2) - deadband_px)
        frac = max(0.0, min(1.0, excess / max_excess))
        return int(turn_speed_min + frac * (turn_speed_max - turn_speed_min))

    # ---- No depth: turn-only based on x offset ----
    if target_distance_mm is None:
        if person_cx is None:
            return ("stop", 0, "no_target")
        if person_cx < frame_cx - deadband_px:
            spd = _turn_speed(person_cx - frame_cx)
            return ("turn_left", spd, f"turn_L {spd}% (no depth)")
        if person_cx > frame_cx + deadband_px:
            spd = _turn_speed(person_cx - frame_cx)
            return ("turn_right", spd, f"turn_R {spd}% (no depth)")
        return ("stop", 0, "no_depth")

    # ---- Too close: back up, turn if way off-center ----
    if target_distance_mm < reverse_mm:
        if person_cx is None:
            return ("backward", reverse_speed,
                    f"reverse ({target_distance_mm:.0f}mm)")
        if person_cx < frame_cx - deadband_px:
            spd = _turn_speed(person_cx - frame_cx)
            return ("turn_left", spd,
                    f"reverse+turn_L {spd}% ({target_distance_mm:.0f}mm)")
        if person_cx > frame_cx + deadband_px:
            spd = _turn_speed(person_cx - frame_cx)
            return ("turn_right", spd,
                    f"reverse+turn_R {spd}% ({target_distance_mm:.0f}mm)")
        return ("backward", reverse_speed,
                f"reverse ({target_distance_mm:.0f}mm)")

    # ---- Holding distance: gentle turn if needed ----
    if target_distance_mm < follow_min_mm:
        if person_cx is None:
            return ("stop", 0, f"hold ({target_distance_mm:.0f}mm)")
        if person_cx < frame_cx - deadband_px:
            spd = _turn_speed(person_cx - frame_cx)
            return ("turn_left", spd,
                    f"hold+turn_L {spd}% ({target_distance_mm:.0f}mm)")
        if person_cx > frame_cx + deadband_px:
            spd = _turn_speed(person_cx - frame_cx)
            return ("turn_right", spd,
                    f"hold+turn_R {spd}% ({target_distance_mm:.0f}mm)")
        return ("stop", 0, f"hold ({target_distance_mm:.0f}mm)")

    # ---- Following distance: drive forward, turn if way off-center ----
    extra = int((target_distance_mm - follow_min_mm) // 100) * speed_inc
    speed = min(follow_base + extra, max_speed)

    if person_cx is None:
        return ("forward", speed, f"fwd {speed}% ({target_distance_mm:.0f}mm)")
    if person_cx < frame_cx - deadband_px:
        spd = _turn_speed(person_cx - frame_cx)
        return ("turn_left", spd,
                f"turn_L {spd}% ({target_distance_mm:.0f}mm)")
    if person_cx > frame_cx + deadband_px:
        spd = _turn_speed(person_cx - frame_cx)
        return ("turn_right", spd,
                f"turn_R {spd}% ({target_distance_mm:.0f}mm)")
    return ("forward", speed,
            f"fwd {speed}% ({target_distance_mm:.0f}mm)")


class TrackConfirmationCache:
    HOLD_FRAMES = 60
    IOU_THRESH = 0.4
    CACHE_MIN_CONF = 0.85

    def __init__(self): self.entries = []

    def update(self, frame_count, box, name, confidence):
        if name != "Unknown" and confidence >= self.CACHE_MIN_CONF:
            self.entries.append((frame_count, box, name))
        self.entries = [e for e in self.entries
                        if frame_count - e[0] <= self.HOLD_FRAMES]

    def confirmed_name_for(self, frame_count, box):
        best_name = None; best_iou = 0.0
        for (f, b, name) in self.entries:
            if frame_count - f > self.HOLD_FRAMES:
                continue
            v = iou(b, box)
            if v > best_iou:
                best_iou = v; best_name = name
        if best_name is not None and best_iou >= self.IOU_THRESH:
            return best_name
        return None


# ============================================================
# Auto-Saver
# ============================================================
class AutoSaver:
    MIN_CONF_DIRECT = 0.92
    MIN_CONF_TRACK = 0.60
    MIN_INTERVAL_S = 3.0
    VARIETY_SIM_THRESH = 0.90
    RECENT_WINDOW = 20
    MAX_PER_SESSION = 50

    def __init__(self, enabled=True):
        self.enabled = enabled
        self.recent = {}; self.last_save_t = {}
        self.saved_count = {}; self.saved_direct = {}; self.saved_track = {}
        self.total_saved = 0; self.total_direct = 0; self.total_track = 0

    def maybe_save(self, name, face_crop, embedding, confidence,
                   confirmed_by_track=False):
        if not self.enabled or name is None or embedding is None:
            return False
        min_conf = self.MIN_CONF_TRACK if confirmed_by_track else self.MIN_CONF_DIRECT
        if confidence < min_conf: return False
        h, w = face_crop.shape[:2]
        if w < config.ENROLL_MIN_FACE_PX or h < config.ENROLL_MIN_FACE_PX:
            return False
        gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
        blur_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        if blur_var < config.ENROLL_BLUR_THRES: return False
        now = time.monotonic()
        if now - self.last_save_t.get(name, 0.0) < self.MIN_INTERVAL_S:
            return False
        count = self.saved_count.get(name, 0)
        if count >= self.MAX_PER_SESSION: return False
        recent = self.recent.get(name, [])
        if recent:
            recent_arr = np.stack(recent)
            if float((recent_arr @ embedding.astype(np.float32)).max()) > self.VARIETY_SIM_THRESH:
                return False
        person_dir = os.path.join(config.FACE_TRAINING_DIR, name)
        os.makedirs(person_dir, exist_ok=True)
        ts = time.strftime("%Y%m%d_%H%M%S"); seq = count + 1
        tag = "auto_trk" if confirmed_by_track else "auto_dir"
        fname = f"{tag}_{ts}_{seq:03d}.jpg"
        fpath = os.path.join(person_dir, fname)
        if cv2.imwrite(fpath, face_crop):
            recent.append(embedding.astype(np.float32))
            if len(recent) > self.RECENT_WINDOW: recent.pop(0)
            self.recent[name] = recent
            self.last_save_t[name] = now
            self.saved_count[name] = count + 1
            self.total_saved += 1
            if confirmed_by_track:
                self.total_track += 1
                self.saved_track[name] = self.saved_track.get(name, 0) + 1
            else:
                self.total_direct += 1
                self.saved_direct[name] = self.saved_direct.get(name, 0) + 1
            print(f"AUTO-SAVED: {fname}  (conf {confidence:.2f}, "
                  f"{'track' if confirmed_by_track else 'direct'}, "
                  f"blur {blur_var:.0f}, session {count + 1}/{self.MAX_PER_SESSION})")
            return True
        return False

    def summary(self):
        if self.total_saved == 0: return
        print(f"\nAuto-saver saved {self.total_saved} crops this session "
              f"({self.total_direct} direct, {self.total_track} track):")
        for n in self.saved_count:
            d = self.saved_direct.get(n, 0); t = self.saved_track.get(n, 0)
            print(f"  {n}: {self.saved_count[n]} ({d} direct, {t} track)")


# ============================================================
# Track
# ============================================================
class Track:
    MAX_SIG = 10

    def __init__(self, tid, box, name, conf, has_face, frame_count):
        self.id = tid; self.box = box
        self.name = name if name is not None else "Unknown"
        self.confidence = conf; self.age = 1; self.lost = 0
        self.has_face = has_face
        self.last_face_frame = frame_count if has_face else 0
        self.identity_set_frame = frame_count if has_face else 0
        self.identity_fresh = has_face and (name is not None)
        self.body_signatures = []; self.vx = 0.0; self.vy = 0.0
        self.identity_source = "face" if has_face else "none"
        self.last_scan_frame = -999
        self.identity_locked = False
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
        if len(self.body_signatures) > self.MAX_SIG: self.body_signatures.pop(0)
        return True


# ============================================================
# SimpleTracker
# ============================================================
class SimpleTracker:
    MIN_MATCH_SCORE = 0.30
    SMOOTH_ALPHA = 0.55
    VEL_ALPHA = 0.5
    REID_MAX_FRAMES = 240
    REID_MAX_DIST = 150
    BODY_REVIVE_THRESH = 0.90
    SIG_ACCUM_MIN_CONF = 0.85
    SIG_ACCUM_INTERVAL = 5
    UNKNOWN_MAX_LOST = 20
    CLOTHING_REVIVE_THRESH = 0.80

    def __init__(self, max_lost=600, debug=False):
        self.max_lost = max_lost; self.debug = debug
        self.tracks = []; self.next_id = 0
        self.recently_lost = []; self._last_sig_frame = {}

    def _predict(self, t):
        x, y, w, h = t.box
        return (int(x + t.vx), int(y + t.vy), w, h)

    def _match_score(self, boxA, boxB):
        iou_v = iou(boxA, boxB)
        ax, ay, aw, ah = boxA; bx, by, bw, bh = boxB
        acx, acy = ax + aw / 2, ay + ah / 2
        bcx, bcy = bx + bw / 2, by + bh / 2
        diag = max(1.0, (aw * aw + ah * ah) ** 0.5)
        d = ((acx - bcx) ** 2 + (acy - bcy) ** 2) ** 0.5
        center_score = max(0.0, 1.0 - d / diag)
        return 0.6 * iou_v + 0.4 * center_score

    def is_face_locked(self, face_box, iou_thresh=0.15):
        fx, fy, fw, fh = face_box
        for t in self.tracks:
            if not getattr(t, "identity_locked", False):
                continue
            fb = getattr(t, "last_face_box", None)
            if fb is None:
                tx, ty, tw, th = t.box
                fb = (tx, ty, tw, th)
            bx, by, bw, bh = fb
            ix1 = max(fx, bx); iy1 = max(fy, by)
            ix2 = min(fx + fw, bx + bw); iy2 = min(fy + fh, by + bh)
            iw = max(0, ix2 - ix1); ih = max(0, iy2 - iy1)
            inter = iw * ih
            if inter <= 0: continue
            union = fw * fh + bw * bh - inter
            iou_v = inter / union if union > 0 else 0.0
            if iou_v >= iou_thresh: return True
        return False

    def update(self, detections, frame_count):
        for t in self.tracks:
            t.lost += 1; t.has_face = False

        pairs = []
        for ti, track in enumerate(self.tracks):
            pred_box = self._predict(track)
            lock_bonus = 0.15 if getattr(track, "identity_locked", False) else 0.0
            for di, det in enumerate(detections):
                score = self._match_score(pred_box, det["box"])
                if score >= self.MIN_MATCH_SCORE:
                    pairs.append((score + lock_bonus, ti, di))
        pairs.sort(reverse=True)

        matched_tracks, matched_dets = set(), set()
        for _, ti, di in pairs:
            if ti in matched_tracks or di in matched_dets: continue
            matched_tracks.add(ti); matched_dets.add(di)
            t = self.tracks[ti]; det = detections[di]

            ox, oy, ow, oh = t.box; nx, ny, nw, nh = det["box"]
            a = self.SMOOTH_ALPHA
            new_box = (int(a * nx + (1 - a) * ox),
                       int(a * ny + (1 - a) * oy),
                       int(a * nw + (1 - a) * ow),
                       int(a * nh + (1 - a) * oh))
            mvx = new_box[0] - t.box[0]; mvy = new_box[1] - t.box[1]
            t.vx = self.VEL_ALPHA * mvx + (1 - self.VEL_ALPHA) * t.vx
            t.vy = self.VEL_ALPHA * mvy + (1 - self.VEL_ALPHA) * t.vy
            t.box = new_box

            if det.get("face_box") is not None:
                t.last_face_box = det["face_box"]
            if det.get("has_face"):
                t.has_face = True; t.last_face_frame = frame_count

            if det.get("scanned", False):
                t.last_scan_frame = frame_count
                if det.get("name") is not None:
                    candidate = det["name"]
                    conflict = any((other.id != t.id
                                    and other.name.casefold() == candidate.casefold()
                                    and getattr(other, "identity_locked", False))
                                   for other in self.tracks)
                    if conflict:
                        if self.debug:
                            print(f"[track #{t.id}] scan said '{candidate}' but locked elsewhere")
                    else:
                        t.name = candidate; t.confidence = det.get("conf", 0.0)
                        t.identity_fresh = True; t.identity_source = "face"
                        lock_min = getattr(config, "IDENTITY_LOCK_MIN_CONF", 0.80)
                        if t.confidence >= lock_min and not t.identity_locked:
                            t.identity_locked = True
                            t.lock_frame = frame_count; t.lock_source = "face"
                            if self.debug:
                                print(f"[track #{t.id}] LOCKED as '{t.name}' (conf {t.confidence:.2f})")
                else:
                    if not t.identity_locked:
                        t.name = "Unknown"; t.confidence = 0.0
                        t.identity_fresh = False; t.identity_source = "none"
                        t.body_signatures = []
                t.identity_set_frame = frame_count
            else:
                t.identity_fresh = False
                if t.identity_locked: t.identity_source = "face"
                elif t.name != "Unknown": t.identity_source = "memory"
                else: t.identity_source = "none"

            if (t.name != "Unknown" and t.confidence >= self.SIG_ACCUM_MIN_CONF
                    and det.get("body_embedding") is not None):
                last_f = self._last_sig_frame.get(t.id, -999)
                if frame_count - last_f >= self.SIG_ACCUM_INTERVAL:
                    if t.add_signature(det["body_embedding"]):
                        self._last_sig_frame[t.id] = frame_count

            if (getattr(t, "identity_locked", False) and t.name != "Unknown"
                    and det.get("body_crop") is not None):
                sig = extract_clothing_signature(det["body_crop"])
                if sig is not None:
                    t.clothing_sig = update_reference_signature(
                        t.clothing_sig, sig, alpha=0.10)
                    t.clothing_matches += 1

            t.lost = 0; t.last_seen_frame = frame_count; t.age += 1

        for di, det in enumerate(detections):
            if di in matched_dets: continue
            if (not det.get("scanned", False)
                    and not det.get("face_only_proxy", False)):
                bx, by, bw, bh = det["box"]
                if (bw < getattr(config, "MIN_BODY_BOX_W", 60)
                        or bh < getattr(config, "MIN_BODY_BOX_H", 120)
                        or bw * bh < getattr(config, "MIN_BODY_BOX_AREA", 10000)):
                    continue

            revived_name = None; revived_conf = 0.0
            revived_sigs = []; revived_clothing = None

            if (not det.get("scanned", False)
                    and not det.get("face_only_proxy", False)):
                dcx = det["box"][0] + det["box"][2] // 2
                dcy = det["box"][1] + det["box"][3] // 2
                best_score = self.BODY_REVIVE_THRESH
                new_clothing = None
                if det.get("body_crop") is not None:
                    new_clothing = extract_clothing_signature(det["body_crop"])
                for entry in self.recently_lost:
                    fc, lb, nm, cf, sigs, cloth_sig = entry
                    if frame_count - fc > self.REID_MAX_FRAMES: continue
                    lcx = lb[0] + lb[2] // 2; lcy = lb[1] + lb[3] // 2
                    d = ((dcx - lcx) ** 2 + (dcy - lcy) ** 2) ** 0.5
                    if d > self.REID_MAX_DIST: continue
                    if det.get("body_embedding") is not None:
                        q = det["body_embedding"].astype(np.float32)
                        q = q / (np.linalg.norm(q) + 1e-9)
                        for sig in sigs:
                            v = float(sig @ q)
                            if v > best_score:
                                best_score = v; revived_name = nm
                                revived_conf = max(0.5, min(0.85, v))
                                revived_sigs = sigs; revived_clothing = cloth_sig
                    if (cloth_sig is not None and new_clothing is not None):
                        cloth_score = compare_signatures(cloth_sig, new_clothing)
                        if cloth_score > self.CLOTHING_REVIVE_THRESH:
                            cloth_conf = min(0.85, 0.55 + 0.30 * cloth_score)
                            if cloth_conf > revived_conf:
                                revived_name = nm; revived_conf = cloth_conf
                                revived_sigs = sigs; revived_clothing = cloth_sig

            new_name = None; new_conf = 0.0
            if det.get("scanned", False):
                candidate = det.get("name")
                if candidate is not None:
                    conflict = any((other.name.casefold() == candidate.casefold()
                                    and getattr(other, "identity_locked", False))
                                   for other in self.tracks)
                    if not conflict:
                        new_name = candidate; new_conf = det.get("conf", 0.0)
            elif revived_name is not None:
                new_name = revived_name; new_conf = revived_conf

            t = Track(self.next_id, det["box"], new_name, new_conf,
                      det.get("has_face", False), frame_count)
            if det.get("scanned", False):
                t.identity_source = "face" if new_name else "none"
                t.last_scan_frame = frame_count
                lock_min = getattr(config, "IDENTITY_LOCK_MIN_CONF", 0.80)
                if new_name is not None and new_conf >= lock_min:
                    t.identity_locked = True
                    t.lock_frame = frame_count; t.lock_source = "face"
            elif new_name is not None:
                t.identity_fresh = False
                t.body_signatures = list(revived_sigs)
                t.identity_source = "body"
                t.identity_locked = True
                t.lock_frame = frame_count; t.lock_source = "body"
                t.clothing_sig = revived_clothing

            if t.name != "Unknown" and det.get("body_embedding") is not None:
                if t.add_signature(det["body_embedding"]):
                    self._last_sig_frame[t.id] = frame_count

            self.next_id += 1; self.tracks.append(t)

        lock_release_frames = int(
            getattr(config, "IDENTITY_LOCK_RELEASE_S", 3.0)
            * getattr(config, "ASSUMED_FPS", 8.0))
        for t in self.tracks:
            if t.identity_locked and t.lost > lock_release_frames:
                t.identity_locked = False; t.lock_source = "none"
                t.name = "Unknown"; t.confidence = 0.0
                t.identity_source = "none"; t.identity_fresh = False
                t.body_signatures = []

        alive = []
        for t in self.tracks:
            limit = self.max_lost if t.name != "Unknown" else self.UNKNOWN_MAX_LOST
            if t.lost <= limit:
                alive.append(t)
            else:
                if (t.name != "Unknown"
                        and (t.body_signatures or t.clothing_sig is not None)):
                    self.recently_lost.append((frame_count, t.box, t.name,
                                               t.confidence,
                                               list(t.body_signatures),
                                               t.clothing_sig))
                self._last_sig_frame.pop(t.id, None)
        self.tracks = alive
        self.recently_lost = [e for e in self.recently_lost
                              if frame_count - e[0] <= self.REID_MAX_FRAMES]
        return self.tracks


# ============================================================
# Target Selector
# ============================================================
class TargetSelector:
    def __init__(self, follow_name=None):
        self.follow_name = follow_name
        self.locked_name = None
        self.locked_since = 0
        self.SWITCH_MARGIN = 0.08
        self.HOLD_FRAMES = 30

    def set_name(self, name):
        if name != self.follow_name:
            print(f"Target switched to: {name}")
            self.follow_name = name
            self.locked_name = None
            self.locked_since = 0

    def choose(self, frame_count, tracks):
        candidates = [t for t in tracks
                      if t.name != "Unknown" and t.lost == 0]
        if not candidates: return None
        if self.follow_name is not None:
            wanted = [t for t in candidates
                      if t.name.casefold() == self.follow_name.casefold()]
            if not wanted: return None
            candidates = wanted
        locked = [t for t in candidates
                  if getattr(t, "identity_locked", False)]
        if locked: candidates = locked
        best = max(candidates, key=lambda t: t.confidence)
        if self.locked_name is None:
            self.locked_name = best.name
            self.locked_since = frame_count
            return best
        held = [t for t in candidates if t.name == self.locked_name]
        if not held:
            self.locked_name = best.name
            self.locked_since = frame_count
            return best
        held_best = max(held, key=lambda t: t.confidence)
        held_duration = frame_count - self.locked_since
        if (held_duration >= self.HOLD_FRAMES
                and best.name != self.locked_name
                and best.confidence - held_best.confidence > self.SWITCH_MARGIN):
            self.locked_name = best.name
            self.locked_since = frame_count
            return best
        return held_best


# ============================================================
# Depth helpers
# ============================================================
def get_sector_distances(depth, person_box, depth_w, depth_h):
    if depth is None:
        return {"left": np.inf, "center": np.inf, "right": np.inf}
    row_start = int(depth_h * 0.35)
    row_end = int(depth_h * 0.75)
    band = depth[row_start:row_end, :].copy()
    if person_box is not None:
        x, y, w, h = person_box
        scale_x = depth_w / config.FRAME_W
        dx1 = int(x * scale_x)
        dx2 = int((x + w) * scale_x)
        pad = 40
        band[:, max(0, dx1 - pad):min(depth_w, dx2 + pad)] = 0
    third = depth_w // 3
    sectors = {}
    for name, (c1, c2) in [("left", (0, third)),
                           ("center", (third, 2 * third)),
                           ("right", (2 * third, depth_w))]:
        region = band[:, c1:c2]
        valid = region[region > 0]
        sectors[name] = float(np.min(valid)) if valid.size > 0 else np.inf
    return sectors


def calculate_speed(distance_mm):
    if distance_mm is None: return config.FOLLOW_BASE_SPEED
    if distance_mm <= config.REVERSE_DISTANCE_MM: return config.REVERSE_SPEED
    elif distance_mm < config.FOLLOW_MIN_MM: return 0
    else:
        span = max(1.0, config.FOLLOW_MAX_MM - config.FOLLOW_MIN_MM)
        frac = min(1.0, (distance_mm - config.FOLLOW_MIN_MM) / span)
        return int(config.MIN_FOLLOW_SPEED + frac * (config.MAX_FOLLOW_SPEED
                                                    - config.MIN_FOLLOW_SPEED))


# ============================================================
# Driving-status helper (for MPU motor gating)
# ============================================================
def _is_moving_status(status):
    if not status:
        return False
    if status in (
        "manual_fwd", "manual_back",
        "manual_left", "manual_right",
        "manual_strafe_L", "manual_strafe_R",
        "manual_diag_FL", "manual_diag_FR",
        "manual_diag_BL", "manual_diag_BR",
        "manual_spin_L", "manual_spin_R",
    ):
        return True
    for prefix in ("fwd ", "turn_L ", "turn_R ",
                   "reverse", "hold+turn_"):
        if status.startswith(prefix):
            return True
    return False


# ============================================================
# Touch handler
# ============================================================
def on_touch(pressed):
    if not pressed: return
    now = time.monotonic()
    if now - _touch_state["last_toggle_t"] < _touch_state["debounce_s"]:
        print("[touch] ignored (debounce)")
        return
    if not state.get("person_locked", False):
        target = state.get("follow_name") or "the registered person"
        print(f"[touch] ignored (waiting for {target})")
        return
    _touch_state["last_toggle_t"] = now
    motors = None
    try:
        from web_server import get_motors
        motors = get_motors()
    except Exception:
        pass
    if motors is None:
        print("[touch] ignored (no motors instance)")
        return
    if _touch_state["servo_open"]:
        motors.servo_close(); _touch_state["servo_open"] = False
        state["servo_open"] = False; print("[touch] servo CLOSED")
    else:
        motors.servo_open(); _touch_state["servo_open"] = True
        state["servo_open"] = True; print("[touch] servo OPENED")


# ============================================================
# Enrollment
# ============================================================
def run_enrollment(cam, face_detector, person_name, target_count):
    person_name = person_name.strip()
    if not person_name:
        print("Enrollment name cannot be empty.")
        return
    person_dir = os.path.join(config.FACE_TRAINING_DIR, person_name)
    os.makedirs(person_dir, exist_ok=True)
    existing = [f for f in os.listdir(person_dir)
                if f.lower().endswith((".jpg", ".png", ".jpeg"))]
    start_index = len(existing)

    print(f"\nEnrolling '{person_name}'")
    state["enroll_name"] = person_name
    state["enroll_captured"] = 0
    state["enroll_target"] = target_count

    captured = 0; attempts = 0
    max_attempts = target_count * 40
    last_saved_gray = None

    local_window = False
    if SHOW_LOCAL:
        try:
            cv2.namedWindow("Enrollment", cv2.WINDOW_NORMAL)
            local_window = True
        except Exception:
            local_window = False

    try:
        while captured < target_count and attempts < max_attempts:
            if _stop_event.is_set():
                print("[enroll] stop requested"); break
            attempts += 1
            frame = cam.read_color()
            if frame is None:
                time.sleep(0.02); continue
            faces = face_detector.infer(frame)
            best = max(faces, key=lambda f: f[2] * f[3]) if faces else None

            display = frame.copy()
            status_text = "No face detected"
            status_color = (0, 0, 255)
            box_color = (128, 128, 128)
            blur_var = 0.0

            if best is not None:
                x, y, w, h, conf = best
                x = max(0, x); y = max(0, y)
                x2 = min(frame.shape[1], x + w); y2 = min(frame.shape[0], y + h)
                face_crop = frame[y:y2, x:x2]
                if face_crop.size > 0:
                    gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
                    blur_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
                    ok_size = (w >= config.ENROLL_MIN_FACE_PX
                               and h >= config.ENROLL_MIN_FACE_PX)
                    ok_blur = blur_var >= config.ENROLL_BLUR_THRES
                    ok_diverse = True
                    if last_saved_gray is not None:
                        small = cv2.resize(gray, (64, 64))
                        diff = float(np.mean(np.abs(
                            small.astype(np.float32)
                            - last_saved_gray.astype(np.float32))))
                        ok_diverse = diff >= config.ENROLL_DIVERSITY_PX
                    if ok_size and ok_blur and ok_diverse:
                        fname = os.path.join(
                            person_dir,
                            f"enroll_{start_index + captured:04d}.jpg")
                        if cv2.imwrite(fname, face_crop):
                            last_saved_gray = cv2.resize(gray, (64, 64))
                            captured += 1
                            state["enroll_captured"] = captured
                            box_color = (0, 255, 0)
                            status_text = f"SAVED {captured}/{target_count}"
                            status_color = (0, 255, 0)
                    else:
                        box_color = (0, 200, 255)
                        status_text = "Skip: " + " / ".join(
                            r for r in [
                                None if ok_size else "too small",
                                None if ok_blur else "blurry",
                                None if ok_diverse else "too similar"]
                            if r)
                        status_color = (0, 200, 255)
                    cv2.rectangle(display, (x, y), (x2, y2), box_color, 2)

            cv2.putText(display, f"ENROLL: {person_name} {captured}/{target_count}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (255, 255, 255), 2)
            cv2.putText(display, status_text, (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2)
            with frame_lock:
                frame_holder["frame"] = display
            if local_window:
                try:
                    cv2.imshow("Enrollment", display)
                    if cv2.waitKey(10) & 0xFF == ord('q'): break
                except Exception:
                    local_window = False
            else:
                time.sleep(0.03)
    finally:
        if local_window:
            try: cv2.destroyWindow("Enrollment")
            except Exception: pass
        state["enroll_name"] = None
        state["enroll_captured"] = 0
        state["enroll_target"] = 0
    print(f"\nEnrollment finished: {captured} crops saved to {person_dir}")


# ============================================================
# Listing / Removal
# ============================================================
def run_list_people():
    train_dir = config.FACE_TRAINING_DIR
    svm_path = config.SVM_MODEL_PATH
    trained_names = []
    if os.path.exists(svm_path):
        try:
            with open(svm_path, "rb") as f:
                data = pickle.load(f)
            trained_names = list(data.get("names", []))
            print(f"Trained classifier: {svm_path}")
            print(f"  Classes: {trained_names}")
        except Exception as e:
            print(f"Could not read classifier: {e}")
    print()
    if not os.path.isdir(train_dir):
        print(f"No training directory at {train_dir}")
        return
    people = sorted([d for d in os.listdir(train_dir)
                     if os.path.isdir(os.path.join(train_dir, d))])
    if not people:
        print("No enrolled people yet.")
        return
    print(f"Enrolled people ({train_dir}):")
    for idx, p in enumerate(people, start=1):
        all_crops = [f for f in os.listdir(os.path.join(train_dir, p))
                     if f.lower().endswith((".jpg", ".png", ".jpeg"))]
        marker = "  [trained]" if p in trained_names else ""
        print(f"  [{idx}] {p:20s} {len(all_crops):4d} crops{marker}")


def run_remove_person(name, delete_auto=False):
    name = name.strip()
    person_dir = os.path.join(config.FACE_TRAINING_DIR, name)
    if not os.path.isdir(person_dir):
        print(f"No enrolled person named '{name}'.")
        return
    crops = [f for f in os.listdir(person_dir)
             if f.lower().endswith((".jpg", ".png", ".jpeg"))]
    if delete_auto:
        auto_crops = [f for f in crops if f.startswith(("auto_", "live_"))]
        for f in auto_crops:
            os.remove(os.path.join(person_dir, f))
        print(f"Removed {len(auto_crops)} auto-saved crops for '{name}'.")
        return
    print(f"Removing '{name}': {len(crops)} crops")
    shutil.rmtree(person_dir)
    remaining = [d for d in os.listdir(config.FACE_TRAINING_DIR)
                 if os.path.isdir(os.path.join(config.FACE_TRAINING_DIR, d))]
    if not remaining and os.path.exists(config.SVM_MODEL_PATH):
        os.remove(config.SVM_MODEL_PATH)
        print("Removed stale classifier (no people left).")


_last_rfid_tap = {'uid': None, 't': 0.0, 'debounce_s': 2.0}


def handle_rfid_uid(uid):
    """RFID toggle: tap to follow, tap again to standby."""
    uid = uid.strip().upper()
    if uid not in _load_auth_uids():
        print(f"[rfid] UID {uid} not authorized")
        return
    now = time.time()
    if (_last_rfid_tap["uid"] == uid
            and now - _last_rfid_tap["t"] < _last_rfid_tap["debounce_s"]):
        print(f"[rfid] duplicate tap {uid} -- ignored")
        return
    _last_rfid_tap["uid"] = uid
    _last_rfid_tap["t"] = now
    mapping = _load_rfid_persons()
    person = mapping.get(uid)
    if person is None:
        print(f"[rfid] release card -- standby")
        command_queue.put(("follow", None))
        command_queue.put(("announce_standby", None))
        return
    current = state.get("follow_name")
    is_following = bool(state.get("following", False))
    same = (current is not None
            and current.casefold() == person.casefold())
    if is_following and same:
        print(f"[rfid] re-tap {person} -- standby")
        command_queue.put(("follow", None))
        command_queue.put(("announce_standby", None))
    else:
        print(f"[rfid] follow target -> {person}")
        command_queue.put(("follow", person))
        command_queue.put(("announce_following", person))



# ============================================================
# Main
# ============================================================
def main():
    global SHOW_LOCAL

    parser = argparse.ArgumentParser()
    parser.add_argument("--enroll", metavar="NAME")
    parser.add_argument("--samples", type=int,
                        default=config.ENROLL_DEFAULT_COUNT)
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
    parser.add_argument("--show-local", action="store_true",
                        help="show local OpenCV window (default: headless)")
    parser.add_argument("--no-hello", action="store_true",
                        help="disable Hello NAME greeting in standby")
    parser.add_argument("--no-siren", action="store_true",
                        help="disable follow-mode siren (speaker + light)")
    parser.add_argument("--siren-pin", type=int, default=17,
                        help="Pi 5 BCM GPIO pin for siren relay "
                             "(default 17 = physical pin 11)")
    parser.add_argument("--siren-active-high", action="store_true",
                        help="relay is ACTIVE-HIGH (default: active-low)")
    parser.add_argument("--theft-while-following", action="store_true",
                        help="keep anti-theft armed even while following "
                             "(default: suppressed entirely while following)")
    args = parser.parse_args()

    SHOW_LOCAL = bool(args.show_local)
    print(f"[mode] local window: "
          f"{'ON' if SHOW_LOCAL else 'OFF (headless)'}")

    _install_signal_handlers()

    if args.list_people: run_list_people(); return
    if args.remove_person: run_remove_person(args.remove_person, False); return
    if args.clear_auto: run_remove_person(args.clear_auto, True); return

    if args.register_only:
        train_dir = config.FACE_TRAINING_DIR
        if os.path.isdir(train_dir):
            for d in os.listdir(train_dir):
                full = os.path.join(train_dir, d)
                if os.path.isdir(full):
                    shutil.rmtree(full)
        if os.path.exists(config.SVM_MODEL_PATH):
            os.remove(config.SVM_MODEL_PATH)
        args.enroll = args.register_only

    planner_on = not args.no_planner

    cam = Camera()
    face_detector = FaceDetector(config.CORAL_FACE_DETECTION_MODEL,
                                 config.CORAL_FACE_LABELS)
    body_detector = BodyDetector(config.CORAL_DETECTION_MODEL,
                                 config.CORAL_LABELS)

    if args.enroll:
        run_enrollment(cam, face_detector, args.enroll, args.samples)
        cam.stop(); return
    if args.test_motors:
        motors = SerialMotors()
        try: motors.test_motors()
        except AttributeError: pass
        try: motors.cleanup()
        except Exception: pass
        cam.stop(); return

    arcface = ArcFaceEmbedder(config.ARCFACE_MODEL_PATH)
    scrfd = SCRFDDetector(config.SCRFD_MODEL_PATH,
                          input_size=config.SCRFD_INPUT_SIZE,
                          conf_thres=config.SCRFD_CONF_THRES,
                          iou_thres=config.SCRFD_IOU_THRES)
    face_recognizer = FaceRecognizer(config.SVM_MODEL_PATH)

    body_reid = None
    if not args.no_body_reid:
        try: body_reid = BodyReID(config.REID_PATH)
        except Exception as e:
            print(f"Body ReID disabled: {e}")
            body_reid = None
    print(f"Body ReID: {'ENABLED' if body_reid else 'DISABLED'}")

    motors = SerialMotors(
        on_rfid_enrolled=on_rfid_enrolled,
        on_rfid_timeout=on_rfid_timeout,
        on_rfid=handle_rfid_uid,
        on_touch=on_touch)
    set_motors_instance(motors)
    state["motors_available"] = motors.available

    planner = PathPlanner(
        cam_height_mm=getattr(config, "CAMERA_HEIGHT_MM", 200),
        cam_tilt_deg=getattr(config, "CAMERA_TILT_DEG", 15),
        cam_hfov_deg=getattr(config, "CAMERA_HFOV_DEG", 60),
        grid_size=getattr(config, "OCCUPANCY_GRID_SIZE", 60),
        res_mm=getattr(config, "OCCUPANCY_GRID_RES_MM", 50),
        robot_radius_mm=getattr(config, "ROBOT_RADIUS_MM", 200))
    try:
        planner.load_calibration(os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "camera_calib.yml"))
    except Exception as e:
        print(f"[planner] calibration load failed: {e}")

    alerts = None
    try:
        alerts = MedPalAlertSystem()
        print("[alerts] MedPalAlertSystem ready (anti-theft active)")
    except Exception as e:
        print(f"[alerts] disabled: {e}")
        alerts = None

    # ---- Boot greeting (once per power-on cycle; marker in /run) ----
    if alerts is not None:
        try:
            alerts.announce_boot()
        except Exception as e:
            print(f"[alerts] boot greeting failed: {e}")

    siren_enabled = not args.no_siren
    _here = os.path.dirname(os.path.abspath(__file__))
    siren_audio = SirenAudio(
        wav_path=os.path.join(_here, "siren_normalised.wav"),
        device=AUDIO_DEVICE,
        source_wav=os.path.join(_here, "siren_source.wav"),
    )
    siren_gpio = None
    if siren_enabled:
        siren_gpio = GPIOSiren(pin=args.siren_pin,
                               active_high=args.siren_active_high)
        if not siren_gpio.is_available():
            print("[siren] GPIO unavailable -- light disabled, "
                  "speaker still active")

    siren_state = {"speaker_on": False, "light_on": False}
    siren_last_wanted_frame = -999
    SIREN_HOLD_FRAMES = 8

    def _siren_stop_for_tts():
        if siren_state["speaker_on"]:
            try: siren_audio.stop()
            except Exception: pass
            siren_state["speaker_on"] = False

    if alerts is not None and alerts.speech is not None:
        alerts.speech.on_before_speak = _siren_stop_for_tts

    state["siren_speaker_on"] = False
    state["siren_light_on"] = False
    state["siren_enabled"] = siren_enabled
    light_status = "ON" if (siren_gpio and siren_gpio.is_available()) else "OFF"
    print(f"Siren: speaker={'ON' if siren_enabled else 'OFF'} | "
          f"light={light_status}  "
          f"(audio={AUDIO_DEVICE}, gpio={args.siren_pin})")

    if not args.no_web:
        import socket as _sock_check
        _probe = _sock_check.socket(_sock_check.AF_INET, _sock_check.SOCK_STREAM)
        try:
            _probe.setsockopt(_sock_check.SOL_SOCKET, _sock_check.SO_REUSEADDR, 1)
            _probe.bind(("0.0.0.0", args.web_port))
            _probe.close()
        except OSError:
            _probe.close()
            print(f"\nFATAL: port {args.web_port} is already in use.\n"
                  f"  Another MedPal instance may be running.\n"
                  f"  Try:  sudo systemctl stop medpal.service\n"
                  f"        pkill -9 -f MainCode3.py\n"
                  f"        pkill -9 -f tracker_geminiV3.5.py\n"
                  f"  Or:   python3 MainCode3.py --web-port 5001\n")
            try: cam.stop()
            except Exception: pass
            return
        start_web_server(host="0.0.0.0", port=args.web_port)

    follow_name = args.follow.strip() if args.follow else None
    if not face_recognizer.available or not face_recognizer.names:
        print("\nNo classifier / no enrolled people. Cannot follow.")
    if follow_name is None and face_recognizer.names:
        if len(face_recognizer.names) == 1:
            follow_name = face_recognizer.names[0]
            print(f"Only one enrolled person -> following '{follow_name}'.")
        else:
            if sys.stdin.isatty():
                print(f"Tip: use --follow NAME to skip this prompt "
                      f"entirely, or press Ctrl+C to quit.")
                try:
                    while True:
                        pick = input("Enter name to follow (or 'q' to quit): ").strip()
                        if pick.casefold() == 'q':
                            cam.stop(); return
                        matches = [n for n in face_recognizer.names
                                   if n.casefold() == pick.casefold()]
                        if matches:
                            follow_name = matches[0]; break
                        print(f"'{pick}' is not enrolled. Try again.")
                except (KeyboardInterrupt, EOFError):
                    print("\n[prompt] aborted by user")
                    cam.stop(); return
            else:
                follow_name = face_recognizer.names[0]
    elif follow_name is not None and face_recognizer.names:
        matches = [n for n in face_recognizer.names
                   if n.casefold() == follow_name.casefold()]
        if not matches:
            print(f"'{follow_name}' is not enrolled.")
            follow_name = None
        else:
            follow_name = matches[0]

    selector = TargetSelector(follow_name=follow_name)
    state["follow_name"] = follow_name
    auto_save_enabled = (getattr(config, "AUTO_SAVE_RECOGNIZED_CROPS", True)
                         and not args.no_auto_save)
    auto_saver = AutoSaver(enabled=auto_save_enabled)

    tracker = SimpleTracker(max_lost=600, debug=args.debug_tracks)
    following = False
    last_drive_status = None
    frame_interval = 0.12
    frame_count = 0
    track_cache = TrackConfirmationCache()

    cached_path = []; cached_grid = None; cached_origin = None
    plan_every = 3

    face_max_mm = getattr(config, "FACE_RECOGNIZE_MAX_MM", 1200)
    scan_cooldown_s = getattr(config, "FACE_SCAN_COOLDOWN_S", 2.0)
    scan_cooldown_frames = int(scan_cooldown_s * 8)
    lock_min_conf = getattr(config, "IDENTITY_LOCK_MIN_CONF", 0.80)
    lock_release_s = getattr(config, "IDENTITY_LOCK_RELEASE_S", 3.0)
    min_body_w = getattr(config, "MIN_BODY_BOX_W", 60)
    min_body_h = getattr(config, "MIN_BODY_BOX_H", 120)
    min_body_area = getattr(config, "MIN_BODY_BOX_AREA", 10000)

    state["manual_cmd"] = None
    state["manual_cmd_t"] = 0.0
    state["person_locked"] = False
    state["person_locked_name"] = None
    state["theft_suppressed"] = False

    # Servo auto-close timer
    state["servo_open_since"] = None
    SERVO_AUTO_CLOSE_S = float(getattr(config, "SERVO_AUTO_CLOSE_S", 10.0))
    _servo_status = (f"Servo auto-close: {SERVO_AUTO_CLOSE_S:.0f}s"
                     if SERVO_AUTO_CLOSE_S > 0
                     else "Servo auto-close: DISABLED")
    print(_servo_status)

    last_depth_diag = 0.0
    motors_driving_last_frame = False

    hello_enabled = not getattr(args, 'no_hello', False)
    last_greeted = {}
    GREET_COOLDOWN_S = float(getattr(config, 'GREET_COOLDOWN_S', 20.0))

    _pi_ip = "10.42.0.1"
    try:
        import socket
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.settimeout(0.2)
        s.connect(("8.8.8.8", 80))
        _pi_ip = s.getsockname()[0]
        s.close()
    except Exception:
        pass
    print(f"\nWeb UI:  http://{_pi_ip}:{args.web_port}/")
    print(f"Running. Following: {selector.follow_name}")
    if SHOW_LOCAL:
        print("Controls: q=quit, f=follow, s=stop, 1..9=switch, p=planner")
    else:
        print("Headless mode: control via web UI or SIGTERM to stop.")
    print(f"Planner: {'ON' if planner_on else 'OFF'}")
    print(f"Face scan gate: {face_max_mm} mm, cooldown {scan_cooldown_s:.1f} s")
    print(f"Identity lock: min conf {lock_min_conf:.2f}, "
          f"release after {lock_release_s:.1f} s unseen")
    print(f"Skip scans when locked: "
          f"{getattr(config, 'SKIP_SCANS_WHEN_LOCKED', True)}")
    print(f"Anti-theft: {'ENABLED' if alerts is not None else 'DISABLED'}"
          f"  (suppressed while following: "
          f"{'NO' if args.theft_while_following else 'YES'})")

    try:
        while not _stop_event.is_set():
            frame_start = time.monotonic()
            frame_count += 1

            # --- ANTI-THEFT CHECK (suppressed while following) ---
            if alerts is not None:
                suppress_theft = bool(
                    following and not args.theft_while_following
                )
                state["theft_suppressed"] = suppress_theft
                alerts.check_lift(
                    motors_active=motors_driving_last_frame,
                    suppress=suppress_theft,
                )
                if alerts._theft_active:
                    if state.get("mode") != "stopped":
                        print("[SECURITY] Anti-theft triggered -- stopping motors")
                    state["mode"] = "stopped"
                    state["manual_cmd"] = None
                    following = False
                    state["following"] = False
                    motors.stop()
                elif state.get("mode") == "stopped":
                    state["mode"] = "idle"
                    print("[SECURITY] Anti-theft cleared. System unlocked.")

            frame = cam.read_color()
            if frame is None:
                time.sleep(0.01)
                continue

            while not command_queue.empty():
                try: cmd_type, payload = command_queue.get_nowait()
                except Exception: break

                if alerts is not None and alerts._theft_active:
                    if cmd_type in ("motor", "follow",
                                    "announce_following",
                                    "announce_standby"):
                        print(f"[SECURITY] {cmd_type} ignored -- anti-theft active")
                        continue

                if cmd_type == "motor":
                    if payload == "stop":
                        state["manual_cmd"] = None
                        state["following"] = False
                        following = False
                        state["mode"] = "idle"
                        motors.stop()
                    else:
                        state["manual_cmd"] = payload
                        state["manual_cmd_t"] = time.monotonic()
                        if following:
                            following = False
                            state["following"] = False
                        state["mode"] = "manual"
                elif cmd_type == "servo":
                    if payload == "open":
                        motors.servo_open()
                        state["servo_open"] = True
                        state["servo_open_since"] = time.monotonic()
                        _touch_state["servo_open"] = True
                    elif payload == "close":
                        motors.servo_close()
                        state["servo_open"] = False
                        state["servo_open_since"] = None
                        _touch_state["servo_open"] = False
                    elif payload == "toggle":
                        if state["servo_open"]:
                            motors.servo_close()
                            state["servo_open"] = False
                            state["servo_open_since"] = None
                            _touch_state["servo_open"] = False
                        else:
                            motors.servo_open()
                            state["servo_open"] = True
                            state["servo_open_since"] = time.monotonic()
                            _touch_state["servo_open"] = True
                elif cmd_type == "follow":
                    if payload is None:
                        prev_name = state.get("follow_name")
                        following = False
                        state["following"] = False
                        state["follow_name"] = None
                        selector.set_name(None)
                        motors.stop()
                        # Dropped back to standby. Clear the greeting
                        # cooldown for the person we were following, so
                        # "Hello NAME" fires on the next frame while they
                        # are still visible in front of the camera.
                        if prev_name and prev_name in last_greeted:
                            last_greeted.pop(prev_name, None)
                            print(f"[hello] cooldown cleared for {prev_name}")
                    else:
                        selector.set_name(payload)
                        state["follow_name"] = payload
                        state["following"] = True
                        following = True
                elif cmd_type == "enroll":
                    state["mode"] = f"enroll:{payload['name']}"
                    run_enrollment(cam, face_detector, payload["name"],
                                   payload["samples"])
                    state["mode"] = "idle"
                elif cmd_type == "train":
                    # Selective retrain, blocking, with speech.
                    train_name = None
                    if isinstance(payload, dict):
                        train_name = payload.get("name")
                    elif isinstance(payload, str) and payload and payload.lower() not in ("all", ""):
                        train_name = payload
                    label = train_name if train_name else "all people"
                    print(f"\n[train] ========== TRAINING START: {label} ==========")

                    # 1. Stop robot + siren
                    state["mode"] = "training"
                    state["manual_cmd"] = None
                    following = False
                    state["following"] = False
                    try: motors.stop()
                    except Exception: pass
                    try:
                        if siren_state["speaker_on"]:
                            siren_audio.stop()
                            siren_state["speaker_on"] = False
                            state["siren_speaker_on"] = False
                            print("[train] siren stopped")
                        if siren_gpio is not None and siren_state["light_on"]:
                            siren_gpio.off()
                            siren_state["light_on"] = False
                            state["siren_light_on"] = False
                            print("[train] light off")
                    except Exception as e:
                        print(f"[train] siren stop failed: {e}")

                    # 2. Announce start (reset warning flag so failures are visible)
                    if alerts is not None and alerts.speech is not None:
                        try:
                            alerts.speech._warned_playback = False
                            alerts.announce_training_start()
                            print("[train] queued: System training data.")
                        except Exception as e:
                            print(f"[train] announce_training_start failed: {e}")

                    # 3. Wait up to 5s for it to finish speaking
                    if alerts is not None and alerts.speech is not None:
                        _t = time.time()
                        while time.time() - _t < 5.0:
                            try:
                                speaking = getattr(alerts.speech, "_speaking", False)
                                queued = len(alerts.speech._queue)
                                if not speaking and queued == 0 and time.time() - _t > 0.3:
                                    break
                            except Exception:
                                break
                            time.sleep(0.05)
                        print("[train] start announcement done (or timed out)")

                    # 4. Run training subprocess with hard timeout (300s)
                    script_dir = os.path.dirname(os.path.abspath(__file__))
                    train_script = os.path.join(script_dir, "train_face_svm.py")
                    training_ok = False
                    if os.path.exists(train_script):
                        cmd = [sys.executable, train_script]
                        if train_name:
                            cmd.extend(["--name", train_name])
                        print(f"[train] running: {chr(32).join(cmd)}")
                        try:
                            proc = subprocess.Popen(
                                cmd, cwd=script_dir,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, bufsize=1)
                            try:
                                out, _ = proc.communicate(timeout=300)
                                if out:
                                    for line in out.splitlines():
                                        print(f"[train] {line}")
                                training_ok = (proc.returncode == 0)
                                print(f"[train] subprocess exit: {proc.returncode}")
                            except subprocess.TimeoutExpired:
                                proc.kill()
                                print("[train] TIMEOUT (300s) -- killed")
                                training_ok = False
                        except Exception as e:
                            print(f"[train] subprocess failed: {e}")
                    else:
                        print(f"[train] script missing: {train_script}")

                    # 5. Announce completion
                    if alerts is not None and alerts.speech is not None:
                        try:
                            alerts.speech._warned_playback = False
                            alerts.announce_training_complete()
                            print("[train] queued: System train complete.")
                        except Exception as e:
                            print(f"[train] announce_training_complete failed: {e}")

                    # 6. Reload classifier if training succeeded
                    if training_ok:
                        try:
                            face_recognizer = FaceRecognizer(config.SVM_MODEL_PATH)
                            print(f"[reload] classifier: {face_recognizer.names}")
                        except Exception as e:
                            print(f"[reload] failed: {e}")

                    state["mode"] = "idle"
                    print(f"[train] ========== TRAINING END ==========\n")

                elif cmd_type == "reload_classifier":
                    try:
                        face_recognizer = FaceRecognizer(config.SVM_MODEL_PATH)
                        print(f"[reload] classifier reloaded: "
                              f"{face_recognizer.names}")
                    except Exception as e:
                        print(f"[reload] failed: {e}")
                elif cmd_type == "remove_person":
                    person_to_remove = payload if isinstance(payload, str) else None
                    if not person_to_remove:
                        print("[remove] WARN empty name -- ignoring")
                    else:
                        print(f"\n[remove] ========== DELETE PERSON: {person_to_remove} ==========")
                        # Block anti-theft + follow during the operation
                        state["mode"] = "training"
                        state["manual_cmd"] = None
                        following = False
                        state["following"] = False
                        try: motors.stop()
                        except Exception: pass
                        # Stop siren so TTS can speak
                        try:
                            if siren_state["speaker_on"]:
                                siren_audio.stop()
                                siren_state["speaker_on"] = False
                            if siren_gpio is not None and siren_state["light_on"]:
                                siren_gpio.off()
                                siren_state["light_on"] = False
                        except Exception: pass
                        # Clear follow target if it was this person
                        if (state.get("follow_name")
                                and state["follow_name"].casefold() == person_to_remove.casefold()):
                            state["follow_name"] = None
                            selector.set_name(None)
                            print(f"[remove] cleared follow target ({person_to_remove})")
                        # Speak start
                        if alerts is not None and alerts.speech is not None:
                            try:
                                alerts.speech._warned_playback = False
                                alerts.speech.say(f"Deleting {person_to_remove}.")
                            except Exception as e:
                                print(f"[remove] speak failed: {e}")
                        # Delete the person's crop directory
                        try:
                            run_remove_person(person_to_remove, delete_auto=False)
                        except Exception as e:
                            print(f"[remove] directory delete failed: {e}")
                        # Retrain remaining people (if any)
                        train_dir = config.FACE_TRAINING_DIR
                        remaining = []
                        if os.path.isdir(train_dir):
                            remaining = sorted(
                                d for d in os.listdir(train_dir)
                                if os.path.isdir(os.path.join(train_dir, d)))
                        if remaining:
                            print(f"[remove] retraining remaining: {remaining}")
                            script_dir = os.path.dirname(os.path.abspath(__file__))
                            train_script = os.path.join(script_dir, "train_face_svm.py")
                            if os.path.exists(train_script):
                                try:
                                    proc = subprocess.Popen(
                                        [sys.executable, train_script],
                                        cwd=script_dir,
                                        stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT,
                                        text=True, bufsize=1)
                                    try:
                                        out, _ = proc.communicate(timeout=300)
                                        if out:
                                            for line in out.splitlines():
                                                print(f"[train] {line}")
                                        print(f"[remove] retrain exit: {proc.returncode}")
                                    except subprocess.TimeoutExpired:
                                        proc.kill()
                                        print("[remove] retrain TIMEOUT (300s)")
                                except Exception as e:
                                    print(f"[remove] retrain failed: {e}")
                        else:
                            print("[remove] no people remain -- classifier deleted")
                        # Reload classifier (empty if none remain)
                        try:
                            face_recognizer = FaceRecognizer(config.SVM_MODEL_PATH)
                            if face_recognizer.available:
                                print(f"[reload] after delete: {face_recognizer.names}")
                            else:
                                print("[reload] after delete: (no classifier)")
                        except Exception as e:
                            print(f"[reload] after delete failed: {e}")
                        # Speak completion
                        if alerts is not None and alerts.speech is not None:
                            try:
                                alerts.speech._warned_playback = False
                                alerts.speech.say(f"{person_to_remove} deleted.")
                            except Exception: pass
                        state["mode"] = "idle"
                        print(f"[remove] ========== DELETE COMPLETE ==========\n")

            # ---- Servo auto-close timer ----
            if (SERVO_AUTO_CLOSE_S > 0
                    and state.get("servo_open", False)
                    and state.get("servo_open_since") is not None):
                _elapsed = time.monotonic() - state["servo_open_since"]
                if _elapsed >= SERVO_AUTO_CLOSE_S:
                    try: motors.servo_close()
                    except Exception as _e:
                        print(f"[servo] auto-close failed: {_e}")
                    state["servo_open"] = False
                    state["servo_open_since"] = None
                    _touch_state["servo_open"] = False
                    print(f"[servo] auto-closed after {_elapsed:.1f}s")

            depth = cam.read_depth()

            locked_target_name = None
            if selector.follow_name is not None:
                for _t in tracker.tracks:
                    if (_t.name.casefold() == selector.follow_name.casefold()
                            and getattr(_t, "identity_locked", False)):
                        locked_target_name = _t.name; break
            else:
                for _t in tracker.tracks:
                    if getattr(_t, "identity_locked", False):
                        locked_target_name = _t.name; break

            skip_all_scans = (locked_target_name is not None
                              and getattr(config, "SKIP_SCANS_WHEN_LOCKED", True))

            faces = face_detector.infer(frame)
            bodies_raw = body_detector.infer(frame)
            bodies = []
            for (bx, by, bw, bh, bconf) in bodies_raw:
                if (bw >= min_body_w and bh >= min_body_h
                        and bw * bh >= min_body_area):
                    bodies.append((bx, by, bw, bh, bconf))

            face_recs = []
            for (fx, fy, fw, fh, fconf) in faces:
                fx = max(0, fx); fy = max(0, fy)
                fx2 = min(frame.shape[1], fx + fw)
                fy2 = min(frame.shape[0], fy + fh)
                face_crop = frame[fy:fy2, fx:fx2]
                if face_crop.size == 0: continue

                if skip_all_scans:
                    face_recs.append({
                        "box": (fx, fy, fx2 - fx, fy2 - fy),
                        "name": None, "conf": 0.0, "embedding": None,
                        "crop": face_crop, "depth_mm": None,
                        "skipped": True, "scanned": False,
                        "in_cooldown": True})
                    continue

                face_depth_mm = sample_depth(depth, (fx, fy, fx2 - fx, fy2 - fy),
                                             config.FRAME_W, config.FRAME_H)
                if face_depth_mm is not None and face_depth_mm > face_max_mm:
                    face_recs.append({
                        "box": (fx, fy, fx2 - fx, fy2 - fy),
                        "name": None, "conf": 0.0, "embedding": None,
                        "crop": face_crop, "depth_mm": face_depth_mm,
                        "skipped": True, "scanned": False,
                        "in_cooldown": False})
                    continue

                in_cooldown = False
                if tracker.is_face_locked((fx, fy, fw, fh)):
                    in_cooldown = True
                else:
                    face_cx = fx + fw // 2; face_cy = fy + fh // 2
                    margin_x = max(20, fw // 2); margin_y = max(20, fh // 2)
                    for tr in tracker.tracks:
                        tx, ty, tw, th = tr.box
                        if (tx - margin_x <= face_cx <= tx + tw + margin_x
                                and ty - margin_y <= face_cy <= ty + th + margin_y):
                            if getattr(tr, "identity_locked", False):
                                in_cooldown = True; break
                            frames_since = frame_count - getattr(tr, "last_scan_frame", -999)
                            if frames_since < scan_cooldown_frames:
                                in_cooldown = True; break

                if in_cooldown:
                    face_recs.append({
                        "box": (fx, fy, fx2 - fx, fy2 - fy),
                        "name": None, "conf": 0.0, "embedding": None,
                        "crop": face_crop, "depth_mm": face_depth_mm,
                        "skipped": True, "scanned": False,
                        "in_cooldown": True})
                    continue

                embedding = None; name = None; svm_conf = 0.0
                pad = int(0.25 * max(fw, fh))
                rx1 = max(0, fx - pad); ry1 = max(0, fy - pad)
                rx2 = min(frame.shape[1], fx + fw + pad)
                ry2 = min(frame.shape[0], fy + fh + pad)
                face_region = frame[ry1:ry2, rx1:rx2]
                dets = scrfd.infer(face_region) if face_region.size > 0 else []
                if dets:
                    rc_cx = (rx2 - rx1) / 2.0; rc_cy = (ry2 - ry1) / 2.0
                    def _dist(d):
                        dx, dy, dw, dh, _, _ = d
                        return ((dx + dw / 2 - rc_cx) ** 2
                                + (dy + dh / 2 - rc_cy) ** 2)
                    _, _, _, _, _, lm_region = min(dets, key=_dist)
                    lm_crop = lm_region.copy().astype(np.float32)
                    lm_crop[:, 0] += rx1 - fx
                    lm_crop[:, 1] += ry1 - fy
                    try:
                        embedding = arcface.embed(face_crop, landmarks=lm_crop)
                    except ValueError:
                        embedding = None
                    if embedding is not None:
                        name, svm_conf = face_recognizer.predict(embedding)

                face_recs.append({
                    "box": (fx, fy, fx2 - fx, fy2 - fy),
                    "name": name, "conf": svm_conf,
                    "embedding": embedding,
                    "crop": face_crop, "depth_mm": face_depth_mm,
                    "skipped": False, "scanned": True,
                    "in_cooldown": False})

            body_embs = []
            if body_reid is not None:
                for (bx, by, bw, bh, bconf) in bodies:
                    bx = max(0, bx); by = max(0, by)
                    bx2 = min(frame.shape[1], bx + bw)
                    by2 = min(frame.shape[0], by + bh)
                    body_crop = frame[by:by2, bx:bx2]
                    emb = body_reid.embed(body_crop) if body_crop.size > 0 else None
                    body_embs.append(emb)
            else:
                body_embs = [None] * len(bodies)

            detections = []; used_faces = set()
            for i, (bx, by, bw, bh, bconf) in enumerate(bodies):
                bx = max(0, bx); by = max(0, by)
                bx2 = min(frame.shape[1], bx + bw)
                by2 = min(frame.shape[0], by + bh)
                body_box = (bx, by, bx2 - bx, by2 - by)
                body_crop = frame[by:by2, bx:bx2] if by2 > by and bx2 > bx else None
                best_face = None; best_conf = -1.0
                for fi, fr in enumerate(face_recs):
                    if fi in used_faces: continue
                    fx, fy, fw, fh = fr["box"]
                    fcx = fx + fw // 2; fcy = fy + fh // 2
                    if (bx <= fcx <= bx + bw and by <= fcy <= by + bh):
                        face_conf = fr["conf"] if fr["name"] is not None else 0.0
                        if face_conf > best_conf:
                            best_conf = face_conf; best_face = (fi, fr)
                if best_face is not None:
                    used_faces.add(best_face[0]); fr = best_face[1]
                    detections.append({
                        "box": body_box, "name": fr["name"],
                        "conf": fr["conf"], "has_face": True,
                        "scanned": fr.get("scanned", False),
                        "face_box": fr["box"], "face_crop": fr["crop"],
                        "embedding": fr["embedding"],
                        "body_embedding": body_embs[i],
                        "body_crop": body_crop,
                        "face_only_proxy": False})
                else:
                    detections.append({
                        "box": body_box, "name": None, "conf": 0.0,
                        "has_face": False, "scanned": False,
                        "face_box": None, "face_crop": None,
                        "embedding": None,
                        "body_embedding": body_embs[i],
                        "body_crop": body_crop,
                        "face_only_proxy": False})

            for fi, fr in enumerate(face_recs):
                if fi in used_faces: continue
                if not fr.get("scanned", False): continue
                if fr["name"] is None: continue
                fx, fy, fw, fh = fr["box"]
                proxy_h = min(frame.shape[0] - fy, int(fh * 4))
                proxy_box = (fx, fy, fw, proxy_h)
                detections.append({
                    "box": proxy_box, "name": fr["name"],
                    "conf": fr["conf"], "has_face": True,
                    "scanned": True, "face_box": fr["box"],
                    "face_crop": fr["crop"], "embedding": fr["embedding"],
                    "body_embedding": None, "body_crop": None,
                    "face_only_proxy": True})

            tracks = tracker.update(detections, frame_count)

            for det in detections:
                if (det["has_face"] and det.get("scanned", False)
                        and det["name"] is not None
                        and det["embedding"] is not None):
                    face_recognizer.update_gallery(det["name"],
                                                   det["embedding"], det["conf"])
                    confirmed_by_track = (track_cache.confirmed_name_for(
                        frame_count, det["box"]) == det["name"])
                    auto_saver.maybe_save(
                        det["name"], det["face_crop"],
                        det["embedding"], det["conf"],
                        confirmed_by_track=confirmed_by_track)
                    track_cache.update(frame_count, det["box"],
                                       det["name"], det["conf"])

            best_track = selector.choose(frame_count, tracks)
            state["follow_name"] = selector.follow_name
            state["following"] = following

            person_locked = (best_track is not None
                             and getattr(best_track, "identity_locked", False)
                             and best_track.name != "Unknown")
            state["person_locked"] = person_locked
            state["person_locked_name"] = best_track.name if person_locked else None

            # "Hello NAME!" greeting -- standby only
            if (hello_enabled and person_locked
                    and best_track is not None
                    and not following
                    and state.get("mode") in (None, "idle")
                    and alerts is not None):
                gname = best_track.name
                tnow = time.time()
                if tnow - last_greeted.get(gname, 0.0) > GREET_COOLDOWN_S:
                    last_greeted[gname] = tnow
                    try:
                        alerts.announce_recognition(gname)
                        print(f"[hello] Hello, {gname}!")
                    except Exception as e:
                        print(f"[hello] failed: {e}")

            siren_wanted = bool(following and person_locked)
            if siren_wanted:
                siren_last_wanted_frame = frame_count

            speech_busy = False
            if alerts is not None and alerts.speech is not None:
                try:
                    speech_busy = (getattr(alerts.speech, "_speaking", False)
                                   or len(alerts.speech._queue) > 0)
                except Exception:
                    speech_busy = False

            siren_should_be_on = (
                siren_enabled
                and (siren_wanted
                     or (frame_count - siren_last_wanted_frame) <= SIREN_HOLD_FRAMES)
                and not speech_busy)

            if siren_should_be_on and not siren_state["speaker_on"]:
                try:
                    siren_audio.start()
                    siren_state["speaker_on"] = True
                    state["siren_speaker_on"] = True
                    print("[siren] sound ON")
                except Exception as e:
                    print(f"[siren] speaker start failed: {e}")
            elif not siren_should_be_on and siren_state["speaker_on"]:
                try: siren_audio.stop()
                except Exception: pass
                siren_state["speaker_on"] = False
                state["siren_speaker_on"] = False

            light_should_be_on = (
                siren_enabled
                and siren_gpio is not None
                and siren_gpio.is_available()
                and (siren_wanted
                     or (frame_count - siren_last_wanted_frame) <= SIREN_HOLD_FRAMES))
            if light_should_be_on and not siren_state["light_on"]:
                siren_gpio.on()
                siren_state["light_on"] = True
                state["siren_light_on"] = True
                print("[siren] light ON")
            elif not light_should_be_on and siren_state["light_on"]:
                siren_gpio.off()
                siren_state["light_on"] = False
                state["siren_light_on"] = False
                print("[siren] light OFF")

            best_box = best_track.box if best_track else None
            person_cx = ((best_box[0] + best_box[2] // 2) if best_box else None)
            person_cy = ((best_box[1] + best_box[3] // 2) if best_box else None)

            target_distance_mm = None
            if best_box is not None:
                target_distance_mm = sample_depth(depth, best_box,
                                                  config.FRAME_W, config.FRAME_H)

            state["target_distance_mm"] = target_distance_mm
            state["locked_count"] = sum(1 for t in tracks
                                        if getattr(t, "identity_locked", False))
            state["track_count"] = len(tracks)

            if depth is not None:
                _dh, _dw = depth.shape[:2]
                obstacle_sectors = get_sector_distances(depth, best_box, _dw, _dh)
            else:
                obstacle_sectors = {"left": np.inf, "center": np.inf,
                                    "right": np.inf}

            if (planner_on and depth is not None
                    and frame_count % plan_every == 0):
                grid, origin = planner.build_grid(depth)
                if grid is not None:
                    grid = planner.inflate_obstacles(grid)
                    cached_grid = grid; cached_origin = origin
                    if best_box is not None and target_distance_mm is not None:
                        planner.set_goal_world(target_distance_mm, 0)
                        cached_path = planner.plan(grid, origin)
                    else:
                        cached_path = []

            frame_cx = config.FRAME_W // 2
            cx = person_cx

            MANUAL_TIMEOUT_S = 0.5

            if state.get("mode") == "stopped":
                motors.stop()
                last_drive_status = "stopped"
            elif state.get("manual_cmd"):
                age = time.monotonic() - state.get("manual_cmd_t", 0)
                if age > MANUAL_TIMEOUT_S:
                    state["manual_cmd"] = None
                    state["mode"] = "idle"
                    motors.stop()
                    last_drive_status = "manual_timeout"
                else:
                    cmd = state["manual_cmd"]
                    # Spin commands use TURN_360_SPEED; others FOLLOW_BASE_SPEED.
                    if cmd in ("spin_left", "spin_right"):
                        motors.set_speed(int(getattr(config, "TURN_360_SPEED", 40)))
                    else:
                        motors.set_speed(config.FOLLOW_BASE_SPEED)
                    if cmd == "forward":
                        motors.forward(); last_drive_status = "manual_fwd"
                    elif cmd == "backward":
                        motors.backward(); last_drive_status = "manual_back"
                    elif cmd == "left":
                        motors.turn_left(); last_drive_status = "manual_left"
                    elif cmd == "right":
                        motors.turn_right(); last_drive_status = "manual_right"
                    elif cmd == "spin_left":
                        motors.turn_left(); last_drive_status = "manual_spin_L"
                    elif cmd == "spin_right":
                        motors.turn_right(); last_drive_status = "manual_spin_R"
                    elif cmd == "strafe_left":
                        motors.strafe_left(); last_drive_status = "manual_strafe_L"
                    elif cmd == "strafe_right":
                        motors.strafe_right(); last_drive_status = "manual_strafe_R"
                    elif cmd == "diag_fl":
                        motors.drive(0.7, -0.7, 0); last_drive_status = "manual_diag_FL"
                    elif cmd == "diag_fr":
                        motors.drive(0.7,  0.7, 0); last_drive_status = "manual_diag_FR"
                    elif cmd == "diag_bl":
                        motors.drive(-0.7, -0.7, 0); last_drive_status = "manual_diag_BL"
                    elif cmd == "diag_br":
                        motors.drive(-0.7,  0.7, 0); last_drive_status = "manual_diag_BR"
            elif following:
                if best_box is None:
                    motors.stop(); last_drive_status = "no_target"
                elif obstacle_sectors["center"] < config.OBSTACLE_STOP_MM:
                    motors.stop()
                    last_drive_status = f"obstacle_stop ({obstacle_sectors['center']:.0f}mm)"
                else:
                    action, speed_pct, note = follow_decision(
                        person_cx, config.FRAME_W, target_distance_mm)
                    if action == "stop":
                        motors.stop()
                    elif action == "forward":
                        motors.set_speed(speed_pct); motors.forward()
                    elif action == "backward":
                        motors.set_speed(speed_pct); motors.backward()
                    elif action == "turn_left":
                        motors.set_speed(speed_pct); motors.turn_left()
                    elif action == "turn_right":
                        motors.set_speed(speed_pct); motors.turn_right()
                    last_drive_status = note
            else:
                motors.stop()
                last_drive_status = "idle"

            motors_driving_this_frame = _is_moving_status(last_drive_status)
            motors_driving_last_frame = motors_driving_this_frame

            for t in tracks:
                x, y, w, h = t.box
                is_selected = (best_track is not None and t.id == best_track.id)
                if t.name != "Unknown":
                    is_locked = getattr(t, "identity_locked", False)
                    if t.identity_fresh:
                        color = (0, 255, 0); tag = ""
                    elif is_locked and t.lock_source == "body":
                        color = (255, 200, 0); tag = " LOCK(body)"
                    elif is_locked:
                        color = (0, 200, 255); tag = " LOCK"
                    else:
                        color = (0, 165, 255); tag = " (mem)"
                    thickness = 3 if is_selected else 2
                    suffix = " *FOLLOW*" if is_selected else ""
                    n_sig = len(t.body_signatures)
                    cloth = "C" if t.clothing_sig is not None else "-"
                    label = (f"#{t.id} {t.name}: {t.confidence:.2f}"
                             f"{tag} [s{n_sig},{cloth}]{suffix}")
                else:
                    color = (0, 0, 255); thickness = 2
                    label = f"#{t.id} Unknown"
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, thickness)
                cv2.putText(frame, label, (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

                if is_selected and depth is not None:
                    dh, dw = depth.shape[:2]
                    sx = dw / config.FRAME_W; sy = dh / config.FRAME_H
                    dcx = int((x + w // 2) * sx); dcy = int((y + h // 2) * sy)
                    ccx = int(dcx / sx); ccy = int(dcy / sy)
                    cv2.drawMarker(frame, (ccx, ccy), (0, 255, 255),
                                   cv2.MARKER_CROSS, 16, 2)
                    cv2.circle(frame, (ccx, ccy), 12, (0, 255, 255), 1)

            for fr in face_recs:
                fx, fy, fw, fh = fr["box"]
                if not fr.get("scanned", False):
                    if fr.get("in_cooldown"):
                        cv2.rectangle(frame, (fx, fy), (fx + fw, fy + fh),
                                      (200, 120, 0), 1)
                    else:
                        cv2.rectangle(frame, (fx, fy), (fx + fw, fy + fh),
                                      (128, 128, 128), 1)
                else:
                    cv2.rectangle(frame, (fx, fy), (fx + fw, fy + fh),
                                  (255, 0, 255), 1)

            motor_state = "IDLE"
            motor_color = (128, 128, 128)
            if following:
                if best_box is None:
                    motor_state = "NO TARGET"; motor_color = (0, 0, 255)
                elif target_distance_mm is not None:
                    if target_distance_mm < config.REVERSE_DISTANCE_MM:
                        motor_state = "BACKWARD"; motor_color = (0, 0, 255)
                    elif target_distance_mm < config.FOLLOW_MIN_MM:
                        motor_state = "STOP"; motor_color = (0, 165, 255)
                    else:
                        speed = calculate_speed(target_distance_mm)
                        motor_state = f"FWD {speed}%"
                        motor_color = (0, 255, 0)
                else:
                    motor_state = "STOP (no depth)"; motor_color = (0, 0, 255)
            cv2.putText(frame, f"Motor: {motor_state}",
                        (config.FRAME_W - 280, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, motor_color, 2)

            banner_color = (0, 255, 0) if following else (128, 128, 128)
            cv2.putText(frame, f"Following: {selector.follow_name}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        banner_color, 2)

            if siren_state["light_on"] or siren_state["speaker_on"]:
                spk = "S" if siren_state["speaker_on"] else "-"
                lgt = "L" if siren_state["light_on"] else "-"
                cv2.circle(frame, (config.FRAME_W - 40, 60), 10,
                           (255, 0, 0), -1)
                cv2.putText(frame, f"SIREN {spk}{lgt}",
                            (config.FRAME_W - 140, 66),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

            if state.get("mode") == "stopped":
                cv2.putText(frame, "ANTI-THEFT ALARM ACTIVE",
                            (10, 120), cv2.FONT_HERSHEY_SIMPLEX,
                            1.0, (0, 0, 255), 3)
            elif state.get("theft_suppressed"):
                cv2.putText(frame, "THEFT SUPPRESSED (following)",
                            (10, 120), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (0, 200, 100), 2)

            planner_label = "ON" if planner_on else "OFF"
            n_locked = sum(1 for t in tracks
                           if getattr(t, "identity_locked", False))
            skip_label = "skip" if skip_all_scans else "scan"
            touch_label = "ready" if person_locked else "wait"
            cv2.putText(frame,
                        f"Planner:{planner_label}  locked={n_locked}  "
                        f"[{skip_label}]  touch:{touch_label}  "
                        f"scan<{face_max_mm}mm",
                        (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (200, 200, 200), 1)

            if depth is not None:
                d_h, d_w = depth.shape[:2]
                nz = int((depth > 0).sum())
                dist_label = (f"{target_distance_mm:.0f}mm"
                              if target_distance_mm is not None
                              else "no target dist")
                cv2.putText(frame,
                            f"depth {d_w}x{d_h} nz={nz}  {dist_label}",
                            (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            (180, 220, 180), 1)
            else:
                cv2.putText(frame, "DEPTH MISSING", (10, 75),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)

            if last_drive_status:
                cv2.putText(frame, f"Status: {last_drive_status}",
                            (10, config.FRAME_H - 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                            (180, 180, 180), 1)

            now = time.monotonic()
            if now - last_depth_diag >= 1.0:
                last_depth_diag = now
                if not cam.use_orbbec_depth:
                    pass
                elif cam.depth_frames_ok == 0:
                    print(f"[depth] NO DEPTH FRAMES YET "
                          f"(none={cam.depth_no_frames} "
                          f"err={cam.depth_frames_err}"
                          + (f" last_error={cam.depth_last_error}"
                             if cam.depth_last_error else "") + ")")
                elif depth is None:
                    print(f"[depth] thread alive (ok={cam.depth_frames_ok}) "
                          f"but read_depth() returned None")
                else:
                    d_h, d_w = depth.shape[:2]
                    nz = int((depth > 0).sum())
                    dlabel = (f"{target_distance_mm:.0f}mm"
                              if target_distance_mm is not None
                              else "-")
                    print(f"[depth] {d_w}x{d_h} "
                          f"nonzero={nz}/{depth.size} "
                          f"(ok={cam.depth_frames_ok}) target={dlabel}")

            elapsed = time.monotonic() - frame_start
            sleep = max(0, frame_interval - elapsed)
            if sleep > 0:
                _stop_event.wait(timeout=sleep)

            with frame_lock:
                frame_holder["frame"] = frame.copy()

            if SHOW_LOCAL:
                try:
                    cv2.imshow("MedPal Face Tracker", frame)
                    key = cv2.waitKey(10) & 0xFF
                except Exception as e:
                    print(f"[main] local window failed ({e}); switching to headless")
                    SHOW_LOCAL = False
                    try: cv2.destroyAllWindows()
                    except Exception: pass
                    continue
                if key == ord('q'): break
                elif key == ord('f'):
                    following = True
                    print(f"Started following '{selector.follow_name}'!")
                elif key == ord('s'):
                    following = False; motors.stop()
                    print("Stopped following.")
                elif key == ord('p'):
                    planner_on = not planner_on
                    print(f"Planner {'ON' if planner_on else 'OFF'}")
                elif ord('1') <= key <= ord('9'):
                    idx = key - ord('1')
                    if 0 <= idx < len(face_recognizer.names):
                        selector.set_name(face_recognizer.names[idx])
                    else:
                        print(f"No person at index {idx + 1}")

    except KeyboardInterrupt:
        pass
    finally:
        print("\n[shutdown] stopping...")
        auto_saver.summary()
        if alerts is not None:
            try:
                alerts.announce_shutdown()
                _t = time.time()
                while (time.time() - _t) < 2.0:
                    try:
                        if (alerts.speech is None
                                or not getattr(alerts.speech, "_speaking", False)
                                or len(alerts.speech._queue) == 0):
                            break
                    except Exception:
                        break
                    time.sleep(0.05)
                if getattr(alerts, "speech", None) is not None:
                    alerts.speech.stop()
            except Exception:
                pass
        try: siren_audio.cleanup()
        except Exception: pass
        if siren_gpio is not None:
            try: siren_gpio.cleanup()
            except Exception: pass
        try: motors.stop()
        except Exception: pass
        try: motors.cleanup()
        except Exception: pass
        try: cam.stop()
        except Exception: pass
        try: cv2.destroyAllWindows()
        except Exception: pass
        print("[shutdown] done")
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        except Exception:
            pass
        os._exit(0)


if __name__ == "__main__":
    try:
        main()
    except FileNotFoundError as e:
        print(f"\nFATAL: {e}\n")
        sys.exit(1)
