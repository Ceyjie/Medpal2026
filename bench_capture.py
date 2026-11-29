#!/usr/bin/env python3
"""bench_capture.py -- grab a set of images for benchmarking.

Usage:
  # Interactive (needs a display):
  python3 bench_capture.py --out ~/bench/images/Alice --interactive

  # Headless auto-capture: 20 shots, 1s apart
  python3 bench_capture.py --out ~/bench/images/Alice \
      --auto 20 --interval 1.0
"""

import os, sys, time, argparse
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    import config
    FRAME_W = config.FRAME_W
    FRAME_H = config.FRAME_H
except Exception:
    FRAME_W, FRAME_H = 640, 480

def open_cam():
    for idx in [1, 0, 2, 3]:
        cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
            print(f"Opened /dev/video{idx} @ "
                  f"{int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
                  f"{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}")
            return cap
        cap.release()
    raise RuntimeError("no camera found -- stop medpal first?")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--prefix", default="cap")
    ap.add_argument("--interactive", action="store_true",
                    help="SPACE to save, q to quit")
    ap.add_argument("--auto", type=int, default=0,
                    help="headless mode: capture N shots")
    ap.add_argument("--interval", type=float, default=1.0,
                    help="seconds between auto shots")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    cap = open_cam()
    saved = 0
    try:
        # warmup
        for _ in range(10):
            cap.read()

        if args.auto > 0:
            print(f"Auto: {args.auto} shots, {args.interval:.1f}s apart")
            for i in range(args.auto):
                ret, frame = cap.read()
                if not ret:
                    print("  read fail"); continue
                fn = os.path.join(args.out, f"{args.prefix}_{i:04d}.jpg")
                cv2.imwrite(fn, frame)
                saved += 1
                print(f"  [{i+1}/{args.auto}] {fn}")
                time.sleep(args.interval)
        else:
            print("SPACE=save  q=quit")
            while True:
                ret, frame = cap.read()
                if not ret:
                    continue
                disp = frame.copy()
                cv2.putText(disp, f"saved: {saved}",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                            0.8, (0, 255, 0), 2)
                cv2.imshow("capture", disp)
                k = cv2.waitKey(10) & 0xFF
                if k == ord(' '):
                    fn = os.path.join(args.out,
                                      f"{args.prefix}_{saved:04d}.jpg")
                    cv2.imwrite(fn, frame)
                    saved += 1
                    print(f"  saved {fn}")
                elif k == ord('q'):
                    break
    finally:
        cap.release()
        try: cv2.destroyAllWindows()
        except Exception: pass
        print(f"\n{saved} images in {args.out}")

if __name__ == "__main__":
    main()