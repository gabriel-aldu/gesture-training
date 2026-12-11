"""Record clips of one gesture from the webcam.

    python collect.py --label swipe_left --session me_desk
    python collect.py --label six-seven  --session me_desk --hands 2

SPACE starts/pauses the series, U deletes the last clip, Q quits.
Each clip is preceded by a short "get ready" pause.
"""
import argparse
import time

import cv2
import numpy as np

from common import ROOT, load_config
from hands import HandTracker, open_camera, put_text, read_frame

READY_SECONDS = 1.0


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--label", required=True, help="gesture name, e.g. fist, swipe_left, none")
    p.add_argument("--session", required=True,
                   help="one per person/place/day; whole sessions are held out for testing")
    p.add_argument("--hands", type=int, choices=(1, 2), default=1,
                   help="hands the gesture uses; clips where they are not visible are discarded")
    p.add_argument("--count", type=int, default=30, help="clips to record")
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--config", default=ROOT / "config.yaml")
    args = p.parse_args()

    cfg = load_config(args.config)
    out = cfg["data_dir"] / args.session / args.label
    out.mkdir(parents=True, exist_ok=True)

    tracker = HandTracker()
    cap = open_camera(args.camera)
    saved, running, started, clip, message = [], False, 0.0, [], ""
    try:
        while len(saved) < args.count:
            frame = read_frame(cap)
            now = time.monotonic()
            points, found = tracker.detect(frame, now)
            status, color = "SPACE to start", (0, 255, 0)
            if running:
                elapsed = now - started - READY_SECONDS
                if elapsed < 0:
                    status, color = "get ready", (0, 200, 255)
                else:
                    status, color = "GO", (0, 0, 255)
                    clip.append((points, found, elapsed))
                if elapsed >= cfg["clip_seconds"]:
                    points_, valid, t = (np.array(column) for column in zip(*clip))
                    # "none" may well be an empty scene; real gestures need visible hands
                    if args.label != "none" and (valid.sum(axis=1) >= args.hands).mean() < 0.6:
                        message = f"discarded: {args.hands} hand(s) not visible"
                    else:
                        path = out / f"{time.time_ns()}.npz"
                        np.savez_compressed(path, landmarks=points_, valid=valid, t=t)
                        saved.append(path)
                        message = ""
                    clip, started = [], now
            put_text(frame, f"{args.label} {len(saved)}/{args.count} {status} "
                            f"hands:{int(found.sum())} {message}", color)
            cv2.imshow("collect", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord(" "):
                running, clip, started = not running, [], now
            if key == ord("u") and saved:
                saved.pop().unlink()
                message, clip, started = "deleted last clip", [], now
    finally:
        cap.release()
        cv2.destroyAllWindows()
    print(f"Saved {len(saved)} clips to {out}")


if __name__ == "__main__":
    main()
