"""Live gesture recognition from the webcam with the exported model (Q quits).

    python infer.py [exported/gesture_model.onnx]
"""
import argparse
import json
import time
from collections import deque
from pathlib import Path

import numpy as np
import onnxruntime as ort

from common import ROOT, resample


class Recognizer:
    """Classifies a sliding window of the last clip_seconds of hand landmarks."""

    def __init__(self, model_path, threshold=0.8, stable=5):
        self.session = ort.InferenceSession(str(model_path),
                                            providers=["CPUExecutionProvider"])
        self.meta = json.loads(self.session.get_modelmeta().custom_metadata_map["gesture"])
        if self.meta.get("hands") != 2:
            raise SystemExit(f"{model_path} is a one-hand model: train a new one.")
        self.threshold, self.stable = threshold, stable
        self.reset()

    def reset(self):
        self.window = deque()
        self.candidate, self.count, self.active = None, 0, None
        self.probs = np.zeros(len(self.meta["classes"]), np.float32)  # last prediction

    def update(self, points, found, t):
        """Add one frame: points (2, 21, 3) and found (2,) from HandTracker.detect.
        Returns (label, probability, event); event is the gesture name only on the frame
        where a new gesture is confirmed, otherwise None."""
        duration = self.meta["clip_seconds"]
        self.window.append((points, found, t))
        while len(self.window) > 1 and self.window[1][2] <= t - duration:
            self.window.popleft()
        if t - self.window[0][2] < 0.9 * duration:
            return "...", 0.0, None

        landmarks, valid, times = (np.array(column) for column in zip(*self.window))
        landmarks, valid = resample(landmarks, valid, times, t - duration, duration,
                                    self.meta["seq_len"])
        visible = valid.any(axis=1).mean()
        probs = self.session.run(None, {"landmarks": landmarks[None],
                                        "valid": valid[None].astype(np.float32)})[0][0]
        self.probs = probs
        i = int(probs.argmax())
        label, prob = self.meta["classes"][i], float(probs[i])
        if prob < self.threshold:
            label = "?"
        if visible < 0.3:
            label = "none"

        self.count = self.count + 1 if label == self.candidate else 1
        self.candidate = label
        event = None
        if self.count >= self.stable and label != self.active and label != "?":
            self.active = label
            event = None if label == "none" else label
        return label, prob, event


def main():
    import cv2
    from hands import HandTracker, open_camera, put_text, read_frame

    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", type=Path, nargs="?",
                   default=ROOT / "exported" / "gesture_model.onnx")
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--threshold", type=float, default=0.8, help="below this, show '?'")
    p.add_argument("--stable", type=int, default=5,
                   help="consecutive frames needed to confirm a gesture")
    args = p.parse_args()

    recognizer = Recognizer(args.model, args.threshold, args.stable)
    tracker = HandTracker()
    cap = open_camera(args.camera)
    try:
        while True:
            frame = read_frame(cap)
            now = time.monotonic()
            label, prob, event = recognizer.update(*tracker.detect(frame, now), now)
            if event:
                print(event, flush=True)  # hook the robot command in here
            put_text(frame, f"{label} ({prob:.2f})")
            cv2.imshow("gestures", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
