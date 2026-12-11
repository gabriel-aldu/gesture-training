"""Test the model on the webcam and see what it detects.

    python visualize.py [exported/gesture_model.onnx]

Shows the tracked hands (L/R), their wrist trails, the probability of every gesture, a banner
when a gesture is confirmed and a history of detections. R resets, Q quits.
"""
import argparse
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from common import ROOT
from hands import HandTracker, open_camera, read_frame
from infer import Recognizer

BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10),
         (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18),
         (18, 19), (19, 20), (0, 17)]
PANEL = 320
BANNER_SECONDS = 1.5
GREEN, GREY, WHITE, YELLOW = (80, 220, 80), (110, 110, 110), (240, 240, 240), (0, 220, 255)
HAND_COLORS = ((255, 160, 60), GREEN)   # left, right
HAND_NAMES = ("L", "R")


def text(image, value, x, y, scale=0.55, color=WHITE, thickness=1):
    cv2.putText(image, value, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness,
                cv2.LINE_AA)


def render(frame, points, found, trails, classes, probs, threshold, label, banner, history):
    """Returns the camera image with a side panel. points (2, 21, 3), found (2,)."""
    h = frame.shape[0]
    view = frame.copy()
    for hand in range(2):
        color = HAND_COLORS[hand]
        for a, b in zip(trails[hand], list(trails[hand])[1:]):
            cv2.line(view, a, b, YELLOW, 2, cv2.LINE_AA)
        if not found[hand]:
            continue
        pixels = (points[hand, :, :2] * h).astype(int)  # coordinates are in image heights
        for a, b in BONES:
            cv2.line(view, tuple(pixels[a].tolist()), tuple(pixels[b].tolist()), color, 2,
                     cv2.LINE_AA)
        for p in pixels:
            cv2.circle(view, tuple(p.tolist()), 4, WHITE, -1, cv2.LINE_AA)
        x, y = pixels[0].tolist()
        text(view, HAND_NAMES[hand], x - 8, y + 28, 0.8, color, 2)
    if not found.any():
        text(view, "no hand", 12, h - 16, 0.7, (0, 0, 255), 2)
    if banner:
        cv2.rectangle(view, (0, 0), (view.shape[1], 70), (30, 30, 30), -1)
        text(view, banner, 20, 50, 1.4, GREEN, 3)

    panel = np.full((h, PANEL, 3), 30, np.uint8)
    text(panel, f"now: {label}", 12, 28, 0.7, WHITE, 2)
    row = min(34, max(18, (h - 200) // len(classes)))  # shrink when there are many classes
    for i, (name, prob) in enumerate(zip(classes, probs)):
        y = 50 + i * row
        color = GREEN if prob >= threshold else GREY
        cv2.rectangle(panel, (12, y), (12 + int(prob * (PANEL - 24)), y + row - 5), color, -1)
        text(panel, f"{name}  {prob:.2f}", 18, y + row - 10, 0.5)
    mark = 12 + int(threshold * (PANEL - 24))
    cv2.line(panel, (mark, 44), (mark, 50 + len(classes) * row), YELLOW, 1)

    y = 80 + len(classes) * row
    text(panel, "detected:", 12, y, color=YELLOW)
    for entry in reversed(history):
        y += 24
        if y > h - 8:
            break
        text(panel, entry, 12, y)
    return np.hstack([view, panel])


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", type=Path, nargs="?",
                   default=ROOT / "exported" / "gesture_model.onnx")
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--threshold", type=float, default=0.8, help="below this, show '?'")
    p.add_argument("--stable", type=int, default=5,
                   help="consecutive frames needed to confirm a gesture")
    args = p.parse_args()
    if not args.model.exists():
        raise SystemExit(f"No model at {args.model}. Train first: python train.py")

    recognizer = Recognizer(args.model, args.threshold, args.stable)
    classes = recognizer.meta["classes"]
    tracker = HandTracker()
    cap = open_camera(args.camera)
    trails, history = (deque(maxlen=40), deque(maxlen=40)), deque(maxlen=10)
    banner, banner_until, start = "", 0.0, time.monotonic()
    try:
        while True:
            frame = read_frame(cap)
            now = time.monotonic()
            # a copy, so that the tracker's own dots do not end up on the shown image
            points, found = tracker.detect(frame.copy(), now)
            label, _, event = recognizer.update(points, found, now)
            if event:
                banner, banner_until = event, now + BANNER_SECONDS
                history.append(f"{now - start:6.1f}s  {event}")
                print(event, flush=True)
            h = frame.shape[0]
            for hand, trail in enumerate(trails):
                if found[hand]:
                    trail.append(tuple((points[hand, 0, :2] * h).astype(int).tolist()))
                else:
                    trail.clear()
            cv2.imshow("gesture test", render(
                frame, points, found, trails, classes, recognizer.probs, args.threshold,
                label, banner if now < banner_until else "", history))
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("r"):
                recognizer.reset()
                history.clear()
                for trail in trails:
                    trail.clear()
                banner_until = 0.0
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
