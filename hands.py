"""Camera and MediaPipe hand tracking (not needed on a PC that only trains)."""
import urllib.request

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from common import ROOT

MODEL_PATH = ROOT / "models" / "hand_landmarker.task"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/1/hand_landmarker.task")


def open_camera(index):
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera {index}")
    return cap


def read_frame(cap):
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError("Could not read from the camera")
    return cv2.flip(frame, 1)  # mirrored, so it feels natural on screen


def assign_slots(hands, labels):
    """Slot of each detected hand: 0 for the person's left hand, 1 for the right one.
    MediaPipe's handedness is right for a mirrored image, which is what we feed it. If
    both hands get the same label, the one further left in the image is the left hand."""
    slots = [0 if label == "Left" else 1 for label in labels]
    if len(hands) == 2 and slots[0] == slots[1]:
        slots = [0, 1] if hands[0][0, 0] <= hands[1][0, 0] else [1, 0]
    return slots


class HandTracker:
    """Tracks up to two hands. Coordinates are in units of image height."""

    def __init__(self):
        if not MODEL_PATH.exists():
            print("Downloading the hand landmark model...")
            MODEL_PATH.parent.mkdir(exist_ok=True)
            partial = MODEL_PATH.with_suffix(".partial")
            urllib.request.urlretrieve(MODEL_URL, partial)
            partial.rename(MODEL_PATH)
        self.landmarker = vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
                running_mode=vision.RunningMode.VIDEO, num_hands=2))
        self.last_ms = -1

    def detect(self, frame, t):
        """Returns landmarks (2, 21, 3) and found (2,): slot 0 is the person's left hand,
        slot 1 the right one. Draws the points on the frame."""
        self.last_ms = max(self.last_ms + 1, int(t * 1000))  # must strictly increase
        image = mp.Image(image_format=mp.ImageFormat.SRGB,
                         data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        result = self.landmarker.detect_for_video(image, self.last_ms)
        points = np.zeros((2, 21, 3), np.float32)
        found = np.zeros(2, bool)
        if not result.hand_landmarks:
            return points, found
        h, w = frame.shape[:2]
        scale = np.array([w / h, 1.0, w / h], np.float32)
        hands = [np.array([[p.x, p.y, p.z] for p in hand], np.float32) * scale
                 for hand in result.hand_landmarks]
        labels = [c[0].category_name for c in result.handedness]
        for hand, slot in zip(hands, assign_slots(hands, labels)):
            points[slot], found[slot] = hand, True
            for x, y, _ in hand:
                cv2.circle(frame, (int(x * h), int(y * h)), 3, (0, 255, 255), -1)
        return points, found


def put_text(frame, text, color=(0, 255, 0)):
    cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
