# Gesture recognition

Static and dynamic hand gestures: webcam → MediaPipe hand landmarks → temporal network → ONNX.
Every sample is a short clip (`clip_seconds`), so one model handles both kinds.
Only landmarks are stored, no video.

## Setup (each PC)

Use Python 3.10–3.12.

Name the environment `.venv` (or `venv`) so OneDrive skips it.

Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows (PowerShell):

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**Torch build.** On Windows, plain `pip` installs a CPU-only torch. On an NVIDIA GPU,
install the CUDA build first with the command from
<https://pytorch.org/get-started/locally/>, then the requirements. `train.py` stops if
CUDA is not available. On a PC without a GPU, a smaller build is enough:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

**OneDrive exclusion.** On Linux (`onedrive` client), `~/.config/onedrive/config` needs:

```
skip_dir = ".venv|venv"
```

After changing it, run `onedrive --sync --resync` once. Each PC has its own config.
The Windows OneDrive app does not read this file: there, create the venv outside the
OneDrive folder (`py -m venv $HOME\venvs\gestures`).

## 1. Collect data

```bash
python collect.py --label circle    --session me_desk            # one hand
python collect.py --label six-seven --session me_desk --hands 2  # both hands
python collect.py --label none      --session me_desk
```

Up to two hands are tracked, each in its own slot (your left and your right hand), so
one model handles one- and two-hand gestures. With `--hands 2`, clips where both hands
are not visible most of the time are discarded. With `horizontal_flip: true` (the default),
a gesture recorded with one hand is also learned for the other one.

Press SPACE. Each clip has a "get ready" pause, then "GO": do the gesture once.
U deletes the last clip. Vary position, distance, speed and which hand you use
(only if either hand should work).

- Record **every gesture in every session**, about 30 clips each.
- Use **3 or more sessions** (different people, places). Whole sessions are held out
  for validation and test, so the scores reflect unseen conditions.
- `none` matters: resting hand, random movements, moving into position, empty scene.

Clips go to `data/raw/<session>/<gesture>/`. The first run downloads the hand landmark
model to `models/`.

## Adding or removing gestures

Classes are the folder names under `data/raw/<session>/`; nothing in the code or config lists them.

1. Record the new gesture in **every** session: `python collect.py --label thumbs_up --session me_desk`
   (repeat with each session name). For a session you can't recreate, record the gesture in at
   least 3 sessions and move the older ones out of `data/raw`.
2. Run `python train.py` again. It trains from scratch with all classes and overwrites
   `exported/gesture_model.onnx`.

To remove a gesture, move its folders out of `data/raw` and retrain. If mirroring changes
the meaning of any gesture, keep `horizontal_flip: false`.

## 2. Train (CUDA PC)

```bash
python train.py              # --device cpu to try it without a GPU
```

All clips are loaded into GPU memory once, and augmentation and features run there in
batches. Settings are in `config.yaml`. Each run writes `best.pt`, `history.csv`,
`test_metrics.json` (with the confusion matrix) and `gesture_model.onnx` to
`runs/<timestamp>/`, and copies the model to `exported/gesture_model.onnx`.
This PC needs no camera.

## 3. Use the model

```bash
python visualize.py          # test: skeleton, probability of each gesture, history
python infer.py              # minimal version, prints each confirmed gesture
```

To use it elsewhere, copy `exported/gesture_model.onnx`, `infer.py`, `common.py` and
`hands.py`, and install `numpy PyYAML onnxruntime mediapipe` (no torch or GPU needed).

```python
from infer import Recognizer          # see main() in infer.py for the camera loop
recognizer = Recognizer(model_path)   # a pathlib.Path
label, probability, event = recognizer.update(points, found, t)  # once per frame
```

The file itself takes `landmarks` (1, 32, 2, 21, 3) and `valid` (1, 32, 2), and
returns class `probabilities`. Hand slot 0 is the person's left hand, 1 the right one.
Class names, clip length and number of hands are in its metadata (key `gesture`).
Landmarks are MediaPipe's, from a **mirrored** image, with x and z multiplied by
width/height (see `hands.py`).

## Moving between PCs

`data/`, `runs/` and `exported/` sync through OneDrive: record here, train there, get
the model back. Let the sync finish before starting to train.
