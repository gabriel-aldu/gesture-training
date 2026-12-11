"""Save a trained checkpoint as one self-contained ONNX file.

train.py does this automatically. Use this to export an older run:

    python export.py runs/<run>/best.pt

Inputs:  landmarks (1, seq_len, 2, 21, 3), valid (1, seq_len, 2), both float32
         (hand slot 0 is the person's left hand, 1 the right one)
Output:  probabilities (1, num_classes)
Class names, seq_len, clip_seconds and hands are stored in the file's metadata.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from model import GestureNet


def export(checkpoint, out):
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
    net = GestureNet(len(ckpt["classes"]))
    net.load_state_dict(ckpt["model_state"])
    model = torch.nn.Sequential()
    model.forward = lambda landmarks, valid: net(landmarks, valid).softmax(dim=1)
    model.add_module("net", net)
    model.eval()

    dummy = (torch.rand(1, ckpt["seq_len"], 2, 21, 3), torch.ones(1, ckpt["seq_len"], 2))
    torch.onnx.export(model, dummy, out, input_names=["landmarks", "valid"],
                      output_names=["probabilities"], dynamo=True, external_data=False)

    saved = onnx.load(out)
    meta = {k: ckpt[k] for k in ("classes", "seq_len", "clip_seconds", "hands")}
    onnx.helper.set_model_props(saved, {"gesture": json.dumps(meta)})
    onnx.save(saved, out)

    session = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    got = session.run(None, {"landmarks": dummy[0].numpy(), "valid": dummy[1].numpy()})[0]
    with torch.no_grad():
        expected = model(*dummy).numpy()
    if not np.allclose(got, expected, atol=1e-3):
        raise SystemExit("ONNX output differs from PyTorch output")
    print(f"Exported and verified: {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--out", type=Path, help="default: gesture_model.onnx next to the checkpoint")
    args = p.parse_args()
    export(args.checkpoint, args.out or args.checkpoint.with_name("gesture_model.onnx"))


if __name__ == "__main__":
    main()
