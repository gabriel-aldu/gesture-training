"""Small temporal convolutional network over hand landmark clips.

Feature extraction is part of the model, so training (on the GPU), export and live
inference all run exactly the same code."""
import torch
import torch.nn as nn

HANDS = 2
PER_HAND = 21 * 3 + 4
NUM_FEATURES = HANDS * PER_HAND


def hand_features(landmarks, valid):
    """(B, T, 2, 21, 3) landmarks and (B, T, 2) presence to (B, T, NUM_FEATURES).
    Per hand: shape relative to its wrist, wrist path, size change (towards/away) and
    presence. Paths share one origin and scale, so the hands' relative motion is kept."""
    wrist = landmarks[..., 0, :]
    size = (landmarks[..., 9, :] - wrist).norm(dim=-1).clamp(min=1e-6)
    count = valid.sum(dim=(1, 2)).clamp(min=1)[:, None, None]
    ref = ((size * valid).sum(dim=(1, 2))[:, None, None] / count).clamp(min=1e-6)
    shape = ((landmarks - wrist[..., None, :]) / size[..., None, None]).flatten(3)
    centre = (wrist[..., :2] * valid[..., None]).sum(dim=(1, 2))[:, None, None] / count[..., None]
    path = (wrist[..., :2] - centre) / ref[..., None]
    scale = torch.log(size / ref)
    out = torch.cat([shape, path, scale[..., None], valid[..., None]], dim=-1)
    # a hand not seen at all in the clip has no meaningful geometry: all zeros
    out = out * (valid.sum(dim=1) > 0)[:, None, :, None]
    return out.flatten(2)


class Block(nn.Module):
    def __init__(self, width, dilation, dropout):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv1d(width, width, 5, padding=2 * dilation, dilation=dilation, bias=False),
            nn.BatchNorm1d(width), nn.ReLU(), nn.Dropout(dropout))

    def forward(self, x):
        return x + self.body(x)


class GestureNet(nn.Module):
    def __init__(self, num_classes, width=64, dropout=0.3):
        super().__init__()
        self.stem = nn.Sequential(
            nn.BatchNorm1d(2 * NUM_FEATURES),
            nn.Conv1d(2 * NUM_FEATURES, width, 1), nn.ReLU())
        self.blocks = nn.Sequential(*(Block(width, d, dropout) for d in (1, 2, 4)))
        self.head = nn.Linear(2 * width, num_classes)

    def forward(self, landmarks, valid):  # (B, T, 2, 21, 3), (B, T, 2) as float
        x = hand_features(landmarks, valid)
        motion = torch.cat([torch.zeros_like(x[:, :1]), x[:, 1:] - x[:, :-1]], dim=1)
        x = torch.cat([x, motion], dim=2).transpose(1, 2)
        x = self.blocks(self.stem(x))
        return self.head(torch.cat([x.mean(dim=2), x.amax(dim=2)], dim=1))
