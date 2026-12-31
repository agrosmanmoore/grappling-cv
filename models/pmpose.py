import pickle
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)


class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        b, n, c = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)
        return self.proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, c))


class FeedForward(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.layers = nn.Sequential(nn.Sequential(nn.Linear(dim, dim * 4), nn.GELU()), nn.Linear(dim * 4, dim))

    def forward(self, x):
        return self.layers(x)


class Block(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = Attention(dim, heads)
        self.ln2 = nn.LayerNorm(dim, eps=1e-6)
        self.ffn = FeedForward(dim)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.ffn(self.ln2(x))


class Backbone(nn.Module):
    def __init__(self, dim, depth, heads):
        super().__init__()
        self.patch_embed = nn.Module()
        self.patch_embed.projection = nn.Conv2d(3, dim, 16, stride=16, padding=2)
        self.pos_embed = nn.Parameter(torch.zeros(1, 192, dim))
        self.layers = nn.ModuleList(Block(dim, heads) for _ in range(depth))
        self.ln1 = nn.LayerNorm(dim, eps=1e-6)

    def forward(self, x):
        x = self.patch_embed.projection(x)
        b, c, h, w = x.shape
        x = x.flatten(2).transpose(1, 2) + self.pos_embed
        for layer in self.layers:
            x = layer(x)
        return self.ln1(x).transpose(1, 2).reshape(b, c, h, w)


def scalar_branch(dim, points):
    layers = []
    for kernel in [(4, 3), (2, 2), (2, 2)]:
        layers += [nn.Conv2d(dim, dim, 3, padding=1), nn.BatchNorm2d(dim), nn.MaxPool2d(kernel), nn.ReLU()]
    return nn.Sequential(*layers, nn.Conv2d(dim, points, 1), nn.Sigmoid())


def sparsemax(x):
    ordered = x.sort(dim=-1, descending=True).values
    cumulative = ordered.cumsum(-1) - 1
    steps = torch.arange(1, x.shape[-1] + 1, device=x.device, dtype=x.dtype)
    support = (steps * ordered > cumulative).sum(-1, keepdim=True)
    return (x - cumulative.gather(-1, support - 1) / support).clamp(min=0)


class Head(nn.Module):
    def __init__(self, dim, points):
        super().__init__()
        layers = []
        for channels in (dim, 256):
            layers += [nn.ConvTranspose2d(channels, 256, 4, stride=2, padding=1, bias=False), nn.BatchNorm2d(256), nn.ReLU()]
        self.deconv_layers = nn.Sequential(*layers)
        self.final_layer = nn.Conv2d(256, points, 1)
        self.oks_layers = scalar_branch(dim, points)

    def forward(self, x):
        maps = self.final_layer(self.deconv_layers(x)).float()
        return sparsemax(maps.flatten(2) / 0.5).clamp(0, 1).reshape(maps.shape), self.oks_layers(x).flatten(1).float()


class PMPose(nn.Module):
    SIZES = {"s": (384, 12, 12), "b": (768, 12, 12), "l": (1024, 24, 16), "h": (1280, 32, 16)}
    MIRROR = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 17, 18, 19, 20, 21, 22]

    def __init__(self, size):
        super().__init__()
        self.backbone = Backbone(*self.SIZES[size])
        self.head = Head(self.SIZES[size][0], 23)

    def forward(self, x):
        maps, score = self.head(self.backbone(x))
        maps_mirror, score_mirror = self.head(self.backbone(x.flip(-1)))
        return (maps + maps_mirror.flip(-1)[:, self.MIRROR]) / 2, (score + score_mirror[:, self.MIRROR]) / 2


class Ignored:
    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        pass


class WeightsUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        allowed = module in ("collections", "torch", "torch._utils", "torch.storage") and not name.startswith("load")
        return super().find_class(module, name) if allowed else Ignored


class WeightsPickle:
    Unpickler = WeightsUnpickler


def load_pmpose(path, size="h", device="cuda"):
    stored = torch.load(path, map_location="cpu", pickle_module=WeightsPickle, weights_only=False)["state_dict"]
    with torch.device("meta"):
        model = PMPose(size)
    unused = ("head.probability_layers", "head.visibility_layers", "head.error_layers")
    weights = {k: v for k, v in stored.items() if k.startswith(("backbone.", "head.")) and not k.startswith(unused)}
    model.load_state_dict(weights, assign=True)
    return model.to(device).eval()


def crop_athlete(photo, mask):
    outline, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    outline = [c for c in outline if len(c) > 3]
    if not outline:
        return None
    filled = np.zeros(mask.shape, dtype=np.uint8)
    cv2.drawContours(filled, outline, -1, 1, cv2.FILLED)
    dimmed = cv2.addWeighted(photo, 0.75, photo * filled[..., None], 0.25, 0)
    ys, xs = np.nonzero(filled)
    low, high = np.array([xs.min(), ys.min()], dtype=np.float32), np.array([xs.max() + 1, ys.max() + 1], dtype=np.float32)
    center = (low + high) / 2
    width, height = (high - low) * 1.25
    scale = np.array([max(width, height * 0.75), max(height, width / 0.75)])
    zoom = np.array([191, 255]) / scale
    warp = np.array([[zoom[0], 0, zoom[0] * (scale[0] / 2 - center[0])], [0, zoom[1], zoom[1] * (scale[1] / 2 - center[1])]], dtype=np.float32)
    crop = cv2.warpAffine(dimmed, warp, (192, 256), flags=cv2.INTER_LINEAR)
    return ((crop - MEAN) / STD).transpose(2, 0, 1), center, scale


def refine_peaks(maps):
    points, height, width = maps.shape
    flat = maps.reshape(points, -1).argmax(axis=1)
    peaks = np.stack([flat % width, flat // width], axis=1).astype(np.float64)
    refined = peaks.copy()
    for k in range(points):
        top = maps[k].max()
        if top <= 0:
            continue
        blurred = cv2.GaussianBlur(np.pad(maps[k], 5), (11, 11), 0)[5:-5, 5:-5]
        logs = np.pad(np.log(np.clip(blurred * top / (blurred.max() + 1e-12), 1e-3, 50)), 1, mode="edge")
        x, y = peaks[k].astype(int) + 1
        around = logs[y - 1:y + 2, x - 1:x + 2]
        slope = np.array([around[1, 2] - around[1, 0], around[2, 1] - around[0, 1]]) / 2
        cross = (around[2, 2] - around[1, 2] - around[2, 1] + 2 * around[1, 1] - around[1, 0] - around[0, 1] + around[0, 0]) / 2
        curve = np.array([[around[1, 2] - 2 * around[1, 1] + around[1, 0], cross], [cross, around[2, 1] - 2 * around[1, 1] + around[0, 1]]])
        refined[k] -= np.linalg.pinv(curve + np.finfo(np.float32).eps * np.eye(2)) @ slope
    return refined


@torch.inference_mode()
def estimate_pose(model, photo, mask, half=True):
    """Return a (17, 3) array of x, y, score for the athlete inside mask, in photo coordinates."""
    prepared = crop_athlete(photo, mask)
    if prepared is None:
        return np.full((17, 3), np.nan, dtype=np.float32)
    crop, center, scale = prepared
    device = next(model.parameters()).device
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=half):
        maps, score = model(torch.from_numpy(crop).float()[None].to(device))
    points = refine_peaks(maps[0].cpu().numpy()) / [47, 63] * scale + center - scale / 2
    return np.column_stack([points, score[0].cpu().numpy()])[:17].astype(np.float32)
