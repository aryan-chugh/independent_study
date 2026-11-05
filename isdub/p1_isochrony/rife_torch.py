"""RIFE v4.26 (Practical-RIFE) in plain PyTorch, so it runs on CUDA without Vulkan.

Architecture vendored from hzwer/Practical-RIFE ``train_log/IFNet_HDv3.py`` and
``model/warplayer.py`` (MIT License, Copyright (c) 2021 hzwer), trimmed to inference.
Huang et al., "Real-Time Intermediate Flow Estimation for Video Frame
Interpolation", ECCV 2022.

Weights come from the author's Hugging Face repo ``hzwer/RIFE``
(``RIFEv4.26_0921.zip`` -> ``flownet.pkl``) and are loaded with
``torch.load(weights_only=True)``: a plain tensor dict, no pickled code runs.
"""
from __future__ import annotations

import os
import zipfile

import numpy as np

HF_REPO = "hzwer/RIFE"
HF_FILE = "RIFEv4.26_0921.zip"


def _build():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    def conv(cin, cout, k=3, s=1, p=1, d=1):
        return nn.Sequential(nn.Conv2d(cin, cout, k, s, p, dilation=d, bias=True), nn.LeakyReLU(0.2, True))

    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.cnn0 = nn.Conv2d(3, 16, 3, 2, 1)
            self.cnn1 = nn.Conv2d(16, 16, 3, 1, 1)
            self.cnn2 = nn.Conv2d(16, 16, 3, 1, 1)
            self.cnn3 = nn.ConvTranspose2d(16, 4, 4, 2, 1)
            self.relu = nn.LeakyReLU(0.2, True)

        def forward(self, x):
            x = self.relu(self.cnn0(x))
            x = self.relu(self.cnn1(x))
            x = self.relu(self.cnn2(x))
            return self.cnn3(x)

    class ResConv(nn.Module):
        def __init__(self, c):
            super().__init__()
            self.conv = nn.Conv2d(c, c, 3, 1, 1)
            self.beta = nn.Parameter(torch.ones((1, c, 1, 1)))
            self.relu = nn.LeakyReLU(0.2, True)

        def forward(self, x):
            return self.relu(self.conv(x) * self.beta + x)

    class IFBlock(nn.Module):
        def __init__(self, cin, c=64):
            super().__init__()
            self.conv0 = nn.Sequential(conv(cin, c // 2, 3, 2, 1), conv(c // 2, c, 3, 2, 1))
            self.convblock = nn.Sequential(*[ResConv(c) for _ in range(8)])
            self.lastconv = nn.Sequential(nn.ConvTranspose2d(c, 4 * 13, 4, 2, 1), nn.PixelShuffle(2))

        def forward(self, x, flow=None, scale=1.0):
            x = F.interpolate(x, scale_factor=1.0 / scale, mode="bilinear", align_corners=False)
            if flow is not None:
                flow = F.interpolate(flow, scale_factor=1.0 / scale, mode="bilinear", align_corners=False) / scale
                x = torch.cat((x, flow), 1)
            tmp = self.lastconv(self.convblock(self.conv0(x)))
            tmp = F.interpolate(tmp, scale_factor=scale, mode="bilinear", align_corners=False)
            return tmp[:, :4] * scale, tmp[:, 4:5], tmp[:, 5:]

    grids: dict = {}

    def warp(img, flow):
        key = (str(flow.device), tuple(flow.shape))  # grids are float32 regardless of the net dtype
        if key not in grids:
            n, _, h, w = flow.shape
            gx = torch.linspace(-1.0, 1.0, w, device=flow.device).view(1, 1, 1, w).expand(n, -1, h, -1)
            gy = torch.linspace(-1.0, 1.0, h, device=flow.device).view(1, 1, h, 1).expand(n, -1, -1, w)
            grids[key] = torch.cat([gx, gy], 1)
        # Sample in float32 even when the network runs in half precision: fp16 spacing near 1.0
        # (~0.001) is coarser than one pixel of a 1280-wide frame in normalised coordinates.
        flow = flow.float()
        flow = torch.cat([flow[:, 0:1] / ((img.shape[3] - 1.0) / 2.0), flow[:, 1:2] / ((img.shape[2] - 1.0) / 2.0)], 1)
        g = (grids[key] + flow).permute(0, 2, 3, 1)
        out = F.grid_sample(img.float(), g, mode="bilinear", padding_mode="border", align_corners=True)
        return out.to(img.dtype)

    class IFNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.block0 = IFBlock(7 + 8, c=192)
            self.block1 = IFBlock(8 + 4 + 8 + 8, c=128)
            self.block2 = IFBlock(8 + 4 + 8 + 8, c=96)
            self.block3 = IFBlock(8 + 4 + 8 + 8, c=64)
            self.block4 = IFBlock(8 + 4 + 8 + 8, c=32)
            self.encode = Head()

        def forward(self, img0, img1, timestep: float, scale_list):
            t = img0[:, :1] * 0 + timestep
            f0, f1 = self.encode(img0), self.encode(img1)
            w0, w1 = img0, img1
            flow = mask = feat = None
            for i, blk in enumerate([self.block0, self.block1, self.block2, self.block3, self.block4]):
                if flow is None:
                    flow, mask, feat = blk(torch.cat((img0, img1, f0, f1, t), 1), None, scale=scale_list[i])
                else:
                    wf0, wf1 = warp(f0, flow[:, :2]), warp(f1, flow[:, 2:4])
                    fd, mask, feat = blk(torch.cat((w0, w1, wf0, wf1, t, mask, feat), 1), flow, scale=scale_list[i])
                    flow = flow + fd
                w0, w1 = warp(img0, flow[:, :2]), warp(img1, flow[:, 2:4])
            m = torch.sigmoid(mask)
            return w0 * m + w1 * (1 - m)

    return IFNet


def weights_path(cache_dir: str | None = None) -> str:
    """Download (once) and extract ``flownet.pkl``; returns its local path.

    ``ISDUB_RIFE_WEIGHTS`` points at an existing ``flownet.pkl`` and skips the download.
    """
    env = os.environ.get("ISDUB_RIFE_WEIGHTS")
    if env and os.path.exists(env):
        return env
    from huggingface_hub import hf_hub_download

    cache_dir = cache_dir or os.path.join(os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")),
                                          "isdub-rife426")
    out = os.path.join(cache_dir, "flownet.pkl")
    if not os.path.exists(out):
        z = hf_hub_download(HF_REPO, HF_FILE)
        os.makedirs(cache_dir, exist_ok=True)
        with zipfile.ZipFile(z) as zf, open(out + ".tmp", "wb") as f:
            f.write(zf.read("RIFEv4.26_0921/flownet.pkl"))
        os.replace(out + ".tmp", out)
    return out


class RifeTorch:
    """Callable ``(frame0, frame1, t) -> frame_t`` on BGR uint8 frames."""

    def __init__(self, device: str | None = None, scale: float = 1.0, weights: str | None = None, fp16: bool | None = None):
        import torch

        from ..core.device import default_device

        self.torch = torch
        self.device = device or default_device()
        self.scale = scale
        net = _build()()
        sd = torch.load(weights or weights_path(), map_location="cpu", weights_only=True)
        sd = {k.removeprefix("module."): v for k, v in sd.items()}
        own = net.state_dict()
        missing = [k for k in own if k not in sd]
        if missing:
            raise RuntimeError(f"RIFE weights do not match the architecture; missing {missing[:5]}")
        net.load_state_dict({k: sd[k] for k in own})  # drops training-only teacher/caltime layers
        # Half precision only where tensor cores make it worth it (Pascal fp16 is slow).
        if fp16 is None:
            fp16 = self.device == "cuda" and torch.cuda.get_device_capability()[0] >= 7
        self.dtype = torch.float16 if fp16 else torch.float32
        self.net = net.to(self.device, self.dtype).eval()

    def _tensor(self, frame: np.ndarray):
        x = self.torch.from_numpy(np.ascontiguousarray(frame[:, :, ::-1])).to(self.device)
        return x.permute(2, 0, 1)[None].to(self.dtype) / 255.0

    def __call__(self, f0: np.ndarray, f1: np.ndarray, t: float) -> np.ndarray:
        torch = self.torch
        import torch.nn.functional as F

        h, w = f0.shape[:2]
        pad = max(64, int(64 / self.scale))
        ph, pw = ((h - 1) // pad + 1) * pad, ((w - 1) // pad + 1) * pad
        a = F.pad(self._tensor(f0), (0, pw - w, 0, ph - h))
        b = F.pad(self._tensor(f1), (0, pw - w, 0, ph - h))
        s = self.scale
        with torch.no_grad():
            out = self.net(a, b, float(t), [16 / s, 8 / s, 4 / s, 2 / s, 1 / s])
        img = (out[0, :, :h, :w].float().clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy()
        return np.ascontiguousarray(img[:, :, ::-1])
