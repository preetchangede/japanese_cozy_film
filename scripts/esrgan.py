"""Minimal Real-ESRGAN SRVGGNetCompact inference (CPU)."""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

torch.set_num_threads(4)


class SRVGGNetCompact(nn.Module):
    def __init__(self, num_in_ch=3, num_out_ch=3, num_feat=64, num_conv=16, upscale=4):
        super().__init__()
        self.upscale = upscale
        body = [nn.Conv2d(num_in_ch, num_feat, 3, 1, 1), nn.PReLU(num_parameters=num_feat)]
        for _ in range(num_conv):
            body += [nn.Conv2d(num_feat, num_feat, 3, 1, 1), nn.PReLU(num_parameters=num_feat)]
        body += [nn.Conv2d(num_feat, num_out_ch * upscale * upscale, 3, 1, 1)]
        self.body = nn.ModuleList(body)
        self.upsampler = nn.PixelShuffle(upscale)

    def forward(self, x):
        out = x
        for layer in self.body:
            out = layer(out)
        out = self.upsampler(out)
        return out + F.interpolate(x, scale_factor=self.upscale, mode="nearest")


MODELS = {
    "animevideov3": ("/home/user/work/models/realesr-animevideov3.pth", 16),
    "generalv3": ("/home/user/work/models/realesr-general-x4v3.pth", 32),
}


def load(name):
    path, nconv = MODELS[name]
    m = SRVGGNetCompact(num_conv=nconv)
    sd = torch.load(path, map_location="cpu", weights_only=True)
    sd = sd.get("params_ema", sd.get("params", sd))
    m.load_state_dict(sd, strict=True)
    m.eval()
    return m


@torch.inference_mode()
def upscale(model, rgb, tile=None):
    """rgb: HxWx3 float32 [0,1] -> 4H x 4W x 3 float32."""
    x = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1)))[None]
    y = model(x)
    return y[0].clamp(0, 1).numpy().transpose(1, 2, 0)
