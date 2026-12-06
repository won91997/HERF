"""The five experts adapted to the field geometry (5 shots x 3000 samples x 256 receivers -> 256 x 256).

All adaptations train the authors' released networks from scratch; outputs are in [0, 1].
  inversionnet256  OpenFWI InversionNet; pooled bottleneck and one more upsampling stage
  aba256           ABA-FWI 2.0; pooled features and one more upsampling stage
  ddnet70_256      DDNet70; only the decoder output sizes change (32/64/128/256)
  futefwi256       FuTE-FWI at its native 2000 x 70 -> 140 x 70, output upsampled and refined
  tdmf256          TDMF-FWI at its native 1000 x 70 -> 70 x 70, output upsampled and refined
Each builder imports its upstream code on first use, so one process should build one expert.
"""
import importlib.util
import sys
import types
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from herf.experts import THIRD_PARTY  # noqa: E402

FIELD_EXPERTS = ("inversionnet256", "aba256", "tdmf256", "ddnet70_256", "futefwi256")


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_inversionnet256():
    sys.path.insert(0, str(THIRD_PARTY / "OpenFWI"))
    from network import ConvBlock, DeconvBlock, InversionNet

    class InversionNet256(InversionNet):
        def __init__(self):
            super().__init__()
            self.bottleneck_pool = nn.AdaptiveAvgPool2d((8, 8))
            self.convblock8 = ConvBlock(256, 512, kernel_size=(8, 8), padding=0)
            self.deconv1_1 = DeconvBlock(512, 512, kernel_size=8, stride=1)
            self.deconv6_1 = DeconvBlock(32, 32, kernel_size=4, stride=2, padding=1)
            self.deconv6_2 = ConvBlock(32, 32)

        def forward(self, x):
            if x.shape[1:] != (5, 3000, 256):
                raise ValueError(f"Expected [B,5,3000,256], got {tuple(x.shape)}")
            x = self.convblock1(x)
            x = self.convblock2_1(x)
            x = self.convblock2_2(x)
            x = self.convblock3_1(x)
            x = self.convblock3_2(x)
            x = self.convblock4_1(x)
            x = self.convblock4_2(x)
            x = self.convblock5_1(x)
            x = self.convblock5_2(x)
            x = self.convblock6_1(x)
            x = self.convblock6_2(x)
            x = self.convblock7_1(x)
            x = self.convblock7_2(x)
            x = self.convblock8(self.bottleneck_pool(x))
            x = self.deconv1_1(x)
            x = self.deconv1_2(x)
            x = self.deconv2_1(x)
            x = self.deconv2_2(x)
            x = self.deconv3_1(x)
            x = self.deconv3_2(x)
            x = self.deconv4_1(x)
            x = self.deconv4_2(x)
            x = self.deconv5_1(x)
            x = self.deconv5_2(x)
            x = self.deconv6_1(x)
            x = self.deconv6_2(x)
            x = self.deconv6(x)
            if x.shape[-2:] != (256, 256):
                raise RuntimeError(f"Unexpected output shape: {tuple(x.shape)}")
            return (x + 1.0) * 0.5

    return InversionNet256()


def build_aba256():
    root = THIRD_PARTY / "ABA-FWI_2.0"
    sys.path.insert(0, str(root))
    sys.modules.setdefault("data.show", types.ModuleType("data.show"))
    source = _load("aba_fwi_source", root / "net" / "ABA_FWI.py")

    class ABAFWI256(source.ABA_FWI):
        def __init__(self):
            super().__init__()
            self.feature_pool = nn.AdaptiveAvgPool2d((128, 128))
            self.convblock5_1 = source.ConvBlock(128, 128, stride=2, padding=1)
            self.deconv6_1 = source.DeconvBlock(32, 32, kernel_size=4, stride=2, padding=1)
            self.deconv6_2 = source.ConvBlock(32, 32)

        def forward(self, x):
            if x.shape[1:] != (5, 3000, 256):
                raise ValueError(f"Expected [B,5,3000,256], got {tuple(x.shape)}")
            x0 = self.convblock1(x)
            x0 = self.convblock2_1(x0)
            x0 = self.convblock2_2(x0)
            x0 = self.convblock3_1(x0)
            x0 = self.convblock3_2(x0)

            x1 = self.convblock4_1(x0)
            x2 = self.convblock4_2(x1)
            x2_wt = self.wt0(self.feature_pool(x2))
            x3 = self.convblock5_1(x2_wt)
            x4 = self.convblock5_2(x3)
            x4_wt = self.wt1(x4)
            x5 = self.convblock6_1(x4_wt)
            x6 = self.convblock6_2(x5)
            x6_wt = self.wt2(x6)
            x7 = self.convblock7_1(x6_wt)
            x8 = self.convblock7_2(x7)
            x9 = self.convblock8_1(x8)
            x10 = self.convblock8_2(x9)

            y0 = self.deconv2_1(x10)
            y1 = self.deconv2_2(self.change_channel1(torch.cat((x8, y0), dim=1)))
            y1 = self.CBAM_model1(y1)
            y2 = self.deconv3_1(y1)
            y3 = self.deconv3_2(self.change_channel2(torch.cat((self.change_channel0(x6_wt), y2), dim=1)))
            y3 = self.CBAM_model2(y3)
            y4 = self.deconv4_1(y3)
            y5 = self.CBAM_model3(self.deconv4_2(y4))
            y6 = self.deconv5_1(y5)
            y7 = self.CBAM_model4(self.deconv5_2(y6))
            y8 = self.deconv6_2(self.deconv6_1(y7))
            out = self.deconv6(y8)
            if out.shape[-2:] != (256, 256):
                raise RuntimeError(f"Unexpected output shape: {tuple(out.shape)}")
            return (out + 1.0) * 0.5

    return ABAFWI256()


def build_ddnet70_256():
    source = _load("ddnet70_source", THIRD_PARTY / "ABA-FWI_2.0" / "net" / "DDNet70.py")

    class DDNet70_256(source.DDNet70Model):
        def __init__(self):
            super().__init__(n_classes=1, in_channels=5, is_deconv=True, is_batchnorm=True)
            self.up5 = source.unetUp(512, 256, output_lim=[32, 32], is_deconv=True)
            self.up4 = source.unetUp(256, 128, output_lim=[64, 64], is_deconv=True)
            self.up3 = source.netUp(128, 64, output_lim=[128, 128], is_deconv=True)
            self.up2 = source.netUp(64, 32, output_lim=[256, 256], is_deconv=True)

        def forward(self, x):
            if x.shape[1:] != (5, 3000, 256):
                raise ValueError(f"Expected [B,5,3000,256], got {tuple(x.shape)}")
            velocity, boundary = super().forward(x)
            if velocity.shape[-2:] != (256, 256):
                raise RuntimeError(f"Unexpected output shape: {tuple(velocity.shape)}")
            # Velocity head is tanh in [-1, 1]; field labels are in [0, 1]. The zero-weighted
            # boundary term keeps every parameter in the graph for DDP.
            return (velocity + 1.0) * 0.5, boundary

    return DDNet70_256()


class RefinedTrunk(nn.Module):
    """Released fixed-size trunk; gathers resampled to its input, output upsampled to 256 x 256 and refined."""

    def __init__(self, trunk, native_input):
        super().__init__()
        self.trunk = trunk
        self.native_input = native_input
        self.refine = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 1, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        if x.ndim != 4 or x.shape[1] != 5 or x.shape[-2:] != (3000, 256):
            raise ValueError(f"Expected (N, 5, 3000, 256), got {tuple(x.shape)}")
        x_native = F.interpolate(x, size=self.native_input, mode="bilinear", align_corners=False)
        y = F.interpolate(self.trunk(x_native), size=(256, 256), mode="bilinear", align_corners=False)
        return self.refine(y)


def build_futefwi256():
    sys.path.insert(0, str(THIRD_PARTY / "fute-fwi"))
    from models import FuteFWI
    return RefinedTrunk(FuteFWI(), (2000, 70))


def build_tdmf256():
    sys.path.insert(0, str(THIRD_PARTY / "TDMF-FWI"))
    sys.modules.setdefault("data.show", types.ModuleType("data.show"))
    from net.TDMF_FWI import TDMF_FWI
    return RefinedTrunk(TDMF_FWI(), (1000, 70))


def build_field_model(name):
    return {"inversionnet256": build_inversionnet256, "aba256": build_aba256, "ddnet70_256": build_ddnet70_256,
            "futefwi256": build_futefwi256, "tdmf256": build_tdmf256}[name]()


def split_output(out):
    """(velocity, zero-weighted auxiliary term) for single- and dual-head networks."""
    if isinstance(out, (list, tuple)):
        return out[0], out[1].sum() * 0.0
    return out, None
