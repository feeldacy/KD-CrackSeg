import torch
import torch.nn as nn
import torch.nn.functional as F

from modules import duc, dwsep_conv, lam

class LACTNet(nn.Module):
    def __init__(self, in_ch=3, num_classes=1):
        super().__init__()

        # ---------- ConvBlock branch (middle), each one downsamples x2 ----------
        self.conv1 = dwsep_conv.DWSep(in_ch, 32, strides_depthwise=2)
        self.conv2 = dwsep_conv.DWSep(32, 64, strides_depthwise=2)
        self.conv3 = dwsep_conv.DWSep(64, 128, strides_depthwise=2)
        self.conv4 = dwsep_conv.DWSep(128, 256, strides_depthwise=2)
        self.conv5 = dwsep_conv.DWSep(256, 512, strides_depthwise=2)

        # ---------- Decoder (Upblocks D1..D3) ----------
        self.d1 = duc.StuDUC(512, 256, 256)
        self.d2 = duc.StuDUC(256, 128, 128)
        self.d3 = duc.StuDUC(128, 64, 64)
        # ---------- LAMs ----------
        self.lam3 = lam.LAM(128, num_classes)
        self.lam2 = lam.LAM(64, num_classes)

    def forward(self, x, gts=None):
    
        # ConvBlock branch
        c1 = self.conv1(x)                         # (B, 32,  128, 128)
        c2 = self.conv2(c1)                        # (B, 64,   64,  64)
        c3 = self.conv3(c2)                        # (B, 128,  32,  32)
        c4 = self.conv4(c3)                        # (B, 256,  16,  16)
        c5 = self.conv5(c4)                        # (B, 512,   8,   8)

        # Decoder
        d1 = self.d1(c5, c4)
        d2 = self.d2(d1, c3)
        d2, l3 = self.lam3(d2)
        d3 = self.d3(d2, c2)
        d3, l2 = self.lam2(d3)
        logits = F.interpolate(
            l2, size=x.shape[-2:], mode="bilinear", align_corners=False
        )

        auxiliary_loss = logits.new_zeros(())
        if gts is not None and len(gts) > 0:
            target = gts[0].to(l3.device, dtype=l3.dtype)
            if target.shape[-2:] != l3.shape[-2:]:
                target = F.interpolate(target, size=l3.shape[-2:], mode="nearest")
            auxiliary_loss = F.binary_cross_entropy_with_logits(
                l3.squeeze(1), target.squeeze(1).float()
            )

        return {
            "logits": logits,
            "auxiliary_loss": auxiliary_loss,
        }