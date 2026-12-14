import torch
import torch.nn as nn
import torch.nn.functional as F

from modules import patch_embedding, position_embedding, swin_transformer, duc, conv_block, affm, lam

class LACTNet(nn.Module):
    def __init__(self, in_ch=3, num_classes=1, window_size=7,
                 arch_variant="lactnet"):
        super().__init__()
        self.num_classes = num_classes
        self.window_size = window_size
        self.arch_variant = arch_variant

        # ---------- Swin branch (left) ----------
        self.patch_embed = patch_embedding.PatchEmbedding(in_ch, 64, patch_size=4)
        self.pos_embed = position_embedding.PositionEmbedding(embed_dim=64, img_size=256, patch_size=4)

        # Each Swin stage applies window attention and shifted-window attention.
        shift_size = window_size // 2
        self.swin1 = swin_transformer.SwinBlock(64, (64, 64), shift_size, window_size)
        self.swin2 = swin_transformer.SwinBlock(128, (32, 32), shift_size, window_size)
        self.swin3 = swin_transformer.SwinBlock(256, (16, 16), shift_size, window_size)
        self.swin4 = swin_transformer.SwinBlock(512, (8, 8), shift_size, window_size)

        # Downsample between Swin stages: halve spatial, double channels
        self.swin_down1 = nn.Conv2d(64, 128, kernel_size=2, stride=2)
        self.swin_down2 = nn.Conv2d(128, 256, kernel_size=2, stride=2)
        self.swin_down3 = nn.Conv2d(256, 512, kernel_size=2, stride=2)

        # ---------- ConvBlock branch (middle), each one downsamples x2 ----------
        self.conv1 = conv_block.ConvBlock(in_ch, 32)
        self.conv2 = conv_block.ConvBlock(32, 64)
        self.conv3 = conv_block.ConvBlock(64, 128)
        self.conv4 = conv_block.ConvBlock(128, 256)
        self.conv5 = conv_block.ConvBlock(256, 512)

        # ---------- AFFM: fuse (swin_i, conv_i+1) ----------
        self.affm1 = affm.AFFM(64, 64)
        self.affm2 = affm.AFFM(128, 128)
        self.affm3 = affm.AFFM(256, 256)
        self.affm4 = affm.AFFM(512, 512)

        # ---------- Decoder (Upblocks D1..D3) ----------
        self.d1 = duc.DUC(512, 256, 256)
        self.d2 = duc.DUC(256, 128, 128)
        self.d3 = duc.DUC(128, 64, 64)
        if arch_variant == "lactnet_hr":
            self.d4 = duc.DUC(64, 32, 32)
        # ---------- LAMs ----------
        self.lam3 = lam.LAM(128, num_classes)
        self.lam2 = lam.LAM(64, num_classes)
        if arch_variant == "lactnet_hr":
            self.lam1 = lam.LAM(32, num_classes)

    def forward(self, x, gts=None):
        # Swin stages use BHWC, while convolutions and fusion use BCHW.
        s = self.pos_embed(self.patch_embed(x))
        s1 = self.swin1(s)
        s2_in = self.swin_down1(s1.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        s2 = self.swin2(s2_in)
        s3_in = self.swin_down2(s2.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        s3 = self.swin3(s3_in)
        s4_in = self.swin_down3(s3.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        s4 = self.swin4(s4_in)

        # ConvBlock branch
        c1 = self.conv1(x)                         # (B, 32,  128, 128)
        c2 = self.conv2(c1)                        # (B, 64,   64,  64)
        c3 = self.conv3(c2)                        # (B, 128,  32,  32)
        c4 = self.conv4(c3)                        # (B, 256,  16,  16)
        c5 = self.conv5(c4)                        # (B, 512,   8,   8)

        # Convert Swin features to BCHW for fusion.
        f1 = self.affm1(s1.permute(0, 3, 1, 2), c2)
        f2 = self.affm2(s2.permute(0, 3, 1, 2), c3)
        f3 = self.affm3(s3.permute(0, 3, 1, 2), c4)
        f4 = self.affm4(s4.permute(0, 3, 1, 2), c5)

        # Decoder
        d1 = self.d1(f4, f3)
        d2 = self.d2(d1, f2)
        d2, l3 = self.lam3(d2)
        d3 = self.d3(d2, f1)
        d3, l2 = self.lam2(d3)
        if self.arch_variant == "lactnet_hr":
            d4 = self.d4(d3, c1)
            d4, l1 = self.lam1(d4)
            logits = F.interpolate(
                l1, size=x.shape[-2:], mode="bilinear", align_corners=False
            )
            return {
                "logits": logits,
                "l3": l3,
                "auxiliary_loss": logits.new_zeros(()),
            }
        logits = F.interpolate(
            l2, size=x.shape[-2:], mode="bilinear", align_corners=False
        )
        return {
            "logits": logits,
            "l3": l3,
            "auxiliary_loss": logits.new_zeros(()),
        }