import torch
import torch.nn as nn
import torch.nn.functional as F


class LAM(nn.Module):
    """Label-Aware Module.
    num_classes == 1 preserves the binary sigmoid gate.
    num_classes > 1 uses the background probability as a one-channel feature gate.
    """
    def __init__(self, in_channels, num_classes=1):
        super().__init__()
        self.num_classes = num_classes
        self.proj = nn.Conv2d(in_channels, num_classes, kernel_size=1)

    def forward(self, U):
        logits = self.proj(U)
        if self.num_classes == 1:
            mask = torch.sigmoid(logits)
        else:
            prob = torch.softmax(logits, dim=1)
            mask = 1.0 - prob[:, :1]
        U_bar = U * mask
        return U_bar, logits