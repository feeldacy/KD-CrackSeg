import torch.nn as nn

class DWSep(nn.Module):
    def __init__(
        self,
        in_channels,
        filters_pointwise,
        strides_depthwise=1,
        padding_depthwise=1,
        alpha=1.0,
    ):
        super().__init__()

        out_channels = int(filters_pointwise * alpha)
        if out_channels < 1:
            raise ValueError("filters_pointwise * alpha must be at least 1")

        self.depthwise = nn.Sequential(
            nn.Conv2d(
                in_channels,
                in_channels,
                kernel_size=3,
                stride=strides_depthwise,
                padding=padding_depthwise,
                groups=in_channels,
                bias=False,
            ),
            nn.BatchNorm2d(in_channels),
            nn.ReLU6(inplace=True),
        )
        self.pointwise = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU6(inplace=True),
        )

    def forward(self, x):
        x = self.depthwise(x)
        return self.pointwise(x)
