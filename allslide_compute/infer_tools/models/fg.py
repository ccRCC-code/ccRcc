import math

import torch.nn as nn


class ForegroundSeg(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Sequential(nn.Conv2d(3, 8, kernel_size=3, stride=2, padding=1, bias=False),
                                   nn.BatchNorm2d(8, 8),
                                   nn.ReLU(True))
        self.conv2 = nn.Sequential(nn.Conv2d(8, 16, kernel_size=3, stride=1, padding=1, bias=False),
                                   nn.BatchNorm2d(16, 16),
                                   nn.ReLU(True))
        self.conv3 = nn.Sequential(nn.Conv2d(16, 16, kernel_size=3, stride=1, padding=1, bias=False),
                                   nn.BatchNorm2d(16, 16),
                                   nn.ReLU(True))
        self.dropout = nn.Dropout2d(0.4)
        self.conv4 = nn.Conv2d(16, 2, kernel_size=1, stride=1, padding=0, bias=True)
        self.up = nn.UpsamplingBilinear2d(scale_factor=2)

        self._initialize_weights()

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.dropout(x)
        x = self.conv4(x)
        x = self.up(x)
        return x, None


    def _initialize_weights(self):
         for m in self.modules():
             if isinstance(m, nn.Conv2d):
                 n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                 m.weight.data.normal_(0, math.sqrt(2. / n))
                 if m.bias is not None:
                     m.bias.data.zero_()
             elif isinstance(m, nn.BatchNorm2d):
                 m.weight.data.fill_(1)
                 m.bias.data.zero_()
             elif isinstance(m, nn.Linear):
                 m.weight.data.normal_(0, 0.01)
                 m.bias.data.zero_()

def foreground_seg(**kwargs):
    return ForegroundSeg()
