import torch
import torch.nn as nn
import torch.nn.functional as F

class CNNBlock(nn.Module):
    def __init__(self, in_channels, out_channels=32):
        super(CNNBlock, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.bn = nn.BatchNorm2d(out_channels, momentum=1.0, affine=True, track_running_stats=False)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(kernel_size=2)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        x = self.pool(x)
        return x

class Finn_CNN(nn.Module):
    def __init__(self, num_classes):
        super(Finn_CNN, self).__init__()
        self.layer1 = CNNBlock(3, 32)     # Input RGB: 3 channels
        self.layer2 = CNNBlock(32, 32)
        self.layer3 = CNNBlock(32, 32)
        self.layer4 = CNNBlock(32, 32)

        # Input: 84x84 -> 4x maxpool(2x2) -> 5x5 feature map
        self.classifier = nn.Linear(32 * 5 * 5, num_classes)

    def forward(self, x):
        x = self.layer1(x)   # 84 -> 42
        x = self.layer2(x)   # 42 -> 21
        x = self.layer3(x)   # 21 -> 10
        x = self.layer4(x)   # 10 -> 5
        x = torch.flatten(x, 1)
        return self.classifier(x)
