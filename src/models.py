import torch.nn as nn
from torchvision.models import resnet18

def make_resnet18(in_channels: int, n_classes: int = 11):
    m = resnet18(weights=None)
    m.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
    m.fc = nn.Linear(m.fc.in_features, n_classes)
    return m
