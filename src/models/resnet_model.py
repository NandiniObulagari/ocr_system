import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights


class ResNetModel(nn.Module):

    def __init__(self, num_classes=47):

        super(ResNetModel, self).__init__()

        self.model = resnet18(weights=ResNet18_Weights.DEFAULT)

        # CHANGE INPUT CHANNELS FROM 3 → 1
        self.model.conv1 = nn.Conv2d(
            1, 64, kernel_size=7, stride=2, padding=3, bias=False
        )

        # CHANGE OUTPUT CLASSES
        self.model.fc = nn.Linear(self.model.fc.in_features, num_classes)

    def forward(self, x):
        return self.model(x)