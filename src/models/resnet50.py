
import torch.nn as nn
from torchvision import models


class ResNet50(nn.Module):

    def __init__(self, num_classes=7):

        super().__init__()

        self.model = models.resnet50(
            weights="DEFAULT"
        )

        # Store feature size
        self.feature_dim = self.model.fc.in_features

        # Replace classifier
        self.model.fc = nn.Linear(
            self.feature_dim,
            num_classes
        )


    def forward(self, x):

        return self.model(x)


    def extract_features(self, x):

        # Remove final classification layer
        features = self.model.conv1(x)
        features = self.model.bn1(features)
        features = self.model.relu(features)
        features = self.model.maxpool(features)

        features = self.model.layer1(features)
        features = self.model.layer2(features)
        features = self.model.layer3(features)
        features = self.model.layer4(features)

        features = self.model.avgpool(features)

        features = features.view(
            features.size(0),
            -1
        )

        return features
