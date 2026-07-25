import torch.nn as nn
from torchvision import models


class EfficientNet(nn.Module):

    def __init__(self, num_classes=7):

        super().__init__()

        self.model = models.efficientnet_b0(
            weights="DEFAULT"
        )

        # Store feature dimension
        self.feature_dim = self.model.classifier[1].in_features

        # Replace classifier
        self.model.classifier[1] = nn.Linear(
            self.feature_dim,
            num_classes
        )


    def forward(self, x):

        return self.model(x)


    def extract_features(self, x):

        # Extract convolutional features
        features = self.model.features(x)

        # Global average pooling
        features = self.model.avgpool(features)

        # Flatten
        features = features.view(
            features.size(0),
            -1
        )

        return features
