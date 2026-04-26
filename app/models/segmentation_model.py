import torch
import torch.nn as nn
from torchvision import models
from config import NUM_CLASSES, DEVICE

class DefectClassifier(nn.Module):
    def __init__(self, pretrained=True):
        super(DefectClassifier, self).__init__()

        # Load pretrained ResNet50
        weights = models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = models.resnet50(weights=weights)

        # Save the feature layer for Grad-CAM later
        self.features = nn.Sequential(*list(self.backbone.children())[:-2])

        # Global Average Pooling
        self.gap = nn.AdaptiveAvgPool2d(1)

        # Classifier head
        self.classifier = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(2048, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, NUM_CLASSES)
        )

    def forward(self, x):
        # Extract features
        x = self.features(x)
        # Global average pooling
        x = self.gap(x)
        # Flatten
        x = x.view(x.size(0), -1)
        # Classify
        x = self.classifier(x)
        return x

    @classmethod
    def load(cls, path, pretrained=False):
        model = cls(pretrained=pretrained)
        model.load_state_dict(torch.load(path, map_location=DEVICE))
        model = model.to(DEVICE)
        model.eval()
        return model