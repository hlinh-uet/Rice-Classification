import torch.nn as nn
from torchvision import models

from rice_classification.core.constants import CLASSES


def create_ensemble_models(device, use_imagenet_weights=True):
    mobile_weights = models.MobileNet_V2_Weights.IMAGENET1K_V1 if use_imagenet_weights else None
    resnet_weights = models.ResNet18_Weights.IMAGENET1K_V1 if use_imagenet_weights else None

    model1 = models.mobilenet_v2(weights=mobile_weights)
    model1.classifier[1] = nn.Linear(model1.last_channel, len(CLASSES))
    model1 = model1.to(device)

    model2 = models.resnet18(weights=resnet_weights)
    model2.fc = nn.Linear(model2.fc.in_features, len(CLASSES))
    model2 = model2.to(device)
    return model1, model2
