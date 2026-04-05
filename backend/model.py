import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np

CLASS_NAMES = [
    "AbdomenCT", "BreastMRI", "ChestCT",
    "ChestXray", "Hand", "HeadCT"
]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Match your notebook's val_tfms exactly
TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
])

def load_model(weights_path: str):
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(CLASS_NAMES))
    state = torch.load(weights_path, map_location=DEVICE)
    model.load_state_dict(state)
    model.eval()
    return model.to(DEVICE)

def preprocess(image: Image.Image) -> torch.Tensor:
    return TRANSFORM(image).unsqueeze(0).to(DEVICE)