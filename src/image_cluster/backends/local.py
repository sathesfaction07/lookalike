"""Models that run on this computer. The first use downloads the model once; pictures stay here."""

import numpy as np
import torch
from PIL import Image
from torchvision import models, transforms

from .base import EmbeddingBackend, ModelError, unit_rows

# name: (how to build it, its trained weights, the last layer, which we take off)
MODELS = {
    "resnet50": (models.resnet50, models.ResNet50_Weights.IMAGENET1K_V1, "fc"),
    "efficientnet_b0": (
        models.efficientnet_b0,
        models.EfficientNet_B0_Weights.IMAGENET1K_V1,
        "classifier",
    ),
}
PREPARE = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)


class LocalBackend(EmbeddingBackend):
    batch_size = 32

    def __init__(self, name: str = "resnet50", **_):
        self.name = name
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        build, weights, last = MODELS[name]
        try:
            model = build(weights=weights)
        except OSError as e:  # includes a failed download
            raise ModelError(f"the model {name} could not be downloaded: {e}") from e
        # The last layer names what is in the picture. What comes before it describes how it looks.
        setattr(model, last, torch.nn.Identity())
        self.model = model.to(self.device).eval()

    def embed(self, pictures: list[Image.Image]) -> np.ndarray:
        batch = torch.stack([PREPARE(p) for p in pictures]).to(self.device)
        with torch.inference_mode():
            return unit_rows(self.model(batch).cpu().numpy())
