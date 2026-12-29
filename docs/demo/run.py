"""What the demo in the README shows: finding the same product picture after small changes.

The pictures are drawn here. The comparing and grouping are the project's own code. Its usual
picture model (EfficientNet) was not on this computer, so a similar one (ResNet-50) stands in.
From the repository: python docs/demo/run.py > docs/demo/run.json
"""

import hashlib
import json

import numpy as np
import torch
from PIL import Image, ImageDraw
from torchvision import models, transforms

from image_cluster.core.clusters import build_clusters
from image_cluster.core.index import SimilarityIndex

SIZE = 400


def draw(shapes: list[tuple], shift: tuple[int, int] = (0, 0), zoom: float = 1.0,
         paper: str = "#ffffff") -> Image.Image:
    picture = Image.new("RGB", (SIZE, SIZE), paper)
    pen = ImageDraw.Draw(picture)
    for kind, box, colour in shapes:
        x0, y0, x1, y1 = (
            (v - SIZE / 2) * zoom + SIZE / 2 + shift[n % 2] for n, v in enumerate(box)
        )
        if kind == "ring":
            pen.ellipse((x0, y0, x1, y1), outline=colour, width=int(22 * zoom))
        else:
            getattr(pen, kind)((x0, y0, x1, y1), fill=colour)
    return picture


MUG = [("ring", (235, 150, 335, 270), "#2f6fd0"), ("rectangle", (110, 120, 270, 310), "#2f6fd0"),
       ("ellipse", (110, 100, 270, 140), "#1d4f9c")]
LAMP = [("rectangle", (190, 170, 210, 330), "#8a6d3b"),
        ("ellipse", (130, 315, 270, 345), "#8a6d3b"),
        ("ellipse", (100, 70, 300, 200), "#f2c14e")]
PICTURES = {
    "mug": draw(MUG),
    "mug, cropped": draw(MUG, zoom=1.25, shift=(12, -8)),
    "mug, cream paper": draw(MUG, paper="#f6eedd"),
    "lamp": draw(LAMP),
}


def fingerprints(pictures: list[Image.Image]) -> np.ndarray:
    weights = models.ResNet50_Weights.IMAGENET1K_V1
    model = models.resnet50(weights=weights).eval()
    model.fc = torch.nn.Identity()
    prepare = transforms.Compose([
        transforms.Resize((224, 224)), transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    with torch.no_grad():
        rows = model(torch.stack([prepare(p) for p in pictures])).numpy()
    return rows / np.linalg.norm(rows, axis=1, keepdims=True)


if __name__ == "__main__":
    names, pictures = list(PICTURES), list(PICTURES.values())
    rows = fingerprints(pictures)
    closest = SimilarityIndex(dimension=rows.shape[1], threshold=-1).find_pairs_within(rows, names)
    out = {
        "exact_copies": len(names) - len({hashlib.md5(p.tobytes()).digest() for p in pictures}),
        "how_alike": {f"{a} / {b}": round(s, 3) for a, b, s in closest},
        "groups": {},
    }
    for strictness in (0.7, 0.75, 0.8, 0.85, 0.91, 0.97):
        pairs = SimilarityIndex(rows.shape[1], strictness).find_pairs_within(rows, names)
        out["groups"][str(strictness)] = sorted(sorted(g) for g in build_clusters(pairs).values())
    print(json.dumps(out, indent=1))
