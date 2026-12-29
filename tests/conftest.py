import csv

import numpy as np
import pytest
from PIL import Image

from image_cluster.backends import EmbeddingBackend


class ColourModel(EmbeddingBackend):
    """Stands in for the picture model: two pictures are alike if their colours are."""

    name = "colours"
    batch_size = 2

    def __init__(self):
        self.seen = 0
        self.stop_after = None

    def embed(self, pictures):
        if self.stop_after is not None and self.seen >= self.stop_after:
            raise KeyboardInterrupt
        self.seen += len(pictures)
        rows = np.array([p.resize((1, 1)).getpixel((0, 0)) for p in pictures], np.float32) + 1
        return rows / np.linalg.norm(rows, axis=1, keepdims=True)


@pytest.fixture
def model():
    return ColourModel()


@pytest.fixture
def paint(tmp_path):
    def paint(name, colour, size=(20, 20), mode="RGB"):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new(mode, size, colour).save(path)
        return path

    return paint


@pytest.fixture
def sheet(tmp_path):
    def sheet(rows, columns=("id", "local_path"), encoding="utf-8"):
        path = tmp_path / "catalogue.csv"
        with open(path, "w", newline="", encoding=encoding) as f:
            csv.writer(f).writerows([columns, *rows])
        return path

    return sheet


RED, ALMOST_RED, ORANGE, GREEN = (200, 10, 10), (201, 12, 10), (200, 60, 10), (10, 200, 10)
