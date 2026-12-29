"""What every picture model has in common, and how a picture file becomes something it can read."""

from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageOps

Image.MAX_IMAGE_PIXELS = 100_000_000  # a small file can claim to be enormous; refuse those


class PictureError(Exception):
    """This one picture can't be used. The others can."""


class ModelError(Exception):
    """The model can't be used at all: not installed, no key, limit reached, no connection."""


class EmbeddingBackend(ABC):
    """Turns pictures into fingerprints: rows of numbers, close for pictures that look alike."""

    name: str
    batch_size = 16
    is_remote = False  # pictures leave this computer
    default_limit: int | None = None  # how many new pictures one run sends at most

    @abstractmethod
    def embed(self, pictures: list[Image.Image]) -> np.ndarray:
        """One row per picture, in order. Raises ModelError if it can't answer for all of them."""


def open_picture(path: Path) -> Image.Image:
    """Open a file as a person sees it: upright, and on white where it is transparent."""
    try:
        with Image.open(path) as raw:
            picture = ImageOps.exif_transpose(raw)
            if picture.mode in ("RGBA", "LA", "PA") or "transparency" in picture.info:
                picture = picture.convert("RGBA")
                paper = Image.new("RGBA", picture.size, "white")
                picture = Image.alpha_composite(paper, picture)
            return picture.convert("RGB")
    except Exception as e:  # Pillow raises many kinds for broken files
        raise PictureError(f"can't be opened as a picture ({type(e).__name__})") from e


def trim(picture: Image.Image) -> Image.Image:
    """Cut off an empty margin of one colour. Otherwise a border alone makes a picture look new."""
    w, h = picture.size
    corners = [picture.getpixel(at) for at in ((0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1))]
    if any(max(c) - min(c) > 12 for c in zip(*corners, strict=True)):
        return picture
    paper = Image.new("RGB", picture.size, corners[0])
    differs = ImageChops.difference(picture, paper).convert("L").point(lambda v: 255 * (v > 16))
    box = differs.getbbox()
    if box is None or (box[2] - box[0]) * (box[3] - box[1]) < 0.05 * w * h:
        return picture  # nothing but margin, or almost: then leave it alone
    return picture.crop(box)


def unit_rows(rows: np.ndarray) -> np.ndarray:
    """Scale every row to length 1, so that multiplying two rows gives how alike they are."""
    rows = np.asarray(rows, dtype=np.float32)
    lengths = np.linalg.norm(rows, axis=1, keepdims=True)
    if not np.isfinite(rows).all() or (lengths == 0).any():
        raise ModelError("the model returned an unusable fingerprint")
    return rows / lengths
