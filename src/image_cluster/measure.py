"""How well does this work on your pictures? Which threshold fits them?

    python -m image_cluster.measure FOLDER

The folder needs pictures of different things. Each is changed in ways sellers and websites change
them, and the program is asked which belong together. Half of the pictures choose the threshold; the
result is counted on the other half.
"""

import io
import sys
from pathlib import Path

import click
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageOps

from .backends import BACKENDS, ModelError, PictureError, get_embedding_backend
from .backends.base import open_picture, trim
from .core.catalogue import read

THRESHOLDS = [round(0.70 + n / 100, 2) for n in range(30)]


def _crop(p: Image.Image, keep: float) -> Image.Image:
    w, h = p.size
    x, y = int(w * (1 - keep) / 2), int(h * (1 - keep) / 2)
    return p.crop((x, y, w - x, h - y))


def _jpeg(p: Image.Image, quality: int) -> Image.Image:
    file = io.BytesIO()
    p.save(file, "JPEG", quality=quality)
    return Image.open(file).convert("RGB")


def _border(p: Image.Image) -> Image.Image:
    return ImageOps.expand(p, border=max(p.size) // 12, fill="white")


def _banner(p: Image.Image) -> Image.Image:
    p = p.copy()
    w, h = p.size
    ImageDraw.Draw(p).rectangle((0, int(h * 0.82), w, h), fill="#d3222a")
    return p


CHANGES = {
    "smaller": lambda p: p.resize((max(p.width // 3, 1), max(p.height // 3, 1))),
    "saved badly": lambda p: _jpeg(p, 20),
    "10% cut off": lambda p: _crop(p, 0.9),
    "30% cut off": lambda p: _crop(p, 0.7),
    "brighter": lambda p: ImageEnhance.Brightness(p).enhance(1.3),
    "less colour": lambda p: ImageEnhance.Color(p).enhance(0.4),
    "white border": _border,
    "red banner": _banner,
    "mirrored": ImageOps.mirror,
}


def similarities(pictures: list[Image.Image], model) -> tuple[np.ndarray, np.ndarray]:
    """How alike each picture is to its own changed copies, and to every other picture."""
    everything = [trim(f(p)) for p in pictures for f in (lambda x: x, *CHANGES.values())]
    size = model.batch_size
    rows = np.concatenate(
        [model.embed(everything[n : n + size]) for n in range(0, len(everything), size)]
    ).reshape(len(pictures), len(CHANGES) + 1, -1)
    own = np.einsum("pd,pcd->pc", rows[:, 0], rows[:, 1:])
    others = rows[:, 0] @ rows[:, 0].T
    return own, others[np.triu_indices(len(pictures), 1)]


def score(own: np.ndarray, others: np.ndarray, threshold: float) -> tuple[float, float]:
    """The share of changed copies found, and of different pictures wrongly taken for alike."""
    return float((own >= threshold).mean()), float((others >= threshold).mean())


def choose(own: np.ndarray, others: np.ndarray) -> float:
    """The lowest threshold that takes no two different pictures for alike."""
    return next((t for t in THRESHOLDS if not (others >= t).any()), THRESHOLDS[-1])


@click.command()
@click.argument("folder", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--model", default="resnet50", type=click.Choice(list(BACKENDS)), show_default=True)
def main(folder, model):
    """Measure how well changed copies of the pictures in FOLDER are found."""
    try:
        backend = get_embedding_backend(model)
        pictures = []
        for item in read(folder):
            try:
                picture = open_picture(item.path)
                picture.thumbnail((800, 800))
                pictures.append(picture)
            except PictureError as e:
                click.echo(f"left out {item.id}: {e}", err=True)
        if len(pictures) < 6:
            raise ModelError("at least 6 pictures are needed, better 50 or more")
        own_a, others_a = similarities(pictures[::2], backend)
        own_b, others_b = similarities(pictures[1::2], backend)
    except ModelError as e:
        click.echo(f"ERROR: {e}", err=True)
        sys.exit(2)
    threshold = choose(own_a, others_a)
    found, wrong = score(own_b, others_b, threshold)
    click.echo(f"{backend.name}: threshold {threshold}, chosen on {len(own_a)} pictures.")
    click.echo(f"On the other {len(own_b)}: {found:.0%} of the changed copies found,")
    click.echo(f"{wrong:.1%} of the pairs of different pictures wrongly taken for alike.")
    for n, name in enumerate(CHANGES):
        click.echo(f"  {name:12} {(own_b[:, n] >= threshold).mean():4.0%} found")


if __name__ == "__main__":
    main()
