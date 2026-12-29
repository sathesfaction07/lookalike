"""From a list of products to groups of lookalikes."""

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from ..backends import EmbeddingBackend, PictureError
from ..backends.base import open_picture, trim
from .catalogue import Item
from .groups import Group, Link, find_links, make_groups
from .store import Store, content_key

Progress = Callable[[str, int, int], None]


@dataclass
class Comparison:
    items: list[Item]  # those that were compared
    links: list[Link]  # numbers in `items`, and how alike
    left_out: list[Item] = field(default_factory=list)
    new_fingerprints: int = 0

    def groups(self, threshold: float) -> list[Group]:
        return make_groups(len(self.items), self.links, threshold)


def compare(
    items: list[Item],
    model: EmbeddingBackend,
    store: Store,
    threshold: float,
    limit: int | None = None,
    progress: Progress = lambda what, done, total: None,
) -> Comparison:
    """Find every pair at or above `threshold`. Items that can't be compared get a `problem`."""
    keys: dict[str, str] = {}
    for item in items:
        if not item.problem and item.path is not None:
            try:
                keys[item.id] = content_key(item.path)
            except OSError as e:
                item.problem = f"could not be read ({e.strerror})"

    known = store.known()
    new: dict[str, list[Item]] = {}  # content that has no fingerprint yet, and who has it
    for item in items:
        if not item.problem and keys[item.id] not in known:
            new.setdefault(keys[item.id], []).append(item)
    limit = model.default_limit if limit is None else limit
    if limit is not None:
        for key in list(new)[limit:]:
            for item in new.pop(key):
                item.problem = f"not sent: this run stops at {limit} new pictures (see --limit)"

    waiting, done = list(new), 0
    batch: list[tuple[str, Image.Image]] = []
    for n, key in enumerate(waiting, 1):
        try:
            batch.append((key, trim(open_picture(new[key][0].path))))
        except PictureError as e:
            for item in new[key]:
                item.problem = str(e)
        if batch and (len(batch) == model.batch_size or n == len(waiting)):
            store.add([k for k, _ in batch], model.embed([p for _, p in batch]))
            done += len(batch)
            batch = []
        progress("Looking at new pictures", n, len(waiting))

    used = [i for i in items if not i.problem]
    contents = list(dict.fromkeys(keys[i.id] for i in used))
    rows = store.get(contents) if contents else np.zeros((0, 1), np.float32)
    first: dict[str, int] = {}
    links: list[Link] = []
    for n, item in enumerate(used):
        if keys[item.id] in first:
            links.append((first[keys[item.id]], n, 1.0))  # the very same file
        else:
            first[keys[item.id]] = n
    where = list(first.values())  # in the same order as `contents`
    links += [(where[a], where[b], score) for a, b, score in find_links(rows, threshold)]
    return Comparison(used, links, [i for i in items if i.problem], done)


def default_store(output: Path) -> Path:
    return output / ".lookalike" / "fingerprints.sqlite"
