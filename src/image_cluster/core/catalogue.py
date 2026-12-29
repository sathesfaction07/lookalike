"""What to compare: a CSV file with one product per line, or a folder of pictures."""

import csv
from dataclasses import dataclass
from pathlib import Path

ID_COLUMNS = ("id", "product_id", "sku")
FILE_COLUMNS = ("local_path", "path", "file")
URL_COLUMNS = ("image_url", "url")
PICTURE_TYPES = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp"}


class CatalogueError(Exception):
    """The list itself can't be used."""


@dataclass
class Item:
    id: str
    path: Path | None = None
    url: str = ""
    problem: str = ""  # why it can't be compared


def read(source: Path) -> list[Item]:
    items = _folder(source) if source.is_dir() else _csv(source)
    if not items:
        raise CatalogueError(f"{source} has nothing to compare")
    return items


def _folder(folder: Path) -> list[Item]:
    files = sorted(p for p in folder.rglob("*") if p.suffix.lower() in PICTURE_TYPES)
    return [Item(p.relative_to(folder).as_posix(), p) for p in files]


def _csv(source: Path) -> list[Item]:
    try:
        text = source.read_text("utf-8-sig")  # Excel puts a mark at the start; this drops it
    except UnicodeDecodeError as e:
        raise CatalogueError(f"{source} is not saved as UTF-8 text") from e
    reader = csv.DictReader(text.splitlines(keepends=True))
    columns = {c.strip().lower(): c for c in reader.fieldnames or []}

    def pick(names):
        return [columns[n] for n in names if n in columns]

    ids, files, urls = pick(ID_COLUMNS), pick(FILE_COLUMNS), pick(URL_COLUMNS)
    if not ids or not (files or urls):
        raise CatalogueError(
            f"{source} needs a column for the id ({', '.join(ID_COLUMNS)}) and one for the picture "
            f"({', '.join(FILE_COLUMNS + URL_COLUMNS)}). It has: {', '.join(columns) or 'none'}"
        )

    def value(row, names):
        return next((row[n].strip() for n in names if (row.get(n) or "").strip()), "")

    items: list[Item] = []
    seen: set[str] = set()
    for row in reader:
        item = Item(value(row, ids), url=value(row, urls))
        if name := value(row, files):
            tries = [source.parent / name, Path(name)]
            item.path = next((p for p in tries if p.is_file()), None)
        if not item.id:
            item.id, item.problem = f"line {reader.line_num}", "has no id"
        elif item.id in seen:
            item.problem = f"this id is in the list twice (line {reader.line_num})"
        elif item.path is None and not item.url:
            item.problem = "the picture file isn't there" if name else "has no picture"
        seen.add(item.id)
        items.append(item)
    return items
