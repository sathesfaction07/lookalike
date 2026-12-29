"""Fetches pictures from web addresses, once each."""

import hashlib
import os
import tempfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ..backends.base import PictureError, open_picture
from .catalogue import Item

MAX_BYTES = 25_000_000


class Downloader:
    def __init__(self, folder: Path, workers: int = 8, timeout: float = 20):
        self.folder, self.workers, self.timeout = folder, workers, timeout

    def fetch_all(self, items: list[Item], progress=lambda done, total: None) -> None:
        """Give every item with an address its file, or say what is wrong with it."""
        wanted = [i for i in items if i.path is None and i.url and not i.problem]
        with ThreadPoolExecutor(self.workers) as pool:
            for done, _ in enumerate(pool.map(self._fetch, wanted), 1):
                progress(done, len(wanted))

    def _fetch(self, item: Item) -> None:
        # Named after the address: a new address for the same product is a new picture.
        place = self.folder / hashlib.sha256(item.url.encode("utf-8")).hexdigest()
        try:
            if not place.exists():
                self._download(item.url, place)
            item.path = place
        except PictureError as e:
            item.problem = f"the address gave no picture: {e}"
        except (OSError, ValueError) as e:
            item.problem = f"could not be downloaded ({e})"

    def _download(self, url: str, place: Path) -> None:
        if not url.lower().startswith(("http://", "https://")):
            raise ValueError("only http and https addresses are allowed")
        request = urllib.request.Request(url, headers={"User-Agent": "lookalike"})
        with urllib.request.urlopen(request, timeout=self.timeout) as reply:
            data = reply.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            raise ValueError("larger than 25 MB")
        self.folder.mkdir(parents=True, exist_ok=True)
        # Written elsewhere first and moved when it is whole and really a picture.
        number, name = tempfile.mkstemp(dir=self.folder, suffix=".part")
        try:
            with os.fdopen(number, "wb") as f:
                f.write(data)
            open_picture(Path(name))
            os.replace(name, place)
        except BaseException:
            os.unlink(name)
            raise
