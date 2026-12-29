"""What the two online services share: small copies of the pictures, waiting, and giving up."""

import base64
import io
import time
from collections.abc import Callable

import numpy as np
from PIL import Image

from .base import EmbeddingBackend, ModelError, unit_rows


class BusyError(Exception):
    """The service asks us to wait."""


class RemoteBackend(EmbeddingBackend):
    is_remote = True
    batch_size = 8
    default_limit = 100
    waits = (5, 20, 60)  # seconds before trying again

    def __init__(self, sleep: Callable[[float], None] = time.sleep):
        self.sleep = sleep

    def _ask(self, jpeg: str) -> list[float]:
        """The fingerprint of one picture. Raises BusyError, or ModelError if waiting won't help."""
        raise NotImplementedError

    def embed(self, pictures: list[Image.Image]) -> np.ndarray:
        return unit_rows(np.array([self._patiently(p) for p in pictures]))

    def _patiently(self, picture: Image.Image) -> list[float]:
        small = picture.copy()
        small.thumbnail((1024, 1024))
        file = io.BytesIO()
        small.save(file, format="JPEG", quality=90)
        jpeg = base64.b64encode(file.getvalue()).decode("ascii")
        for wait in (*self.waits, None):
            try:
                return self._ask(jpeg)
            except BusyError as e:
                if wait is None:
                    raise ModelError(
                        f"{self.name} is busy or its limit is reached: {e}. What is done is kept: "
                        "run the same command again later."
                    ) from e
                self.sleep(wait)
        raise AssertionError("unreachable")
