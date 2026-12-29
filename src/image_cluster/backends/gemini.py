"""Google's Gemini embedding model, with a free key. The pictures are sent to Google."""

import json
import os
import urllib.error
import urllib.request

from .base import ModelError
from .remote import BusyError, RemoteBackend

MODEL = "gemini-embedding-2"
URL = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:embedContent"


class GeminiBackend(RemoteBackend):
    def __init__(self, name: str = "gemini", sleep=None, **_):
        super().__init__(**({"sleep": sleep} if sleep else {}))
        self.name = MODEL
        self.key = os.environ.get("GOOGLE_API_KEY", "")
        if not self.key:
            raise ModelError("set GOOGLE_API_KEY first (free at aistudio.google.com)")

    def _ask(self, jpeg: str) -> list[float]:
        part = {"inline_data": {"mime_type": "image/jpeg", "data": jpeg}}
        body = {"content": {"parts": [part]}, "output_dimensionality": 1536}
        request = urllib.request.Request(
            URL,
            json.dumps(body).encode("utf-8"),
            {"Content-Type": "application/json", "x-goog-api-key": self.key},
        )
        try:
            with urllib.request.urlopen(request, timeout=60) as reply:
                return json.load(reply)["embedding"]["values"]
        except urllib.error.HTTPError as e:
            if e.code == 429 or e.code >= 500:
                raise BusyError(f"error {e.code}") from e
            try:
                why = json.loads(e.read())["error"]["message"]
            except (ValueError, KeyError, TypeError):
                why = "no reason given"
            raise ModelError(f"Google refused: error {e.code}, {why[:300]}") from e
        except (KeyError, TypeError, ValueError) as e:
            raise ModelError("Google's answer had no fingerprint in it") from e
        except OSError as e:
            raise BusyError(f"no connection ({e})") from e
