"""A page on your own computer: add pictures, see the groups, move the slider.

Run it with: lookalike-web. It listens to this computer only and keeps nothing after it is closed.
"""

import argparse
import secrets
import tempfile
import threading
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from importlib.resources import files
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, Response
from starlette.middleware.trustedhost import TrustedHostMiddleware

from ..backends import EmbeddingBackend, ModelError, PictureError, get_embedding_backend
from ..core.catalogue import Item
from ..core.pipeline import Comparison, compare
from ..core.report import thumbnail
from ..core.store import Store

LOOSEST = 0.5  # links down to here are worked out once; the slider then only sorts them
MAX_FILES, MAX_BYTES, MAX_JOBS = 500, 25_000_000, 5
HERE = ["localhost", "127.0.0.1", "[::1]"]


@dataclass
class Job:
    items: list[Item]
    state: str = "waiting"  # waiting, working, done or failed
    done: int = 0
    error: str = ""
    result: Comparison | None = field(default=None, repr=False)


def create_app(make_model: Callable[[], EmbeddingBackend], hosts: list[str] = HERE) -> FastAPI:
    app = FastAPI(title="Lookalike")
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=hosts)
    folder = tempfile.TemporaryDirectory(prefix="lookalike_", ignore_cleanup_errors=True)
    jobs: OrderedDict[str, Job] = OrderedDict()
    worker = ThreadPoolExecutor(1)  # one at a time, and the page stays usable meanwhile
    lock = threading.Lock()
    loaded: list[EmbeddingBackend] = []
    app.state.folder = folder  # deleted together with the app

    def work(job: Job) -> None:
        job.state = "working"

        def progress(_what: str, done: int, _total: int) -> None:
            job.done = done

        try:
            if not loaded:
                loaded.append(make_model())
            store = Store(Path(folder.name) / "fingerprints.sqlite", loaded[0].name)
            try:
                job.result = compare(job.items, loaded[0], store, LOOSEST, progress=progress)
            finally:
                store.close()
            job.state = "done"
        except ModelError as e:
            job.state, job.error = "failed", str(e)
        except Exception as e:  # shown on the page instead of a bar that never ends
            job.state, job.error = "failed", f"{type(e).__name__}: {e}"

    def find(job_id: str) -> Job:
        if job_id not in jobs:
            raise HTTPException(404, "These pictures are gone. Please add them again.")
        return jobs[job_id]

    @app.get("/", response_class=HTMLResponse)
    def page():
        return (files("image_cluster.web") / "page.html").read_text("utf-8")

    @app.post("/api/jobs")
    def add(request: Request, pictures: Annotated[list[UploadFile], File()]):
        origin = request.headers.get("origin")
        if origin and origin.split("://")[-1] != request.headers.get("host"):
            raise HTTPException(403, "Another website can't add pictures here.")
        if len(pictures) > MAX_FILES:
            raise HTTPException(413, f"At most {MAX_FILES} pictures. For more, use the command.")
        job_id = secrets.token_hex(8)
        place = Path(folder.name) / job_id
        place.mkdir()
        items = []
        for n, upload in enumerate(pictures):
            # The sender's file name is only shown, never used as a path.
            item = Item(id=(upload.filename or f"picture {n + 1}")[-200:], path=place / str(n))
            data = upload.file.read(MAX_BYTES + 1)
            if len(data) > MAX_BYTES:
                item.problem = "larger than 25 MB"
            else:
                item.path.write_bytes(data)
            items.append(item)
        number: dict[str, int] = {}
        for item in items:  # two folders can both have a front.jpg
            number[item.id] = number.get(item.id, 0) + 1
            if number[item.id] > 1:
                item.id = f"{item.id} ({number[item.id]})"
        job = Job(items)
        with lock:
            jobs[job_id] = job
            while len(jobs) > MAX_JOBS:
                old_id, old = jobs.popitem(last=False)
                for item in old.items:
                    item.path.unlink(missing_ok=True)
        worker.submit(work, job)
        return {"job": job_id}

    @app.get("/api/jobs/{job_id}")
    def state(job_id: str):
        job = find(job_id)
        return {"state": job.state, "done": job.done, "total": len(job.items), "error": job.error}

    @app.get("/api/jobs/{job_id}/groups")
    def groups(job_id: str, threshold: float = 0.91):
        result = find(job_id).result
        if result is None:
            raise HTTPException(409, "Not finished yet.")
        if not LOOSEST <= threshold <= 1:
            raise HTTPException(422, f"The threshold goes from {LOOSEST} to 1.")
        return {
            "compared": len(result.items),
            "groups": [
                {
                    "weakest_link": round(g.weakest_link, 3),
                    "members": [{"n": m, "name": result.items[m].id} for m in g.members],
                }
                for g in result.groups(threshold)
            ],
            "left_out": [{"name": i.id, "reason": i.problem} for i in result.left_out],
        }

    @app.get("/api/jobs/{job_id}/pictures/{number}")
    def picture(job_id: str, number: int):
        result = find(job_id).result
        if result is None or not 0 <= number < len(result.items):
            raise HTTPException(404, "No such picture.")
        try:
            return Response(thumbnail(result.items[number].path, 260), media_type="image/jpeg")
        except PictureError as e:
            raise HTTPException(404, str(e)) from e

    return app


def main() -> None:
    import uvicorn

    from ..backends import BACKENDS

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default="resnet50", choices=list(BACKENDS))
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    app = create_app(lambda: get_embedding_backend(args.model))
    print(f"Open http://localhost:{args.port} (stop with Ctrl+C)", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
