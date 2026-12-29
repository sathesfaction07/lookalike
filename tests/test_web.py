import threading
import time
from pathlib import Path

import pytest
from conftest import ALMOST_RED, GREEN, ORANGE, RED
from fastapi.testclient import TestClient

from image_cluster.backends import ModelError
from image_cluster.web import app as web


@pytest.fixture
def client(model):
    return TestClient(web.create_app(lambda: model, hosts=["testserver"]))


def add(client, *files, **options):
    form = [("pictures", (name, Path(path).read_bytes())) for name, path in files]
    return client.post("/api/jobs", files=form, **options)


def finish(client, *files):
    job = add(client, *files).json()["job"]
    for _ in range(200):
        state = client.get(f"/api/jobs/{job}").json()
        if state["state"] in ("done", "failed"):
            return job, state
        time.sleep(0.02)
    raise AssertionError("never finished")


def groups(client, job, threshold):
    found = client.get(f"/api/jobs/{job}/groups", params={"threshold": threshold}).json()
    return [[m["name"] for m in g["members"]] for g in found["groups"]]


def test_the_page(client):
    assert "Finds pictures" in client.get("/").text
    assert "https://" not in client.get("/").text  # it works without the internet


def test_the_slider_works_in_both_directions(client, paint):
    """Looser than the start used to change nothing, and without groups it was an error."""
    job, _ = finish(client, ("a", paint("a.png", RED)), ("b", paint("b.png", ALMOST_RED)),
                    ("o", paint("o.png", ORANGE)), ("g", paint("g.png", GREEN)))  # fmt: skip
    assert groups(client, job, 1.0) == []
    assert groups(client, job, 0.999) == [["a", "b"]]
    assert groups(client, job, 0.9) == [["a", "b", "o"]]
    assert groups(client, job, 0.999) == [["a", "b"]]


def test_two_files_with_one_name(client, paint):
    job, _ = finish(client, ("front.jpg", paint("1.png", RED)), ("front.jpg", paint("2.png", RED)))
    assert groups(client, job, 0.99) == [["front.jpg", "front.jpg (2)"]]


def test_a_file_name_can_not_leave_the_folder(client, paint):
    """'../../name.png' used to be written wherever it pointed."""
    red = paint("a.png", RED)
    job, _ = finish(client, ("../../../escaped.png", red), ("C:\\escaped.png", red))
    home = Path(client.app.state.folder.name)
    assert sorted(p.name for p in (home / job).iterdir()) == ["0", "1"]
    assert not list(home.parent.glob("escaped.png"))


def test_pictures(client, paint):
    job, _ = finish(client, ("a", paint("a.png", RED)))
    reply = client.get(f"/api/jobs/{job}/pictures/0")
    assert reply.headers["content-type"] == "image/jpeg"
    assert client.get(f"/api/jobs/{job}/pictures/1").status_code == 404
    assert client.get(f"/api/jobs/{job}/pictures/-1").status_code == 404


def test_the_page_answers_while_it_works(paint, model):
    """The work used to block the whole server, so progress was never shown."""
    go = threading.Event()

    def slow():
        go.wait(10)
        return model

    client = TestClient(web.create_app(slow, hosts=["testserver"]))
    job = add(client, ("a", paint("a.png", RED))).json()["job"]
    try:
        assert client.get(f"/api/jobs/{job}").json()["state"] in ("waiting", "working")
        assert client.get(f"/api/jobs/{job}/groups").status_code == 409
    finally:
        go.set()


@pytest.mark.parametrize(
    ("error", "text"), [(ModelError("no key"), "no key"), (RuntimeError("x"), "RuntimeError: x")]
)
def test_errors_are_shown(paint, error, text):
    def broken():
        raise error

    client = TestClient(web.create_app(broken, hosts=["testserver"]))
    _, state = finish(client, ("a", paint("a.png", RED)))
    assert (state["state"], state["error"]) == ("failed", text)


def test_only_from_this_computer(client, paint):
    red = ("a", paint("a.png", RED))
    assert add(client, red, headers={"origin": "https://evil.test"}).status_code == 403
    assert add(client, red, headers={"origin": "http://testserver"}).status_code == 200
    assert client.get("/", headers={"host": "evil.test"}).status_code == 400


def test_limits(client, paint, monkeypatch):
    red = paint("a.png", RED)
    monkeypatch.setattr(web, "MAX_FILES", 1)
    assert add(client, ("a", red), ("b", red)).status_code == 413
    monkeypatch.setattr(web, "MAX_BYTES", 10)
    job, _ = finish(client, ("a", red))
    found = client.get(f"/api/jobs/{job}/groups").json()
    assert found["left_out"] == [{"name": "a", "reason": "larger than 25 MB"}]
    assert client.get(f"/api/jobs/{job}/groups?threshold=0.1").status_code == 422


def test_old_pictures_are_deleted(client, paint):
    red = paint("a.png", RED)
    jobs = [finish(client, ("a", red))[0] for _ in range(web.MAX_JOBS + 1)]
    assert client.get(f"/api/jobs/{jobs[0]}").status_code == 404
    assert not list((Path(client.app.state.folder.name) / jobs[0]).iterdir())
