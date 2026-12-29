import http.server
import io
import threading

import pytest
from conftest import RED
from PIL import Image, ImageDraw

from image_cluster.backends import PictureError
from image_cluster.backends.base import open_picture, trim
from image_cluster.core.catalogue import Item
from image_cluster.core.downloader import Downloader


def test_transparent_means_white(paint):
    path = paint("t.png", (0, 0, 0, 0), mode="RGBA")
    assert open_picture(path).getpixel((3, 3)) == (255, 255, 255)


def test_a_turned_phone_photo_is_upright(tmp_path):
    photo, note = Image.new("RGB", (40, 20), RED), Image.Exif()
    note[0x0112] = 6  # "turn me by 90 degrees"
    photo.save(tmp_path / "p.jpg", exif=note)
    assert open_picture(tmp_path / "p.jpg").size == (20, 40)


def test_a_broken_file(tmp_path):
    whole = io.BytesIO()
    Image.effect_noise((200, 200), 90).convert("RGB").save(whole, "JPEG")
    (tmp_path / "half.jpg").write_bytes(whole.getvalue()[:3000])
    with pytest.raises(PictureError):
        open_picture(tmp_path / "half.jpg")


def with_margin(margin, paper="white"):
    picture = Image.new("RGB", (100 + 2 * margin, 100 + 2 * margin), paper)
    ImageDraw.Draw(picture).rectangle((margin, margin, margin + 99, margin + 99), fill=RED)
    return picture


def test_a_margin_is_cut_off():
    assert trim(with_margin(20)).size == (100, 100)


@pytest.mark.parametrize(
    "picture",
    [
        Image.new("RGB", (50, 50), "white"),  # nothing in it
        with_margin(400),  # almost nothing in it
        Image.linear_gradient("L").convert("RGB"),  # no margin
    ],
)
def test_other_pictures_are_left_alone(picture):
    assert trim(picture).size == picture.size


class Site(http.server.BaseHTTPRequestHandler):
    asked: list = []

    def do_GET(self):  # noqa: N802
        self.asked.append(self.path)
        if self.path == "/missing.jpg":
            return self.send_error(404)
        body = io.BytesIO(b"<html>Please log in</html>")
        if self.path.startswith("/picture"):
            body = io.BytesIO()
            Image.new("RGB", (30, 30), RED).save(body, "JPEG")
        self.send_response(200)
        self.end_headers()
        self.wfile.write(body.getvalue())

    def log_message(self, *_):
        pass


@pytest.fixture
def site():
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Site)
    Site.asked = []
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


class TestDownloads:
    def fetch(self, tmp_path, url, id="a"):
        item = Item(id, url=url)
        Downloader(tmp_path / "got", timeout=5).fetch_all([item])
        return item

    def test_fetched_once(self, tmp_path, site):
        first, second = (self.fetch(tmp_path, f"{site}/picture.jpg") for _ in range(2))
        assert open_picture(first.path).size == (30, 30)
        assert second.path == first.path
        assert Site.asked == ["/picture.jpg"]

    def test_a_new_address_is_a_new_picture(self, tmp_path, site):
        """The copy was stored under the product's id, so a new picture was never fetched."""
        self.fetch(tmp_path, f"{site}/picture.jpg")
        self.fetch(tmp_path, f"{site}/picture-2.jpg")
        assert Site.asked == ["/picture.jpg", "/picture-2.jpg"]

    def test_an_id_with_a_slash(self, tmp_path, site):
        assert self.fetch(tmp_path, f"{site}/picture.jpg", id="A/../../1").path.is_file()

    @pytest.mark.parametrize(
        ("page", "why"), [("missing.jpg", "404"), ("login.jpg", "gave no picture")]
    )
    def test_what_is_no_picture_is_not_kept(self, tmp_path, site, page, why):
        item = self.fetch(tmp_path, f"{site}/{page}")
        assert item.path is None
        assert why in item.problem
        assert not list((tmp_path / "got").glob("*"))

    def test_files_of_this_computer_are_not_fetched(self, tmp_path, paint):
        item = self.fetch(tmp_path, paint("private.png", RED).as_uri())
        assert item.path is None
        assert "only http" in item.problem
