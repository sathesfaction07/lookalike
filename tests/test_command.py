import json
import os
import subprocess
import sys

import numpy as np
import pytest
from click.testing import CliRunner
from conftest import ALMOST_RED, GREEN, RED
from PIL import Image, ImageDraw

from image_cluster import cli, measure
from image_cluster.core import report


@pytest.fixture
def run(monkeypatch, model, tmp_path):
    monkeypatch.setattr(cli, "get_embedding_backend", lambda *a, **k: model)

    def run(*args):
        out = tmp_path / "out"
        done = CliRunner().invoke(cli.main, [*map(str, args), "--output", str(out)])
        return done, out

    return run


def test_results(run, sheet, paint):
    rows = [["a<b>", paint("a.png", RED)], ["b", paint("b.png", ALMOST_RED)],
            ["c", paint("c.png", GREEN)], ["d", "gone.png"]]  # fmt: skip
    done, out = run(sheet(rows), "--threshold", "0.999")
    assert done.exit_code == 1  # one picture wasn't compared
    assert "1 group with 2 pictures" in done.output
    assert "d: the picture file isn't there" in done.output
    data = json.loads((out / "clusters.json").read_text("utf-8"))
    assert data["clusters"][0]["members"] == ["a<b>", "b"]
    assert data["not_compared"] == [{"id": "d", "reason": "the picture file isn't there"}]
    page = (out / "report.html").read_text("utf-8")
    assert page.count("data:image/jpeg") == 2  # pictures from local files were missing here
    assert "a&lt;b&gt;" in page
    assert "a<b>" not in page


def test_nothing_alike(run, sheet, paint):
    done, out = run(sheet([["a", paint("a.png", RED)], ["c", paint("c.png", GREEN)]]))
    assert done.exit_code == 0
    assert "0 groups" in done.output
    assert (out / "report.html").exists()  # it used to leave an older report lying there


def test_long_results_are_shortened(run, paint, tmp_path, monkeypatch):
    for n in range(14):
        paint(f"many/red{n:02}.png", (200, 10, 10 + n % 2))
    paint("many/x1.png", GREEN)
    paint("many/x2.png", (11, 200, 10))
    monkeypatch.setattr(report, "SHOWN_GROUPS", 1)
    done, out = run(tmp_path / "many", "--threshold", "0.999")
    page = (out / "report.html").read_text("utf-8")
    assert "and 9 more" in done.output
    assert "and 2 more" in page
    assert "1 more groups are in clusters.json" in page


def test_an_unusable_list(run, sheet):
    done, _ = run(sheet([["a"]], columns=("name",)))
    assert done.exit_code == 2
    assert "needs a column" in done.output


def test_output_into_a_file_on_windows(sheet, paint, tmp_path):
    """The progress bar's symbols used to end the whole run with an error."""
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); from conftest import ColourModel\n"
        "from image_cluster import cli; cli.get_embedding_backend = lambda *a, **k: ColourModel()\n"
        "cli.main(sys.argv[2:])"
    )
    file = sheet([["a", paint("a.png", RED)], ["b", paint("b.png", ALMOST_RED)]])
    done = subprocess.run(
        [sys.executable, "-c", code, os.path.dirname(__file__), file, "--output", tmp_path / "o"],
        env=os.environ | {"PYTHONIOENCODING": "cp1252"},
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stderr
    assert "2 pictures compared" in done.stdout


class TestMeasure:
    def test_choosing_and_scoring(self):
        own = np.array([[0.99, 0.80], [0.97, 0.90]])
        others = np.array([0.5, 0.844])
        assert measure.choose(own, others) == 0.85
        assert measure.score(own, others, 0.85) == (0.75, 0.0)
        assert measure.score(own, others, 0.80) == (1.0, 0.5)

    def test_the_command(self, monkeypatch, model, tmp_path):
        folder = tmp_path / "different"
        folder.mkdir()
        for n in range(6):
            picture = Image.new("RGB", (60, 60), (40 * n, 250 - 40 * n, 90))
            ImageDraw.Draw(picture).line((0, 0, 60, 60), fill="black", width=3)
            picture.save(folder / f"{n}.png")
        monkeypatch.setattr(measure, "get_embedding_backend", lambda *a: model)
        done = CliRunner().invoke(measure.main, [str(folder)])
        assert done.exit_code == 0, done.output
        assert "chosen on 3 pictures" in done.output
        assert "On the other 3" in done.output

    def test_too_few(self, monkeypatch, model, paint, tmp_path):
        monkeypatch.setattr(measure, "get_embedding_backend", lambda *a: model)
        paint("few/a.png", RED)
        done = CliRunner().invoke(measure.main, [str(tmp_path / "few")])
        assert done.exit_code == 2
