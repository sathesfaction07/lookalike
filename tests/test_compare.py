import numpy as np
import pytest
from conftest import ALMOST_RED, GREEN, ORANGE, RED

from image_cluster.core.catalogue import CatalogueError, read
from image_cluster.core.pipeline import compare
from image_cluster.core.store import Store


def run(source, model, store=None, threshold=0.999, **options):
    items = read(source)
    return compare(items, model, store or Store(None, model.name), threshold, **options)


def names(result, threshold=0.999):
    return [[result.items[m].id for m in g.members] for g in result.groups(threshold)]


class TestCompare:
    def test_finds_the_pair(self, sheet, paint, model):
        file = sheet([["a", paint("a.png", RED)], ["b", paint("b.png", ALMOST_RED)],
                      ["c", paint("c.png", GREEN)]])  # fmt: skip
        assert names(run(file, model)) == [["a", "b"]]

    def test_after_a_crash_nothing_is_forgotten(self, sheet, paint, model, tmp_path):
        """What was marked as done was saved more often than the fingerprints were."""
        a, b, c, d = (
            paint(f"{n}.png", colour)
            for n, colour in zip("abcd", (RED, GREEN, (0, 0, 99), ALMOST_RED), strict=True)
        )
        file = sheet([["a", a], ["b", b], ["c", c], ["d", d]])
        store = tmp_path / "s.sqlite"
        model.stop_after = 2
        with pytest.raises(KeyboardInterrupt):
            run(file, model, Store(store, model.name))
        model.stop_after = None
        result = run(file, model, Store(store, model.name))
        assert names(result) == [["a", "d"]]
        assert result.new_fingerprints == 2  # a and b were kept

    def test_another_threshold_on_a_second_run(self, sheet, paint, model):
        """The groups of the first run used to come back, whatever threshold was asked for."""
        file = sheet([["a", paint("a.png", RED)], ["b", paint("b.png", ALMOST_RED)],
                      ["o", paint("o.png", ORANGE)]])  # fmt: skip
        store = Store(None, model.name)
        assert names(run(file, model, store, 0.9), 0.9) == [["a", "b", "o"]]
        assert names(run(file, model, store, 0.999)) == [["a", "b"]]
        assert names(run(file, model, store, 0.9), 0.9) == [["a", "b", "o"]]
        assert model.seen == 3

    def test_a_changed_picture_is_looked_at_again(self, sheet, paint, model):
        file = sheet([["a", paint("a.png", RED)], ["b", paint("b.png", ALMOST_RED)]])
        store = Store(None, model.name)
        assert names(run(file, model, store)) == [["a", "b"]]
        paint("b.png", GREEN)
        assert names(run(file, model, store)) == []

    def test_the_same_file_twice_is_looked_at_once(self, sheet, paint, model):
        red = paint("a.png", RED)
        assert names(run(sheet([["a", red], ["b", red]]), model)) == [["a", "b"]]
        assert model.seen == 1

    def test_a_bad_picture_is_named_and_the_others_keep_their_ids(
        self, sheet, paint, model, tmp_path
    ):
        (tmp_path / "bad.png").write_text("not a picture")
        file = sheet([["a", paint("a.png", RED)], ["bad", tmp_path / "bad.png"],
                      ["b", paint("b.png", ALMOST_RED)]])  # fmt: skip
        result = run(file, model)
        assert names(result) == [["a", "b"]]
        assert [(i.id, i.problem) for i in result.left_out] == [
            ("bad", "can't be opened as a picture (UnidentifiedImageError)")
        ]

    def test_the_limit(self, sheet, paint, model):
        file = sheet([[n, paint(f"{n}.png", (n * 9, 9, 9))] for n in range(5)])
        store = Store(None, model.name)
        first = run(file, model, store, limit=3)
        assert (len(first.items), len(first.left_out), model.seen) == (3, 2, 3)
        assert "stops at 3" in first.left_out[0].problem
        assert len(run(file, model, store, limit=3).items) == 5  # the next run does the rest

    def test_fingerprints_of_two_models_are_kept_apart(self, tmp_path):
        one, two = Store(tmp_path / "s", "one"), Store(tmp_path / "s", "two")
        one.add(["x"], np.ones((1, 4), np.float32))
        assert one.known() == {"x"}
        assert two.known() == set()


class TestReading:
    def test_a_file_saved_by_excel(self, sheet, paint):
        """Its invisible first mark made the id column unknown, and nothing was compared."""
        file = sheet([["a", paint("a.png", RED)]], encoding="utf-8-sig")
        assert [i.id for i in read(file)] == ["a"]

    def test_other_column_names(self, sheet):
        item = read(sheet([["7", "https://x.test/7.jpg"]], columns=("SKU", " URL ")))[0]
        assert (item.id, item.url) == ("7", "https://x.test/7.jpg")

    def test_what_is_missing_is_said(self, sheet, paint):
        red = paint("a.png", RED)
        items = read(sheet([["a", red], ["", red], ["a", red], ["c", "gone.png"], ["d", ""]]))
        assert [i.problem for i in items] == [
            "",
            "has no id",
            "this id is in the list twice (line 4)",
            "the picture file isn't there",
            "has no picture",
        ]

    def test_paths_count_from_the_list(self, sheet, paint, monkeypatch):
        paint("pictures/a.png", RED)
        monkeypatch.chdir("/")
        assert read(sheet([["a", "pictures/a.png"]]))[0].path.name == "a.png"

    def test_a_folder(self, paint, tmp_path):
        paint("one/front.jpg", RED)
        paint("two/front.jpg", GREEN)
        (tmp_path / "notes.txt").write_text("x")
        assert [i.id for i in read(tmp_path)] == ["one/front.jpg", "two/front.jpg"]

    def test_unusable_lists(self, sheet, tmp_path):
        with pytest.raises(CatalogueError, match="needs a column for the id"):
            read(sheet([["x", "y"]], columns=("name", "picture")))
        with pytest.raises(CatalogueError, match="nothing to compare"):
            read(sheet([]))
        with pytest.raises(CatalogueError, match="UTF-8"):
            read(sheet([["é", "x"]], encoding="cp1252"))
