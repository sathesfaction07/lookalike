import numpy as np
import pytest

from image_cluster.core.groups import find_links, make_groups, strongest


def rows(*angles):
    a = np.radians(angles)
    return np.stack([np.cos(a), np.sin(a)], axis=1).astype(np.float32)


def members(groups):
    return [g.members for g in groups]


def test_alike_is_passed_on_and_the_weakest_link_is_named():
    links = find_links(rows(0, 20, 40, 90), 0.9)
    groups = make_groups(4, links, 0.9)
    assert members(groups) == [[0, 1, 2]]  # 0 and 40 degrees alone would be too different
    assert groups[0].weakest_link == pytest.approx(np.cos(np.radians(20)), abs=1e-4)


def test_a_stricter_threshold_takes_groups_apart():
    links = find_links(rows(0, 5, 25), 0.9)
    assert members(make_groups(3, links, 0.9)) == [[0, 1, 2]]
    assert members(make_groups(3, links, 0.99)) == [[0, 1]]


def test_equal_rows_are_alike_at_threshold_one():
    same = rows(33, 33)
    assert members(make_groups(2, find_links(same, 1.0), 1.0)) == [[0, 1]]


@pytest.mark.parametrize("n", [0, 1])
def test_too_few_to_compare(n):
    assert find_links(rows(*range(n)), 0.5) == []


def test_more_than_ten_lookalikes_lose_no_link():
    """Only the ten closest used to be looked at, so a bridge to another group could be missed."""
    # twelve copies at 0 degrees, one more at 24: only a picture at 12 joins them
    angles = [0.0] * 12 + [12, 24]
    groups = make_groups(14, find_links(rows(*angles), 0.97), 0.97)
    assert members(groups) == [list(range(14))]


def test_across_blocks():
    angles = [n * 3 for n in range(40)]
    small = make_groups(40, find_links(rows(*angles), 0.998, block=7), 0.998)
    assert members(small) == [list(range(40))]


def test_the_strongest_links_give_the_same_groups_at_every_threshold():
    random = np.random.default_rng(4)
    points = random.normal(size=(60, 3)).astype(np.float32)
    points /= np.linalg.norm(points, axis=1, keepdims=True)
    everything = points @ points.T
    links = [(i, j, float(everything[i, j])) for i in range(60) for j in range(i + 1, 60)]
    few = strongest(60, links)
    assert len(few) == 59
    for threshold in (0.5, 0.8, 0.9, 0.95, 0.99):
        assert members(make_groups(60, few, threshold)) == members(
            make_groups(60, links, threshold)
        )
