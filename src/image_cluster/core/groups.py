"""From "these two look alike" to groups."""

from dataclasses import dataclass

import faiss
import numpy as np

Link = tuple[int, int, float]


@dataclass
class Group:
    members: list[int]
    weakest_link: float  # the group would fall apart if we asked for more than this


class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> bool:
        """Join two groups. False if they were one already."""
        a, b = self.find(a), self.find(b)
        self.parent[max(a, b)] = min(a, b)
        return a != b


def strongest(n: int, links: list[Link]) -> list[Link]:
    """The fewest links that give the same groups at every threshold: at most n - 1.

    Taken from the most alike down, a link only matters if it joins two groups. (This is Kruskal's
    method for a spanning tree.) It keeps the memory small when thousands of pictures are alike.
    """
    joined = UnionFind(n)
    return [
        link for link in sorted(links, key=lambda x: (-x[2], x[0], x[1])) if joined.union(*link[:2])
    ]


def find_links(rows: np.ndarray, threshold: float, block: int = 512) -> list[Link]:
    """Compare every row with every other and return the links at or above the threshold."""
    n = len(rows)
    if n < 2:
        return []
    index = faiss.IndexFlatIP(rows.shape[1])  # exact: it leaves nothing out
    index.add(rows)
    links: list[Link] = []
    for start in range(0, n, block):
        # a hair lower, because equal rows come out as 0.99999994
        ends, scores, others = index.range_search(rows[start : start + block], threshold - 1e-6)
        ones = np.repeat(np.arange(start, start + len(ends) - 1), np.diff(ends).astype(np.int64))
        new = others > ones  # each pair once, and nothing with itself
        links += zip(
            ones[new].tolist(),
            others[new].tolist(),
            np.minimum(scores[new], 1).tolist(),
            strict=True,
        )
        if len(links) > 4 * n + 1_000_000:
            links = strongest(n, links)
    return strongest(n, links)


def make_groups(n: int, links: list[Link], threshold: float) -> list[Group]:
    """Groups of two or more, the largest first. Alike is passed on: A-B and B-C puts A with C."""
    joined, used = UnionFind(n), [x for x in links if x[2] >= threshold - 1e-6]
    for a, b, _ in used:
        joined.union(a, b)
    members: dict[int, list[int]] = {}
    for i in range(n):
        members.setdefault(joined.find(i), []).append(i)
    weakest: dict[int, float] = {}
    for a, _, score in strongest(n, used):
        root = joined.find(a)
        weakest[root] = min(score, weakest.get(root, 1.0))
    groups = [Group(m, weakest[root]) for root, m in members.items() if len(m) > 1]
    return sorted(groups, key=lambda g: (-len(g.members), g.members[0]))
