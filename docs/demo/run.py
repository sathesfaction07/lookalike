"""What the demo in the README shows: finding the same product picture after small changes.

Everything is the real program with its usual model. The pictures are drawn by examples/draw.py.
From the repository: python docs/demo/run.py > docs/demo/run.json
"""

import json
from pathlib import Path

from image_cluster.backends import get_embedding_backend
from image_cluster.core.catalogue import read
from image_cluster.core.pipeline import compare
from image_cluster.core.store import Store, content_key

SHOP = Path(__file__).resolve().parents[2] / "examples" / "shop"

if __name__ == "__main__":
    items = read(SHOP)  # by file name
    model = get_embedding_backend("resnet50")
    result = compare(items, model, Store(None, model.name), threshold=0.5)
    names = [i.id.removesuffix(".png") for i in result.items]

    out = {
        "model": model.name,
        "exact_copies": len(items) - len({content_key(i.path) for i in items}),
        "groups": {
            str(t): [
                {"members": [names[m] for m in g.members], "weakest_link": round(g.weakest_link, 3)}
                for g in result.groups(t)
            ]
            for t in (0.7, 0.8, 0.91, 0.97, 0.98, 0.99)
        },
        "links": {f"{names[a]} / {names[b]}": round(s, 3) for a, b, s in result.links},
    }
    print(json.dumps(out, indent=1))
