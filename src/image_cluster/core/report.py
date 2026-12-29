"""The results as two files: one for programs (JSON) and one for people (a page with pictures)."""

import base64
import html
import io
import json
from pathlib import Path

from ..backends.base import PictureError, open_picture
from .groups import Group
from .pipeline import Comparison

SHOWN_GROUPS, SHOWN_MEMBERS = 50, 12

PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Pictures that look alike</title>
<style>
body {{ font: 16px/1.5 system-ui, sans-serif; color: #1f2328; background: #fff; margin: 2rem auto;
  max-width: 64rem; padding: 0 1rem; }}
section {{ border-top: 1px solid #d0d7de; padding: 1rem 0; }}
h1 {{ font-size: 1.5rem; }} h2 {{ font-size: 1.1rem; margin: 0 0 .5rem; }}
p {{ color: #57606a; }}
.row {{ display: flex; flex-wrap: wrap; gap: .75rem; }}
figure {{ margin: 0; width: 9rem; }}
img {{ width: 9rem; height: 9rem; object-fit: contain; background: #f6f8fa; }}
figcaption {{ font-size: .85rem; overflow-wrap: anywhere; }}
</style>
</head>
<body>
<h1>Pictures that look alike</h1>
<p>{summary}</p>
{groups}
{left_out}
</body>
</html>
"""


def save_json(
    result: Comparison, groups: list[Group], threshold: float, model: str, output: Path
) -> Path:
    data = {
        "model": model,
        "threshold": threshold,
        "compared": len(result.items),
        "total_clusters": len(groups),
        "total_items_in_clusters": sum(len(g.members) for g in groups),
        "clusters": [
            {
                "id": n,
                "size": len(g.members),
                "representative": result.items[g.members[0]].id,
                "weakest_link": round(g.weakest_link, 4),
                "members": [result.items[m].id for m in g.members],
            }
            for n, g in enumerate(groups, 1)
        ],
        "not_compared": [{"id": i.id, "reason": i.problem} for i in result.left_out],
    }
    place = output / "clusters.json"
    place.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return place


def thumbnail(path: Path, size: int = 200) -> bytes:
    picture = open_picture(path)
    picture.thumbnail((size, size))
    file = io.BytesIO()
    picture.save(file, format="JPEG", quality=80)
    return file.getvalue()


def _figure(result: Comparison, member: int) -> str:
    item = result.items[member]
    name = html.escape(item.id)
    try:
        data = base64.b64encode(thumbnail(item.path)).decode("ascii")
    except PictureError:
        return f"<figure><figcaption>{name} (can't be shown)</figcaption></figure>"
    return (
        f'<figure><img src="data:image/jpeg;base64,{data}" alt="{name}">'
        f"<figcaption>{name}</figcaption></figure>"
    )


def save_page(
    result: Comparison, groups: list[Group], threshold: float, model: str, output: Path
) -> Path:
    parts = []
    for n, g in enumerate(groups[:SHOWN_GROUPS], 1):
        pictures = "".join(_figure(result, m) for m in g.members[:SHOWN_MEMBERS])
        more = len(g.members) - SHOWN_MEMBERS
        parts.append(
            f"<section><h2>Group {n}: {len(g.members)} pictures</h2>"
            f"<p>Weakest link {g.weakest_link:.0%} alike</p>"
            f'<div class="row">{pictures}</div>'
            + (f"<p>and {more} more</p>" if more > 0 else "")
            + "</section>"
        )
    if len(groups) > SHOWN_GROUPS:
        parts.append(f"<p>{len(groups) - SHOWN_GROUPS} more groups are in clusters.json.</p>")
    missed = ""
    if result.left_out:
        lines = "".join(
            f"<li>{html.escape(i.id)}: {html.escape(i.problem)}</li>" for i in result.left_out[:200]
        )
        missed = f"<section><h2>Not compared: {len(result.left_out)}</h2><ul>{lines}</ul></section>"
    grouped = sum(len(g.members) for g in groups)
    summary = (
        f"{len(result.items)} pictures compared with {html.escape(model)}. {len(groups)} groups "
        f"with {grouped} pictures are at least {threshold:.0%} alike. Alike is not the same as "
        "copied: please look before acting on it."
    )
    place = output / "report.html"
    place.write_text(
        PAGE.format(summary=summary, groups="\n".join(parts), left_out=missed), encoding="utf-8"
    )
    return place
