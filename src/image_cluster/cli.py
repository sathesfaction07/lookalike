import sys
from pathlib import Path

import click

from .backends import BACKENDS, ModelError, get_embedding_backend
from .core.catalogue import CatalogueError, read
from .core.downloader import Downloader
from .core.pipeline import compare, default_store
from .core.report import save_json, save_page
from .core.store import Store

DEFAULT_THRESHOLD = 0.91


def progress(what: str, done: int, total: int) -> None:
    if sys.stderr.isatty():
        click.echo(f"\r{what}: {done} of {total}", nl=done == total, err=True)
    elif done == total or done % 500 == 0:
        click.echo(f"{what}: {done} of {total}", err=True)


@click.command()
@click.argument("source", type=click.Path(exists=True, path_type=Path))
@click.option("--output", default="results", type=click.Path(path_type=Path), show_default=True)
@click.option(
    "--threshold",
    default=DEFAULT_THRESHOLD,
    type=click.FloatRange(0, 1),
    show_default=True,
    help="How alike two pictures must be.",
)
@click.option("--model", default="resnet50", type=click.Choice(list(BACKENDS)), show_default=True)
@click.option("--limit", type=click.IntRange(0), help="New pictures per run. Online models: 100.")
@click.option("--workers", default=8, type=click.IntRange(1, 64), help="Downloads at once.")
@click.option("--aws-region", default="us-east-1", help="Only for titan.")
def main(source, output, threshold, model, limit, workers, aws_region):
    """Find pictures that look alike.

    SOURCE is a folder of pictures, or a CSV file with the columns id and local_path or image_url.
    gemini and titan send the pictures away (to Google, to AWS); the other models work here.
    """
    try:
        items = read(source)
        backend = get_embedding_backend(model, region=aws_region)
        store = Store(default_store(output), backend.name)
        Downloader(store_folder(output), workers).fetch_all(
            items, lambda done, total: progress("Downloading", done, total)
        )
        result = compare(items, backend, store, threshold, limit, progress)
    except (CatalogueError, ModelError) as e:
        click.echo(f"ERROR: {e}", err=True)
        raise SystemExit(2) from e
    groups = result.groups(threshold)
    save_json(result, groups, threshold, backend.name, output)
    page = save_page(result, groups, threshold, backend.name, output)

    click.echo(
        f"{len(result.items)} pictures compared ({result.new_fingerprints} new). "
        f"{len(groups)} {'group' if len(groups) == 1 else 'groups'} "
        f"with {sum(len(g.members) for g in groups)} pictures."
    )
    for g in groups[:10]:
        names = ", ".join(result.items[m].id for m in g.members[:5])
        more = f" and {len(g.members) - 5} more" if len(g.members) > 5 else ""
        click.echo(f"  {g.weakest_link:.0%}  {names}{more}")
    if len(groups) > 10:
        click.echo(f"  and {len(groups) - 10} more groups")
    if result.left_out:
        click.echo(f"NOT COMPARED: {len(result.left_out)}")
        for item in result.left_out[:10]:
            click.echo(f"  {item.id}: {item.problem}")
    click.echo(f"See {page}")
    raise SystemExit(1 if result.left_out else 0)


def store_folder(output: Path) -> Path:
    return default_store(output).parent / "downloads"


if __name__ == "__main__":
    main()
