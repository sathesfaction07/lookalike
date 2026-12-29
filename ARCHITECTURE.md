# The choices behind Lookalike

## Fingerprints are saved under the content of the file

`core/store.py` is one SQLite file. The key is the checksum of the picture, together with the model.
That one choice settles several things:

- A stopped run loses at most one batch. Each batch is saved completely or not at all.
- If a product gets a new picture, it has a new checksum and is looked at again.
- The same file under two products is described once.
- Fingerprints of two models can't be mixed up.

The first version kept two files: which products were done, and the fingerprints. The first was saved
every 500 products, the second only at the end. After a crash, products counted as done without having a
fingerprint, and later pictures were never compared with them.

## Groups are not saved

Comparing is fast and describing is slow. So the groups are worked out anew on each run, from all
fingerprints. The first version saved the pairs it had found. It then showed the old groups whatever
threshold was asked for.

## Only the strongest links are kept

Among 1,000 pictures that all look alike there are 499,500 pairs. For the groups, 999 of them are enough:
those that join two parts for the first time, going from the most alike down (a maximum spanning tree).
They give the same groups at every threshold. That is why the slider on the page reacts at once.

## Exact comparison with FAISS

`IndexFlatIP` with a range search compares everything with everything. An approximate index would be
faster and miss some pairs. Up to a few hundred thousand pictures that isn't worth it. The first version
only looked at the ten closest pictures, which could miss the link between two groups.

## Margins are cut off

A white border changed the likeness more than anything else. If all four corners have the same colour,
that margin is removed before the model sees the picture. On nine photographs with a border, the lowest
likeness rose from 89% to 97%.

## The page

The browser sends the pictures to a server on the same computer. File names are only shown, never used
as a path: the first version wrote `../../name.png` wherever it pointed. The work runs in its own thread,
so the page can show the progress. Other websites can't use the server, because it checks who asks.
