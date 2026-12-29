# Lookalike

Finds product pictures that show the same thing, even after they were cut, resized, recoloured or given
a border. For a shop or marketplace, that means the same product listed twice, or somebody else's photo
used again.

Comparing files doesn't find these: change one dot and it is a different file. Lookalike turns each
picture into a row of numbers that describes what it looks like, and compares those. It suggests
groups. A person decides.

## See it work

Small changes to a picture hide it from an exact check. Looking at what is in the picture finds it again.

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/demo/demo-dark-narrow.svg">
  <source media="(max-width: 600px)" srcset="docs/demo/demo-light-narrow.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/demo/demo-dark-wide.svg">
  <img src="docs/demo/demo-light-wide.svg" width="860" alt="Lookalike demo: finding the same product photo on different listings. The same scenes are written out below.">
</picture>

<details>
<summary>Read the demo as text</summary>

**1. The same picture, changed a little.** Three listings: Are these the same product?

- *Checking for exact copies:* No two files are identical. **✗ Finds nothing.**
- *With Lookalike:* 99% alike or more. **✓ One group, for a person to check.**

**2. A different product.** Two listings: And these?

- *Checking for exact copies:* Not identical. **✓ Right, but it says that about everything.**
- *With Lookalike:* Less than 75% alike. It asks for 91%. **✓ Kept apart.**

**3. The same mug in red.** A slider sets how strict it is: Does another colour count as the same?

- *At 91%, the usual setting:* The red mug is 96% alike and joins. **✗ It cares more for shape than colour.**
- *Set stricter, to 97%:* Only the blue mugs are left. **✓ So a person sets it, and looks.**

It looks at what is in the picture, not at the file. The pictures were drawn for this demo. The comparing and grouping are the real program.

Everything here is the real program with its usual model: [run it yourself](docs/demo/run.py). Only the pictures were drawn for it; they are in [`examples/shop`](examples/shop).

</details>

## How it works

1. **Read the list.** A folder of pictures, or a CSV file with files or web addresses.
2. **Describe each picture.** A picture model (ResNet-50) turns it into 2,048 numbers, a "fingerprint".
   Empty margins are cut off first. Each fingerprint is saved, so nothing is worked out twice.
3. **Compare all with all.** FAISS does this exactly; it leaves no pair out.
4. **Make groups.** If A is like B and B is like C, all three are one group. Each group shows its
   weakest link, so you see how well it holds together.
5. **Show them.** A page with the pictures, and a JSON file for other programs. What could not be
   compared is listed with the reason.

If it is stopped, run the same command again: it continues. You can change the threshold, add pictures
or replace them, and the groups are always worked out from what is there now.

## Try it

You need Python 3.11 or newer, and room for PyTorch: about 1 GB, on Linux several. The model (98 MB) is downloaded once from
PyTorch's website. It then runs on your computer, free, and no picture leaves it.

```bash
git clone https://github.com/sathesfaction07/lookalike
cd lookalike
bash setup.sh
```

Or by hand:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[web]"
lookalike examples/shop/catalogue.csv
```

Then open `results/report.html`. Your own pictures:

```bash
lookalike my-pictures/                                  # a folder
lookalike products.csv --threshold 0.95 --output out    # columns: id, and local_path or image_url
lookalike-web                                           # a page with a slider: http://localhost:8000
```

The command ends with 0 if everything was compared, 1 if some pictures could not be, and 2 if it could
not run.

## How well does it work?

Measured on 18 photographs, not on products: each was changed in nine ways, and the program had to find
the copies. I used nine of the photographs while writing the program. On the other nine, at the usual
threshold of 91%:

- **94% of the 81 changed copies were found.** Missed were some with a red banner across them, strongly
  faded colours, heavy compression, or 30% cut off.
- **None of the 36 pairs of different photographs** was taken for alike. The closest was 73%.

That is a small test, and the idea of cutting off margins came from looking at all 18. Product photos are harder, because many different things sit on the same white
background. So measure with your own, at least 50 pictures of different products:

```bash
python -m image_cluster.measure my-pictures/
```

It picks a threshold on half of them and reports the result on the other half.

## Speed

On a laptop without a graphics card: 18 pictures a second. Comparing 10,000 pictures with each other
took 1 second and 40,000 took 12. This part grows with the square: 500,000 would need about half an
hour and 8 GB of memory, after 8 hours of describing them. I calculated that; I haven't run it.

## Other models

| `--model` | Where | Cost | Tried? |
|:--|:--|:--|:--|
| `resnet50` (usual) | your computer | free | yes, see above |
| `gemini` | Google | free with a daily limit, needs `GOOGLE_API_KEY` | yes: 95% of the same copies found, no wrong pair |
| `efficientnet_b0` | your computer | free | only with untrained weights, so its quality is unknown |
| `titan` | Amazon Bedrock | paid, needs `pip install -e ".[titan]"` | no, only against imitation replies |

`gemini` and `titan` send your pictures away. To start with, they stop after 100 new pictures per run;
`--limit` changes that. Each model needs its own threshold.

## Tests

```bash
pip install -e ".[dev]"
pytest
```

68 tests, 95% of the code covered. A stand-in that only sees colours replaces the picture model in
most of them.

## What it can't do

- **It cares more for shape than colour.** The same mug in another colour counts as alike.
- **Alike isn't copied.** Two sellers can photograph the same product. Check before you act.
- **Chains.** Because likeness is passed on, a large group can hold two pictures that aren't alike. Look
  at the weakest link.
- **Placeholders** such as "no picture yet" form one large group. Remove them first.
- **The page is for one person on one computer.** It has no login and only answers to that computer.

## Where things are

| Path | What |
|:--|:--|
| `src/image_cluster/core/pipeline.py` | the whole way from list to groups |
| `src/image_cluster/core/groups.py` | comparing and grouping |
| `src/image_cluster/core/store.py` | the saved fingerprints |
| `src/image_cluster/backends/` | the picture models |
| `src/image_cluster/measure.py` | how well it works on your pictures |
| `src/image_cluster/web/` | the page with the slider |

More about the choices in [ARCHITECTURE.md](ARCHITECTURE.md).
