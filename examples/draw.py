"""Draws the sample pictures in examples/shop. All invented, so nobody's photos are in here."""

from pathlib import Path

from PIL import Image, ImageDraw

SIZE = 400


def draw(shapes, shift=(0, 0), zoom=1.0, paper="#ffffff") -> Image.Image:
    picture = Image.new("RGB", (SIZE, SIZE), paper)
    pen = ImageDraw.Draw(picture)
    for kind, box, colour in shapes:
        x0, y0, x1, y1 = (
            (v - SIZE / 2) * zoom + SIZE / 2 + shift[n % 2] for n, v in enumerate(box)
        )
        if kind == "ring":
            pen.ellipse((x0, y0, x1, y1), outline=colour, width=int(22 * zoom))
        else:
            getattr(pen, kind)((x0, y0, x1, y1), fill=colour)
    return picture


def mug(body="#2f6fd0", inside="#1d4f9c"):
    return [
        ("ring", (235, 150, 335, 270), body),
        ("rectangle", (110, 120, 270, 310), body),
        ("ellipse", (110, 100, 270, 140), inside),
    ]


LAMP = [
    ("rectangle", (190, 170, 210, 330), "#8a6d3b"),
    ("ellipse", (130, 315, 270, 345), "#8a6d3b"),
    ("ellipse", (100, 70, 300, 200), "#f2c14e"),
]
CLOCK = [
    ("ellipse", (90, 90, 310, 310), "#333333"),
    ("ellipse", (105, 105, 295, 295), "#fafafa"),
    ("rectangle", (197, 130, 203, 200), "#333333"),
    ("rectangle", (197, 197, 250, 203), "#c0392b"),
]
PICTURES = {
    "mug": draw(mug()),
    "mug, cropped": draw(mug(), zoom=1.25, shift=(12, -8)),
    "mug, cream paper": draw(mug(), paper="#f6eedd"),
    "red mug": draw(mug("#c0392b", "#8e2a20")),
    "lamp": draw(LAMP),
    "clock": draw(CLOCK),
}

if __name__ == "__main__":
    folder = Path(__file__).parent / "shop"
    folder.mkdir(exist_ok=True)
    rows = ["id,local_path"]
    for n, (name, picture) in enumerate(PICTURES.items(), 101):
        file = name.replace(", ", "-").replace(" ", "-") + ".png"
        picture.save(folder / file, optimize=True)
        rows.append(f"listing-{n},{file}")
    (folder / "catalogue.csv").write_text("\n".join(rows) + "\n", "utf-8", newline="\n")
