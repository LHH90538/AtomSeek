"""Generate original synthetic drawings for a pipeline check, not an accuracy benchmark."""

import argparse
import json
from pathlib import Path
from PIL import Image, ImageDraw


def create(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for split in ["train", "valid"]:
        image = Image.new("RGB", (128, 128), "white")
        draw = ImageDraw.Draw(image)
        draw.line((35, 64, 86, 64), fill="black", width=2)
        draw.text((87, 59), "O", fill="black")
        image.save(directory / f"{split}.png")
        graph = dict(symbols=["C", "O"], coords=[[250, 500], [750, 500]], bonds=[[0, 1, 1]])
        row = dict(id=f"toy-{split}", image=f"{split}.png", dataset_source="toy", graph=graph)
        (directory / f"{split}.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    create(parser.parse_args().directory)
