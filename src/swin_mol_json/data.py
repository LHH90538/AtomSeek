"""Read-only JSONL utilities, exact letterbox geometry and literal AR vocabulary."""

import hashlib
import json
from pathlib import Path
from PIL import Image


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def letterbox_image(image, size):
    """Record actual rounded resize factors independently for x and y."""
    image = image.convert("RGB")
    w, h = image.size
    scale = min(size / w, size / h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    ox, oy = (size - nw) // 2, (size - nh) // 2
    canvas = Image.new("RGB", (size, size), "white")
    canvas.paste(image.resize((nw, nh), Image.Resampling.BICUBIC), (ox, oy))
    return canvas, {
        "original_size": [w, h],
        "letterbox": {"scale": [nw / w, nh / h], "offset": [ox, oy], "size": size},
    }


class Vocabulary:
    def __init__(self, characters):
        self.characters = tuple(sorted(set(characters)))
        self.tokens = ("<blank>", "<unk>", *self.characters)
        self.index = {t: i for i, t in enumerate(self.tokens)}

    def encode(self, text):
        return [self.index.get(c, 1) for c in text]

    def decode(self, sequence):
        return "".join(self.tokens[int(i)] if int(i) != 1 else "�" for i in sequence if int(i) != 0)

    def dump(self):
        return {
            "characters": list(self.characters),
            "blank_id": 0,
            "unknown_id": 1,
            "source_split": "train",
        }

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text(encoding="utf-8"))["characters"])
