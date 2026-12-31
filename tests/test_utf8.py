"""Round-trip labels that cannot be represented by legacy Windows code pages."""

import tempfile
import unittest
from pathlib import Path

from swin_mol_json.data import Vocabulary, atomic_json, read_jsonl


class UTF8Tests(unittest.TestCase):
    def test_unicode_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "characters.json"
            vocab = Vocabulary("µα碳⁺")
            atomic_json(path, vocab.dump())
            self.assertIn("碳".encode("utf-8"), path.read_bytes())
            self.assertEqual(Vocabulary.load(path).characters, vocab.characters)
            rows = Path(tmp) / "data.jsonl"
            rows.write_bytes('{"label":"µα碳⁺"}\n'.encode("utf-8"))
            self.assertEqual(list(read_jsonl(rows)), [{"label": "µα碳⁺"}])
