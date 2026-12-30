# Mol-JSON data format

Each nonempty line of a manifest is a JSON object:

```json
{"id":"sample-001","image":"images/sample-001.png","dataset_source":"example","graph":{"symbols":["C","O"],"coords":[[250,500],[750,500]],"bonds":[[0,1,1]]}}
```

- `id`: nonempty string, unique across all splits.
- `image`: absolute path or a path relative to the manifest file.
- `dataset_source`: optional alphanumeric source name; defaults to `default`.
- `graph.symbols`: literal atom symbols or bracketed labels such as `[Me]`, `[R1]`.
- `graph.coords`: original-image coordinates independently scaled to 0–1000 in
  each axis, with at most one decimal place. Origin is top-left.
- `graph.bonds`: `[start_index, end_index, type]`. Node indices are zero-based;
  endpoint order carries the direction for directed types.
- Optional `graph.brackets`: `[{"atoms":[0,1],"repeat":"n"}]`.

The reference schema and bond registry are in `src/swin_mol_json/schema.py` and
`registry.py`. Types: 1 single, 2 double, 3 triple, 4 aromatic, 5 solid wedge,
6 hashed wedge, 7 dashed/query, 8 bold, 9 alternative attachment, 10 wavy,
11 crossed double, 12 dative, 13 hashed, 14 undirected arc.

## Preparing an index

```bash
atomseek prepare --train data/train.jsonl --valid data/valid.jsonl \
  --output data/prepared
```

Preparation validates graphs, loads images, rejects duplicate IDs and repeated
image paths across splits, writes byte offsets and source pools, and publishes
checksums only after all rows succeed. Existing output directories are never
overwritten. The caller remains responsible for molecular/scaffold independence,
duplicate pixels at different paths, and appropriate benchmark selection.

The default training vocabulary is built from training labels. When fine-tuning
released weights, reuse the release vocabulary so the character decoder keeps
the same classes:

```bash
atomseek prepare --train data/train.jsonl --output data/prepared \
  --vocabulary path/to/characters.json
```

You can obtain the bundled vocabulary with
`importlib.resources.files('atomseek').joinpath('resources/characters.json')`.
Preparation rejects training characters absent from a supplied vocabulary.

Sources initially receive sample-count-proportional sampling weights. This makes
each training sample equally likely. Use `source_sampling` in the [training configuration](training.md)
to change this distribution. Editing prepared files invalidates their checksums.

Prepared paths refer to your local images. Move or regenerate the index when
moving the underlying images to another machine.

## Synthetic pipeline example

```bash
python examples/make_toy_dataset.py data/toy
atomseek prepare --train data/toy/train.jsonl --valid data/toy/valid.jsonl \
  --output data/toy-prepared
```

These original synthetic drawings are for testing integration. They are not a
training corpus or a recognition benchmark.
