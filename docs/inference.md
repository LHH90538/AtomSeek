# Inference and export

## Command line

```bash
atomseek predict molecule.png --weights weights/atomseek.safetensors \
  --device cuda:0 --output prediction.json
```

Weights are required explicitly. An explicit `model_config` takes precedence
over `model_config` in a checkpoint's adjacent `metadata.json`. If neither is
available, inference uses the bundled 256-query, 256-node model. Keep metadata
with its matching weights. For standalone EMA 814004 weights, pass
`--config configs/inference-ema814004.json`. The bundled vocabulary is used
unless you specify a custom one.
Relative `model_config`, `vocabulary`, and `weights` paths inside a configuration
resolve against that configuration, not the working directory. A `--weights`
argument resolves against the working directory and overrides the config.

The output includes the raw graph (`raw_mol_json`), cleaned Mol-JSON graph (`mol_json`), original-image geometry,
conversion status/reason, optional SMILES, and checkpoint metadata. Normalized
coordinates use the original crop's separate horizontal and vertical scales.
Inputs are RGB-letterboxed to a square; drawing aspect ratio is preserved.
Inference does not inspect reference graphs or reference node counts.

## Persistent Python API

```python
from PIL import Image
from atomseek.inference import Predictor

predictor = Predictor(weights="weights/atomseek.safetensors", batch_size=8)
images = [Image.open(path).convert("RGB") for path in ["one.png", "two.png"]]
results = predictor.predict_many(images)
```

Create one predictor and reuse it. The model, vocabulary, and converter stay in
memory. Empty batches are accepted. Outputs are unverified predictions; retain
conversion reasons when SMILES cannot represent a result.

## Graph export

```python
from atomseek.mol_json_smiles import from_mol_json
from atomseek.chemdraw import to_cdxml
from atomseek.esmiles import from_graph

graph = results[0]["mol_json"]  # Check for None before exporting.
standard = from_mol_json(graph)
cdxml = to_cdxml(graph, image_size=(384, 384))
extended = from_graph(graph)
```

Each exporter supports a different subset and raises an explicit error for
unsupported constructs. Arc14 has no defined molecular bond order. E-SMILES is
an extended representation and is not interchangeable with standard SMILES.
ChemDraw XML is editable structure data; platform-specific clipboard automation
and desktop application installation are outside this package.

## Browser renderer

See [`browser/README.md`](../browser/README.md) for the independent SVG renderer.
It retains graph coordinates and labels. Generic-ring labels and arc geometry
are schematic display choices, not extra predictions or ground-truth recovery.
