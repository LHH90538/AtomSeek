# Inference and export

## Command line

```bash
atomseek predict molecule.png --weights weights/atomseek.safetensors \
  --device cuda:0 --output prediction.json
```

Weights are required explicitly. Without `--config`, the bundled release model
and character vocabulary are used. Pass an inference JSON for a custom model.
Relative `model_config`, `vocabulary`, and `weights` paths inside a configuration
resolve against that configuration, not the working directory. A `--weights`
argument resolves against the working directory and overrides the config.

The output includes the raw model graph, cleaned graph, original-image geometry,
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
from atomseek.carbon_smiles import from_carbon
from atomseek.chemdraw import to_cdxml
from atomseek.esmiles import from_graph

# graph is the Mol-JSON object, not the entire prediction envelope.
standard = from_carbon(graph)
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
