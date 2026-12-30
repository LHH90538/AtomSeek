<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/atomseek-dark.svg">
    <img src="docs/assets/atomseek-light.svg" width="420" alt="AtomSeek">
  </picture>
</p>

<p align="center"><strong>Optical Chemical Structure Recognition</strong></p>

<p align="center">
  <a href="https://huggingface.co/docs/transformers/model_doc/swin"><img alt="Hugging Face Transformers" src="https://img.shields.io/badge/Hugging%20Face-Transformers-FFD45E?logo=huggingface&amp;logoColor=FFD45E&amp;labelColor=24344E&amp;style=flat"></a>
  <a href="src/atomseek/resources/model.json"><img alt="103,952,941 parameters" src="https://img.shields.io/badge/Parameters-0.1B-2855D9?labelColor=24344E&amp;style=flat"></a>
  <a href="LICENSE"><img alt="Code: Non-Commercial Share-Alike" src="https://img.shields.io/badge/Code-Non--Commercial%20Share--Alike-087E78?labelColor=24344E&amp;style=flat"></a>
</p>

<p align="center"><a href="https://app.atomseek.top/"><strong>Website</strong></a> · <a href="https://app.atomseek.top/#recognize"><strong>Recognize online</strong></a> · <a href="https://app.atomseek.top/demo/atomseek-en.mp4?v=638-outputs">Watch the demo (35s)</a> · <a href="https://app.atomseek.top/#setup">Customize the setup prompt</a></p>

<p align="center"><a href="docs/README.zh-CN.md">中文说明</a> · <a href="docs/inference.md">Inference</a> · <a href="docs/training.md">Training</a> · <a href="https://huggingface.co/Lanva/AtomSeek">Hugging Face</a> · <a href="docs/weights.md">Weights</a> · <a href="docs/data-format.md">Data format</a> · <a href="LICENSE">License</a></p>

AtomSeek converts a molecule drawing into a positioned molecular graph (Mol-JSON)
and, when representable, SMILES. It combines a Swin image encoder, parallel node
queries, direct character decoding, bond prediction, and repeat-group prediction.

<p align="center">
  <a href="https://app.atomseek.top/demo/atomseek-en.mp4?v=638-outputs"><img src="docs/assets/atomseek-demo-en.webp" width="800" alt="AtomSeek web demo showing multi-panel detection, layout and stereochemistry, SMILES, Mol-JSON and ChemDraw paste"></a>
</p>

The video shows the hosted workspace. This repository provides single-molecule recognition, redraw and export components. The full web app and multi-panel detector are separate.

## Set up AtomSeek locally with AI

Copy the prompt below into an AI assistant with terminal access. You can also [choose your operating system, device and launch method](https://app.atomseek.top/#setup).

<details>
<summary>Show the deployment prompt</summary>

```text
Deploy AtomSeek locally and open the recognition page in my browser. Use https://app.atomseek.top/#recognize as the UI reference. Keep images and inference on my machine.

1. Check my OS, Python 3.10+, hardware and existing checkout. If needed, clone https://github.com/LHH90538/AtomSeek and follow its README in a virtual environment. Prefer CUDA when available, otherwise use CPU.
2. Download revision mol-json-q256-ema969312 from https://huggingface.co/Lanva/AtomSeek with the matching weights, configuration and vocabulary. Test atomseek predict on one cropped molecule.
3. If the full workspace is available, follow its instructions to start the original UI and backend. With only the public repository, build a local page using a persistent Predictor and the renderer in browser/. Support upload, paste, side-by-side original and redraw, Mol-JSON, SMILES when available and ChemDraw CDXML export.
4. Check for a compatible multi-panel detector and authorized weights. If present, recognize each crop and let me switch between molecules. Otherwise provide manual cropping and list the missing components.
5. Bind only to 127.0.0.1. Open http://127.0.0.1:18110/#recognize once ready. If the port is busy, use a free one and update the URL. Test a single molecule and a multi-panel image. Report the device, working features, limitations and start/stop commands. Create a one-click launcher. If you cannot execute commands, give step-by-step instructions.
```

</details>

## Capabilities

- A single model implementation shared by training, fine-tuning, and inference.
- Atom labels, normalized coordinates, 14 bond types, and repeat-group membership.
- Conservative conversion of abbreviations, condensed groups, variables, and salts.
- Graph-preserving redraw, generic Ar/Het rings, and adaptive schematic arc bonds.
- E-SMILES and editable ChemDraw XML export for supported structures.
- Distributed training, EMA checkpoints, deterministic sampling, and full-state resume.

## Install

Python 3.10 or newer is required. CUDA is recommended for production training;
CPU inference and a small CPU training smoke test are supported.

```bash
git clone https://github.com/LHH90538/AtomSeek.git
cd AtomSeek
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -e .
atomseek --help
```

For CUDA, install the appropriate PyTorch build for your system before installing
AtomSeek. No model or dataset is downloaded during installation.

## Recognize a molecule

Download the public [AtomSeek Q256 EMA 969312 checkpoint](https://huggingface.co/Lanva/AtomSeek) and
its matching configuration and character vocabulary. No login is required.
Run these commands from the repository root with a single cropped molecule image.

```bash
python -m pip install huggingface_hub
python -c "from huggingface_hub import snapshot_download; snapshot_download('Lanva/AtomSeek', revision='mol-json-q256-ema969312', local_dir='weights', token=False)"
atomseek predict molecule.png --weights weights/atomseek.safetensors --config weights/inference.json --output prediction.json
```

The default model uses 256 heatmap-guided queries, a 256-node capacity,
384-pixel letterboxing and FP32 inference. For legacy EMA 814004 weights,
see [weight compatibility](docs/weights.md). Use `--device cpu` for CPU
inference. For your own trained checkpoint, pass the generated inference config:

```bash
atomseek predict molecule.png --config runs/atomseek/inference.json \
  --weights runs/atomseek/checkpoints/completed_step_0100000/ema.safetensors
```

Inputs should contain **one molecule**. Detecting and cropping multiple molecules
from a page belongs to the host application. Weight access and exact compatibility
are described in [Weights](docs/weights.md).

## Train

Create JSONL manifests for your own licensed data, prepare the index, and edit
`configs/train.json` for your device, paths, batch size, and training duration:

```bash
atomseek prepare --train data/train.jsonl --valid data/valid.jsonl \
  --output data/prepared
atomseek train --config configs/train.json --dry-run
atomseek train --config configs/train.json
```

[Training guide](docs/training.md) covers initialization, multiple GPUs, resume,
and evaluation. [Data format](docs/data-format.md) explains graph coordinates,
source sampling, and vocabulary compatibility.

## Python API

```python
from PIL import Image
from atomseek.inference import Predictor

predictor = Predictor("weights/inference.json", device="cpu")
result = predictor.predict(Image.open("molecule.png").convert("RGB"))
print(result["mol_json"])  # positioned graph
print(result["smiles"])  # None when conversion is unsupported
```

The standalone SVG renderer is in [`browser/`](browser/README.md). It accepts the
same Mol-JSON representation and does not use a reference image or reference graph.

## Development

```bash
pip install -e '.[dev]'
python -m unittest discover -s tests
python -m build
```

Tests run without private datasets or released weights. They cover graph semantics,
geometry, source sampling, conversion, dataset indexing, and an actual tiny CPU
training/checkpoint/resume/inference pipeline. The tiny model verifies the pipeline,
not recognition accuracy. See [CONTRIBUTING.md](CONTRIBUTING.md).

## Limitations

Predictions require review. A valid SMILES does not establish that a drawing was
recognized correctly. Query bonds, symbolic repeats, and arc bonds may not have a
standard molecular SMILES representation. Arc geometry is schematic because the
graph format does not encode original curve controls. Source fonts and drawing
styles not represented in Mol-JSON cannot be reconstructed exactly.

## License

Code is available under the **AtomSeek Non-Commercial Share-Alike License**:
non-commercial use and modification are permitted; redistributed or publicly
hosted modifications must provide corresponding source under the same license.
Commercial use requires separate written permission. Read [LICENSE](LICENSE)
for the exact terms.

This is a source-available project, not an OSI-approved open source license.
Weights, datasets, and third-party dependencies have separate terms.
