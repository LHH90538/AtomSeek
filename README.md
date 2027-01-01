<p align="center">
  <a href="https://app.atomseek.top/">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/atomseek-dark.svg">
    <img src="docs/assets/atomseek-light.svg" width="420" alt="AtomSeek">
  </picture>
  </a>
</p>

<p align="center"><strong>Optical Chemical Structure Recognition</strong></p>

<p align="center">
  <a href="https://huggingface.co/docs/transformers/model_doc/swin"><img alt="Hugging Face Transformers" src="https://img.shields.io/badge/Hugging%20Face-Transformers-FFD45E?logo=huggingface&amp;logoColor=FFD45E&amp;labelColor=24344E&amp;style=flat"></a>
  <a href="src/atomseek/resources/model.json"><img alt="103,952,941 parameters" src="https://img.shields.io/badge/Parameters-0.1B-2855D9?labelColor=24344E&amp;style=flat"></a>
  <a href="LICENSE"><img alt="Code: Non-Commercial Share-Alike" src="https://img.shields.io/badge/Code-Non--Commercial%20Share--Alike-087E78?labelColor=24344E&amp;style=flat"></a>
</p>

<h2 align="center"><a href="https://app.atomseek.top/">app.atomseek.top</a> &nbsp;·&nbsp; <a href="https://app.atomseek.top/#recognize">Recognize online →</a></h2>

<p align="center"><a href="docs/README.zh-CN.md">中文说明</a> · <a href="docs/inference.md">Inference</a> · <a href="#benchmarks">Benchmarks</a> · <a href="https://huggingface.co/Lanva/AtomSeek">Hugging Face</a> · <a href="docs/weights.md">Weights</a> · <a href="LICENSE">License</a></p>

AtomSeek converts a molecule drawing into a positioned molecular graph (Mol-JSON)
and, when representable, SMILES. It combines a Swin image encoder, parallel node
queries, direct character decoding, bond prediction, and repeat-group prediction.

<p align="center">
  <a href="https://app.atomseek.top/demo/atomseek-en.mp4?v=638-outputs"><img src="docs/assets/atomseek-demo-en.webp" width="800" alt="AtomSeek web demo showing multi-panel detection, layout and stereochemistry, SMILES, Mol-JSON and ChemDraw paste"></a>
</p>

The [local workspace](local/README.md) includes the recognition UI shown in the video. Model weights and optional multi-panel detection require separate setup.

## Set up AtomSeek locally with AI

Copy the prompt below into an AI assistant with terminal access. You can also [choose your operating system, device and launch method](https://app.atomseek.top/#setup).

<details>
<summary>Show the deployment prompt</summary>

```text
Deploy AtomSeek locally on this computer using https://github.com/LHH90538/AtomSeek and its bundled recognition workspace. Check local/start.py and local/web/index.html. If missing, get the current release in a new folder or report the missing files. Never generate a replacement UI or send images to a remote service.
Follow local/README.md. In a Python 3.10 or 3.11 virtual environment run python -m pip install . -r local/requirements.txt. Start with python local/start.py --download for the first download only. Reuse matching local weights when available.
For authorized multi-panel use, install ultralytics per the guide and add --detect to the first and subsequent launches. Otherwise explain single-molecule mode and use Crop. Do not use the private Lab server.
Bind only to 127.0.0.1. Check /healthz for workspace atomseek-local and ready=true. Open the printed URL ending in /#recognize. Test a single molecule, SMILES, Mol-JSON, redraw and CDXML. Test multi-panel selection if enabled. Report actual device, URL, limitations and restart instructions.
Create a one-click launcher.
```

</details>

## Capabilities

- A single model implementation shared by training, fine-tuning, and inference.
- Atom labels, normalized coordinates, 14 bond types, and repeat-group membership.
- Conservative conversion of abbreviations, condensed groups, variables, and salts.
- Graph-preserving redraw, generic Ar/Het rings, and adaptive schematic arc bonds.
- E-SMILES and editable ChemDraw XML export for supported structures.
- Distributed training, EMA checkpoints, deterministic sampling, and full-state resume.

## Benchmarks

Across **19,880 images**, AtomSeek ranked first on **6 of 8 datasets** with EMA 979055.
COMO led on CLEF and USPTO-10K. The [local setup](docs/weights.md) downloads EMA 969312.

![Accuracy in percent for six models across eight datasets. AtomSeek leads on Indigo, ACS, Drug and Wild-A through Wild-C.](docs/benchmarks/accuracy-ema979055.png)

**Bold** marks the best score in each column. Underlines mark the next distinct score.
Ranks use the scores before rounding for display. [Download the full table](docs/benchmarks/accuracy-ema979055.csv).
The primary metric retains atom chirality and ignores E/Z. The three Wild subsets use
the official MolRecBench scorer on 2,392 images.

<details>
<summary>Compare with the website results from 1 January 2027</summary>

The [website](https://app.atomseek.top/#benchmark) reports different AtomSeek scores on
Drug (96.9%), Wild-A (95.7%) and Wild-C (62.8%). The website does not identify the
checkpoint for this table. [Download the website scores](docs/benchmarks/accuracy-website.csv).

![Website accuracy table with dataset sizes and all six models](docs/benchmarks/site.png)

</details>

### Diverse-1000

On [Diverse-1000](https://huggingface.co/Lanva/AtomSeek/blob/main/datasets/Diverse-1000.zip),
the [website benchmark](https://app.atomseek.top/#benchmark) reports **94.4% accuracy**
and **1.68 px node error** for AtomSeek. GPT-6.3 Astra had the highest accuracy at 95.9%.

![AtomSeek and eight LLMs compared on accuracy, node error, throughput and cost](docs/benchmarks/diverse.png)

AtomSeek processed **3,020 images/min** on an NVIDIA RTX 4090. Each LLM used eight
concurrent requests with high reasoning effort for DeepSeek and medium for the others.
The slash indicates unreported cost. [Download the results](docs/benchmarks/diverse-1000.csv).

<details>
<summary>Five recognition examples with errors highlighted</summary>

Each row pairs the input with four schematic redraws. Red boxes mark errors in repeat
units, Fmoc attachment, ring labels, attachment positions or colored placeholders.
[Compare the predictions online](https://app.atomseek.top/#recognition-examples).

![Five selected examples comparing AtomSeek, GPT-6.1 Sol, Claude Sonnet 5.6 and Gemini 4 Hydrogen](docs/benchmarks/examples.png)

</details>

### Mol-JSON and annotation sources

<details>
<summary>Which details does Mol-JSON preserve?</summary>

In these [four examples](https://app.atomseek.top/#format-comparison), a check mark means
the representation preserves the highlighted feature. See the [Mol-JSON schema](docs/data-format.md).

![Six formats compared on unlocalized groups, colored placeholders, Ar or Het ring labels and special bonds](docs/benchmarks/formats.png)

</details>

The six leading journals contributed **3,039 articles**, or **96.2%** of the articles
across the 12 journals surveyed for manual annotation. Each cell counts articles.
An article can contain multiple structures. [Journal counts by period](docs/benchmarks/journals.csv)
· [Website heatmap](https://app.atomseek.top/#sources)

![Article counts by publication period. Organic Letters contributed 741 articles and The Journal of Organic Chemistry contributed 720.](docs/benchmarks/journals.png)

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
