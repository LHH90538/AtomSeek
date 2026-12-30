# Contributing

Bug reports and focused improvements are welcome. Read [LICENSE](LICENSE) before
using or contributing code. Contributions are submitted under the same
non-commercial share-alike terms; do not submit third-party code or data whose
license prevents that use.

## Development setup

```bash
pip install -e '.[dev]'
python -m unittest discover -s tests
python -m build
```

Keep changes small, describe the behavior that changed, and include meaningful
regression coverage. Tests must run without private datasets, network downloads,
released weights, or allocated GPUs. Tiny CPU model fixtures are for correctness
checks only. Do not include personal paths, credentials, checkpoints, generated
results, or one-off service/cluster administration scripts.

Model architecture lives in `src/swin_mol_json`; public inference, conversion,
data preparation, and CLI modules live in `src/atomseek`. Share model code between
training and inference instead of copying it. Preserve graph identity and explicit
failure reasons for unsupported chemistry. Do not infer structures using labels
or references unavailable to the predictor.

Reports should include the command, package/Python version, a minimal reproducible
example, expected and observed results, and relevant logs without credentials.
Use synthetic examples or data you have permission to share.
