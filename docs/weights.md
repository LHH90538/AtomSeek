# Model weights

## Q256 EMA 969312

The [public Hugging Face model card](https://huggingface.co/Lanva/AtomSeek) describes the checkpoint and its
evaluation. The [versioned inference bundle](https://huggingface.co/Lanva/AtomSeek/tree/q256-ema969312-20261228)
contains the weights and configuration files. Installation of the
[AtomSeek source code](../README.md#install) does not download the bundle.

From the repository root, run the following commands without signing in.

```bash
python -m pip install huggingface_hub
python -c "from huggingface_hub import snapshot_download; snapshot_download('Lanva/AtomSeek', revision='q256-ema969312-20261228', local_dir='weights', token=False)"
atomseek predict molecule.png --weights weights/atomseek.safetensors --config weights/inference.json --output prediction.json
```

Keep `inference.json`, `model.json`, `characters.json`, `metadata.json` and
`atomseek.safetensors` in the same directory. Paths in `inference.json` are
relative to that file. Add `--device cpu` to the prediction command for CPU inference.

| Field | Value |
| --- | --- |
| Verified code | [fe71af66](https://github.com/LHH90538/AtomSeek/tree/fe71af66bd1aae36a06fdff8de4e1f7c2ff118f7) |
| Model revision | `q256-ema969312-20261228` |
| Input | RGB, 384 × 384 with aspect-preserving padding |
| Default precision | FP32 |
| Heatmap-guided queries / maximum nodes | 256 / 256 |
| Weight SHA-256 | `5041c8fa1da513a03eda1bcc69e0ca39fc9b871679a63ac9a0f70d358a60b09a` |

To verify the downloaded checkpoint, compare the following output with the digest above.

```bash
python -c "import hashlib, pathlib; print(hashlib.sha256(pathlib.Path('weights/atomseek.safetensors').read_bytes()).hexdigest())"
```

## Legacy EMA 814004

Use `--config configs/inference-ema814004.json` with `--weights` for this
checkpoint. It guides 128 of its 256 queries with heatmap peaks.

| Field | Value |
| --- | --- |
| Checkpoint | EMA 814004 |
| Input | RGB, 384-pixel aspect-preserving letterbox |
| Precision | FP32 inference |
| Queries / maximum nodes | 256 / 128 |
| Bond types | 1–14 |
| EMA SHA-256 | `a77722d84e65e05550e7759df8ec3a24f3c0ab7f43781c8c25e3547b3b1a7165` |

This records compatibility and artifact identity, not a benchmark result.
For another checkpoint, supply its model JSON and character vocabulary in your
inference configuration. Checkpoint metadata, when adjacent to weights, supplies
the step reported in predictions.

## Terms

The [code license](../LICENSE) does not grant redistribution or commercial rights to weights
or source datasets. Obtain and observe their respective terms separately.
