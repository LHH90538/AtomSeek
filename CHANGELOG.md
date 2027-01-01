# Changelog

## Unreleased

- Use the same label size for atoms and abbreviations in the browser renderer
  and local workspace. Adjust spacing to keep bonds visible near labels.

- Breaking API change: use `result["mol_json"]` for the cleaned graph and
  `result["raw_mol_json"]` for the unprocessed graph. Update downstream readers
  when upgrading. Graph fields and model tensor names are unchanged.
- Use `atomseek.mol_json_smiles.from_mol_json` for conversion and
  `window.MolJSON` from `browser/mol_json_renderer.js` for browser rendering.

- Guide all 256 queries with heatmap peaks and raise the node limit to 256.
- Report 129–256 node graphs separately and preserve legacy EMA 814004 inference.
- Add configurable source sampling and a Drug-5 training example.

## 0.2.0

- Consolidate training and inference around a single model implementation.
- Add portable prepare, train, predict, and evaluate commands.
- Add indexed-data validation, full-state resume, and a CPU integration test.
- Remove deployment-specific services, historical migrations, benchmark overrides,
  duplicate model trees, and server-specific documentation.
- Document model access, graph format, training, evaluation, and conversion limits.
- Adopt the AtomSeek Non-Commercial Share-Alike License.
