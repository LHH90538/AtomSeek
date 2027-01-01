# SVG renderer

Load `mol_json_renderer.js` in a browser. It has no build step or external runtime
dependency and exposes `window.MolJSON` for rendering Mol-JSON graphs.

```html
<script src="mol_json_renderer.js"></script>
<script>
const graph = {
  symbols: ["C", "O"], coords: [[250, 500], [750, 500]], bonds: [[0, 1, 1]]
};
document.body.append(MolJSON.render(graph, {width: 384, height: 384}));
</script>
```

The default ACS-inspired SVG style uses 0.75 pt strokes and 9 pt labels
relative to a 14.4 pt median bond length, with 18% double-bond spacing.
Atoms and abbreviations share one base font size. Numeric group and ring indices use subscripts (R₁, Ar₁, Het₂). Isotope masses
and charges remain superscripts. The attachment marker `[*]` draws 2.5 wave cycles. The renderer adjusts spacing around
bridging groups and short terminal bonds to keep the connecting strokes visible.
Terminal labels face the bond where an equivalent spelling is known,
for example MeO on the left and OMe on the right. Label placement and spacing
are display-only. The original symbol remains in `data-symbol`.

The renderer uses the same normalized graph schema as the Python package.
It preserves atom and bond identities and does not modify the graph. Arc14 is
schematic; options `arcDirection: "reverse"` and `arcCurvature: 0.35` can adjust
its shape. Default layout chooses a direction and curvature from the local graph.
It does not recover exact source-image curve geometry.

This browser asset is maintained in the source repository and is not included
as a JavaScript npm package. It is covered by the repository's code license.
