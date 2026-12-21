# SVG renderer

Load `carbon_renderer.js` in a browser. It has no build step or external runtime
dependency and exposes `window.Carbon13` for compatibility with existing hosts.

```html
<script src="carbon_renderer.js"></script>
<script>
const graph = {
  symbols: ["C", "O"], coords: [[250, 500], [750, 500]], bonds: [[0, 1, 1]]
};
document.body.append(Carbon13.render(graph, {width: 384, height: 384}));
</script>
```

The renderer uses the same normalized graph schema as the Python package.
It preserves atom and bond identities and does not modify the graph. Arc14 is
schematic; options `arcDirection: "reverse"` and `arcCurvature: 0.35` can adjust
its shape. Default layout chooses a direction and curvature from the local graph.
It does not recover exact source-image curve geometry.

This browser asset is maintained in the source repository and is not included
as a JavaScript npm package. It is covered by the repository's code license.
