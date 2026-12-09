# Layer decomposition: tap-to-isolate, layers and transparent cutouts

**Trending context.** On 8 December 2026 Google DeepMind released
Nano Banana 3, its latest image generation and editing model. Coverage
of the launch (Google's blog and the 9 Dec AI daily briefings) stresses
*pixel-accurate spatial control*: tap-or-prompt object isolation,
layer decomposition, transparent backgrounds and live-editable text,
rolled out across Gemini, Search and design tools. In other words, the
headline feature is not generating a picture, it is treating a picture
as a stack of editable objects.

**What this code shows.** That editing model, stripped to its exact,
verifiable core in dependency-free Python:

- A synthetic 40x24 scene is painted with the painter's algorithm:
  background, then ground, sun, house, roof and tree, later shapes on
  top. Ground truth is known, so every operation can be checked pixel
  for pixel, which a generative model demo cannot do.
- `isolate(x, y)` is the tap: it selects the *topmost* shape at the
  point and returns an RGBA cutout containing exactly that shape's
  *visible* pixels. The house's cutout holds 84 opaque pixels, not the
  96 of its full rectangle, because the roof occludes its top rows.
  Tapping bare sky honestly returns no object.
- `decompose()` splits the scene into one RGBA layer per shape plus a
  background layer holding only the pixels no shape covers. The layers
  partition the image exactly (465 + 239 + 49 + 84 + 42 + 81 = 960 =
  40 x 24) and recompositing them in paint order reproduces the
  original render exactly.
- `moved_scene()` re-renders with one layer shifted. Moving the tree
  by (-8, 0) changed 144 pixels, and the test suite verifies
  exhaustively that every changed pixel lies inside the union of the
  tree's old and new visible regions: a layer edit cannot leak into
  the rest of the image.

**Why it matters.** Layered, object-addressable editing is what makes
image models usable in real design and data pipelines: assets can be
moved, removed, recoloured or audited independently instead of
regenerating the whole frame. The occlusion and partition checks here
are the same invariants a production layer-extraction system has to
guarantee, stated exactly because the scene is synthetic.

**Files**

- `layer_decompose.py`: shapes, scene rendering, tap isolation,
  decomposition, compositing, layer moves and the printed demo.
- `test_layer_decompose.py`: 10 tests (painter's order, topmost tap,
  occlusion-aware cutout, exact recomposition, layer partition, disc
  geometry, move locality). All 10 passing.

**Demo output**

```
scene 40x24, shapes: ground, sun, house, roof, tree
  layer background opaque pixels: 465
  layer ground     opaque pixels: 239
  layer sun        opaque pixels: 49
  layer house      opaque pixels: 84
  layer roof       opaque pixels: 42
  layer tree       opaque pixels: 81
recomposite == original render: True
tap at (12,14) isolated: house (84 visible pixels, rest transparent)
tap at (26,13) isolated: tree (tree centre, painted last so fully visible)
moving tree by (-8,0) changed 144 pixels, all inside old+new tree regions: True
```

Run it:

```
python3 layer_decompose.py
python3 -m pytest test_layer_decompose.py
```

No model weights, no API keys, no image files: the scene, the layers
and every number above are computed by the code in this folder.
Vendor claims about Nano Banana 3 are Google's, as reported in launch
coverage; nothing here reproduces or benchmarks that model.
