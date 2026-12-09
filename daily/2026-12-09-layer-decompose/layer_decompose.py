"""
Layer decomposition miniature, inspired by the object-isolation and
layer-extraction editing style reported for Google DeepMind's
Nano Banana 3 (released 8 Dec 2026): tap-or-prompt object isolation,
layer decomposition and transparent backgrounds.

This is NOT that model. It is a small, exact, stdlib-only demonstration
of the *editing operations* such a model exposes, run on a synthetic
scene where ground truth is known, so every operation can be verified
pixel for pixel:

  * a scene is a list of solid shapes painted in order (painter's
    algorithm) over a background colour;
  * isolate(x, y)  - the tap: find the topmost shape covering a point
    and return exactly its visible pixels (occluded parts excluded);
  * decompose()    - split the scene into one RGBA layer per shape plus
    a background layer; layers recomposite to the original exactly;
  * transparent cutout - an isolated object's layer has alpha 255 on
    its visible pixels and 0 everywhere else;
  * move_layer()   - re-render with one shape shifted; only pixels in
    the union of its old and new visible regions can change, which the
    demo verifies exhaustively.

Images are plain lists of rows of (r, g, b) tuples. No dependencies.
"""

from dataclasses import dataclass, field

RGB = tuple[int, int, int]
RGBA = tuple[int, int, int, int]
TRANSPARENT: RGBA = (0, 0, 0, 0)


@dataclass
class Shape:
    """A solid rectangle or disc with a name and a colour."""
    name: str
    kind: str            # "rect" or "disc"
    colour: RGB
    x: int
    y: int
    w: int = 0           # rect width
    h: int = 0           # rect height
    r: int = 0           # disc radius

    def covers(self, px: int, py: int) -> bool:
        if self.kind == "rect":
            return self.x <= px < self.x + self.w and self.y <= py < self.y + self.h
        if self.kind == "disc":
            return (px - self.x) ** 2 + (py - self.y) ** 2 <= self.r ** 2
        raise ValueError(f"unknown shape kind: {self.kind}")


@dataclass
class Scene:
    width: int
    height: int
    background: RGB
    shapes: list[Shape] = field(default_factory=list)

    def render(self) -> list[list[RGB]]:
        """Paint background, then shapes in order (later = on top)."""
        img = [[self.background] * self.width for _ in range(self.height)]
        for shape in self.shapes:
            for py in range(self.height):
                for px in range(self.width):
                    if shape.covers(px, py):
                        img[py][px] = shape.colour
        return img

    def topmost_at(self, px: int, py: int) -> Shape | None:
        """The shape a tap at (px, py) selects: the last painter wins."""
        hit = None
        for shape in self.shapes:
            if shape.covers(px, py):
                hit = shape
        return hit

    def visible_pixels(self, shape: Shape) -> set[tuple[int, int]]:
        """Pixels where `shape` is the topmost cover (occlusion-aware)."""
        out = set()
        for py in range(self.height):
            for px in range(self.width):
                if shape.covers(px, py) and self.topmost_at(px, py) is shape:
                    out.add((px, py))
        return out

    def isolate(self, px: int, py: int) -> tuple[Shape | None, list[list[RGBA]]]:
        """Tap-to-isolate: RGBA cutout of the tapped object, else Nones."""
        shape = self.topmost_at(px, py)
        layer = [[TRANSPARENT] * self.width for _ in range(self.height)]
        if shape is None:
            return None, layer
        visible = self.visible_pixels(shape)
        for (x, y) in visible:
            r, g, b = shape.colour
            layer[y][x] = (r, g, b, 255)
        return shape, layer

    def decompose(self) -> dict[str, list[list[RGBA]]]:
        """One RGBA layer per shape (visible pixels only) + background.

        The background layer holds exactly the pixels no shape covers,
        so stacking background then layers in paint order reproduces
        the rendered scene pixel for pixel.
        """
        layers: dict[str, list[list[RGBA]]] = {}
        bg = [[TRANSPARENT] * self.width for _ in range(self.height)]
        covered = set()
        for shape in self.shapes:
            covered |= {(x, y) for y in range(self.height) for x in range(self.width)
                        if shape.covers(x, y)}
        for py in range(self.height):
            for px in range(self.width):
                if (px, py) not in covered:
                    r, g, b = self.background
                    bg[py][px] = (r, g, b, 255)
        layers["background"] = bg
        for shape in self.shapes:
            layer = [[TRANSPARENT] * self.width for _ in range(self.height)]
            for (x, y) in self.visible_pixels(shape):
                r, g, b = shape.colour
                layer[y][x] = (r, g, b, 255)
            layers[shape.name] = layer
        return layers


def composite(layers: dict[str, list[list[RGBA]]], order: list[str],
              width: int, height: int) -> list[list[RGB]]:
    """Alpha-stack layers in `order`; opaque pixels simply replace."""
    out: list[list[RGB]] = [[(0, 0, 0)] * width for _ in range(height)]
    for name in order:
        layer = layers[name]
        for py in range(height):
            for px in range(width):
                r, g, b, a = layer[py][px]
                if a == 255:
                    out[py][px] = (r, g, b)
    return out


def moved_scene(scene: Scene, name: str, dx: int, dy: int) -> Scene:
    """A copy of the scene with one shape shifted by (dx, dy)."""
    shapes = []
    for s in scene.shapes:
        if s.name == name:
            shapes.append(Shape(s.name, s.kind, s.colour, s.x + dx, s.y + dy,
                                s.w, s.h, s.r))
        else:
            shapes.append(Shape(s.name, s.kind, s.colour, s.x, s.y, s.w, s.h, s.r))
    return Scene(scene.width, scene.height, scene.background, shapes)


def changed_pixels(a: list[list[RGB]], b: list[list[RGB]]) -> set[tuple[int, int]]:
    out = set()
    for py in range(len(a)):
        for px in range(len(a[0])):
            if a[py][px] != b[py][px]:
                out.add((px, py))
    return out


def demo_scene() -> Scene:
    """40x24 scene: sky, a sun disc, a house rect, a tree disc on top."""
    return Scene(40, 24, (135, 206, 235), [
        Shape("ground", "rect", (80, 160, 80), 0, 18, 40, 6),
        Shape("sun", "disc", (250, 210, 60), 33, 5, r=4),
        Shape("house", "rect", (180, 90, 60), 6, 10, 12, 8),
        Shape("roof", "rect", (120, 50, 40), 5, 8, 14, 3),
        Shape("tree", "disc", (40, 130, 50), 26, 13, r=5),
    ])


def main() -> None:
    scene = demo_scene()
    img = scene.render()
    layers = scene.decompose()
    order = ["background"] + [s.name for s in scene.shapes]
    rebuilt = composite(layers, order, scene.width, scene.height)
    print(f"scene {scene.width}x{scene.height}, shapes: "
          + ", ".join(s.name for s in scene.shapes))
    for name in order:
        n = sum(1 for row in layers[name] for px in row if px[3] == 255)
        print(f"  layer {name:10s} opaque pixels: {n}")
    print(f"recomposite == original render: {rebuilt == img}")
    shape, cut = scene.isolate(12, 14)
    n = sum(1 for row in cut for px in row if px[3] == 255)
    print(f"tap at (12,14) isolated: {shape.name if shape else None} "
          f"({n} visible pixels, rest transparent)")
    shape2, _ = scene.isolate(26, 13)
    print(f"tap at (26,13) isolated: {shape2.name if shape2 else None} "
          f"(tree centre, painted last so fully visible)")
    moved = moved_scene(scene, "tree", -8, 0)
    diff = changed_pixels(img, moved.render())
    allowed = scene.visible_pixels(scene.shapes[-1]) | moved.visible_pixels(moved.shapes[-1])
    print(f"moving tree by (-8,0) changed {len(diff)} pixels, "
          f"all inside old+new tree regions: {diff <= allowed}")


if __name__ == "__main__":
    main()
