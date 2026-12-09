"""Tests for layer_decompose. Run: python -m pytest test_layer_decompose.py"""
from layer_decompose import (Scene, Shape, composite, changed_pixels,
                             demo_scene, moved_scene)


def test_render_background_only():
    s = Scene(4, 3, (1, 2, 3), [])
    img = s.render()
    assert all(px == (1, 2, 3) for row in img for px in row)


def test_painters_order_later_shape_wins():
    s = Scene(4, 4, (0, 0, 0), [
        Shape("a", "rect", (255, 0, 0), 0, 0, 4, 4),
        Shape("b", "rect", (0, 0, 255), 1, 1, 2, 2),
    ])
    img = s.render()
    assert img[0][0] == (255, 0, 0)
    assert img[1][1] == (0, 0, 255)


def test_tap_selects_topmost():
    scene = demo_scene()
    assert scene.topmost_at(26, 13).name == "tree"
    assert scene.topmost_at(12, 14).name == "house"
    assert scene.topmost_at(0, 0) is None  # bare sky


def test_isolate_background_tap_returns_none():
    scene = demo_scene()
    shape, layer = scene.isolate(0, 0)
    assert shape is None
    assert all(px[3] == 0 for row in layer for px in row)


def test_isolate_cutout_matches_visible_pixels():
    scene = demo_scene()
    house = scene.shapes[2]
    shape, layer = scene.isolate(12, 14)
    assert shape is house
    opaque = {(x, y) for y, row in enumerate(layer)
              for x, px in enumerate(row) if px[3] == 255}
    assert opaque == scene.visible_pixels(house)
    # roof overlaps the house's top rows, so visible < full rect area
    assert len(opaque) < house.w * house.h


def test_decompose_recomposites_exactly():
    scene = demo_scene()
    layers = scene.decompose()
    order = ["background"] + [s.name for s in scene.shapes]
    rebuilt = composite(layers, order, scene.width, scene.height)
    assert rebuilt == scene.render()


def test_layers_partition_the_image():
    scene = demo_scene()
    layers = scene.decompose()
    total = sum(1 for layer in layers.values()
                for row in layer for px in row if px[3] == 255)
    assert total == scene.width * scene.height


def test_disc_geometry():
    d = Shape("d", "disc", (9, 9, 9), 5, 5, r=2)
    assert d.covers(5, 5) and d.covers(7, 5) and d.covers(5, 3)
    assert not d.covers(7, 7)  # diagonal corner is outside r=2


def test_move_layer_changes_only_its_region():
    scene = demo_scene()
    moved = moved_scene(scene, "tree", -8, 0)
    diff = changed_pixels(scene.render(), moved.render())
    tree = scene.shapes[-1]
    allowed = scene.visible_pixels(tree) | moved.visible_pixels(moved.shapes[-1])
    assert diff and diff <= allowed


def test_move_unoccluded_shape_by_zero_changes_nothing():
    scene = demo_scene()
    same = moved_scene(scene, "sun", 0, 0)
    assert changed_pixels(scene.render(), same.render()) == set()
