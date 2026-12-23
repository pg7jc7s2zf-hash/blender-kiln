"""A bottle kiln lantern for FDM: one hollow brick shell to stand over an LED tealight.

    blender -b --factory-startup --python examples/print/bottle_kiln.py -- OUT_DIR
    python examples/print/bottle_kiln.py OUT_DIR          # with the bpy module

Writes OUT_DIR/bottle_kiln.stl, in millimetres, base on Z = 0. 1 unit = 1 mm here.
LED tealights only: a flame would soften PLA.
"""
import math
import sys
from pathlib import Path

import bpy  # before bmesh: the bpy module provides it
import bmesh

HEIGHT = 110.0
COURSES = 32                       # brick rows
COURSE = HEIGHT / COURSES
BRICKS = 36                        # per row; halved where the neck gets narrow
WALL = 3.0                         # to the brick face; mortar is cut out of it
MORTAR = 0.6                       # depth of the joints
HALF_JOINT = 0.35                  # half width at the bottom of a joint
RAMP = 0.35                        # sloped side of a joint
BANDS = {11, 17, 23, 30}           # courses replaced by an iron band
BAND_OUT = 1.0


def radius(z):
    """Brick-face radius: a slightly battered hovel, an S-shaped shoulder, a neck."""
    t = min(max((z - 34.0) / 54.0, 0.0), 1.0)
    return 35.0 - 22.0 * t * t * (3 - 2 * t) + 1.0 * max(0.0, (z - 100.0) / 10.0)


def outer_rows():
    """(z, course, kind) up the outside; kind is joint, face or band."""
    rows = [(0.0, 0, "face")]
    for c in range(COURSES):
        z = c * COURSE
        if c in BANDS:
            rows += [(z + 0.1, c, "joint"), (z + 1.8, c, "band"), (z + 2.6, c, "band")]
        else:
            if c:
                rows += [(z + HALF_JOINT, c, "joint"), (z + HALF_JOINT + RAMP, c, "face")]
            rows += [(z + COURSE - HALF_JOINT - RAMP, c, "face")]
            if c < COURSES - 1:
                rows += [(z + COURSE - HALF_JOINT, c, "joint")]
    return rows + [(HEIGHT, COURSES - 1, "face")]


def shell():
    """Closed solid: brick outside, smooth inside, flat ring at the top and the bottom."""
    cells = BRICKS * 2             # half bricks, so that rows can be staggered
    bm = bmesh.new()

    def ring(z, r, offset):
        out = []
        for cell in range(cells):
            a0, step = cell * math.tau / cells, math.tau / cells
            # Narrower joints in the neck, or neighbours cross and the shell cuts itself.
            h = min((HALF_JOINT + RAMP) / r, 0.4 * step)
            g = h * HALF_JOINT / (HALF_JOINT + RAMP)
            for a, joint in ((a0 - g, 1), (a0 + g, 1), (a0 + h, 0),
                             (a0 + step / 2, 0), (a0 + step - h, 0)):
                rr = r + offset(cell, joint)
                out.append(bm.verts.new((rr * math.cos(a), rr * math.sin(a), z)))
        return out

    rings = []
    for z, course, kind in outer_rows():
        r = radius(z)
        every = 2 if r > 21 else 4

        def offset(cell, joint, course=course, kind=kind, every=every):
            if kind == "band":
                return BAND_OUT
            on_joint = joint and (cell + (course % 2) * every // 2) % every == 0
            return -MORTAR if kind == "joint" or on_joint else 0.0

        rings.append(ring(z, r, offset))
    for i in range(45):
        z = HEIGHT * (1 - i / 44)
        rings.append(ring(z, radius(z) - WALL, lambda cell, joint: 0.0))

    n = len(rings[0])
    for a, b in zip(rings, rings[1:] + rings[:1]):
        for k in range(n):
            m = (k + 1) % n
            bm.faces.new((a[k], a[m], b[m], b[k]))
    return to_object(bm, "bottle_kiln")


def arch(width, height, y0, y1, angle, z=0.0, point=1.12):
    """A closed arch prism, its axis pointing outwards at `angle` (degrees)."""
    w = width / 2
    spring = height - w * point
    outline = [(-w, 0.0), (w, 0.0)]
    for i in range(25):
        a = math.pi * i / 24
        outline.append((w * math.cos(a), spring + w * point * math.sin(a)))
    bm = bmesh.new()
    turn = math.radians(angle)
    loops = []
    for y in (y0, y1):
        loops.append([bm.verts.new((y * math.cos(turn) - x * math.sin(turn),
                                    y * math.sin(turn) + x * math.cos(turn), z + h))
                      for x, h in outline])
    n = len(outline)
    bm.faces.new(loops[0])
    bm.faces.new(loops[1])
    for k in range(n):
        m = (k + 1) % n
        bm.faces.new((loops[0][k], loops[0][m], loops[1][m], loops[1][k]))
    return to_object(bm, "arch")


def to_object(bm, name):
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def volume(obj):
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    v = bm.calc_volume()
    bm.free()
    return v


def boolean(obj, tool, operation):
    mod = obj.modifiers.new("b", "BOOLEAN")
    mod.object, mod.operation, mod.solver = tool, operation, "EXACT"
    before = volume(obj)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.modifier_apply(modifier=mod.name)
    bpy.data.objects.remove(tool)
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bad = sum(not e.is_manifold for e in bm.edges)
    bm.free()
    if bad:
        raise SystemExit(f"{operation}: {bad} non-manifold edges")
    # A boolean can return a sealed mesh that has lost the object: none here moves 10 %.
    if abs(volume(obj) / before - 1) > 0.1:
        raise SystemExit(f"{operation}: volume went from {before:.0f} to {volume(obj):.0f} mm3")


def build():
    kiln = shell()
    # Angles sit off the brick grid: cutting exactly on its edges breaks the union.
    openings = [(-88.7, 17.0, 27.0)] + [(a, 11.0, 15.0) for a in (1.3, 91.3, 181.3)]
    for angle, w, h in openings:
        # The back of the frame stays inside the wall, the front stands proud of it.
        boolean(kiln, arch(w + 5, h + 2.5, 32.4, 37.0, angle), "UNION")
    for angle, w, h in openings:
        boolean(kiln, arch(w, h + 1, 20.0, 45.0, angle, z=-1.0), "DIFFERENCE")
    for k in range(4):
        boolean(kiln, arch(5.5, 9.0, 8.0, 45.0, 46.3 + 90 * k, z=45.3), "DIFFERENCE")
    for k in range(4):
        boolean(kiln, arch(3.6, 6.0, 5.0, 45.0, 1.3 + 90 * k, z=66.2), "DIFFERENCE")
    return kiln


def main():
    args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    out = Path(args[0] if args else ".")
    out.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    kiln = build()
    bpy.ops.object.select_all(action="DESELECT")
    kiln.select_set(True)
    path = out / "bottle_kiln.stl"
    bpy.ops.wm.stl_export(filepath=str(path), export_selected_objects=True)
    print(f"{path}: {len(kiln.data.polygons)} faces, "
          + " x ".join(f"{d:.1f}" for d in kiln.dimensions) + " mm")


if __name__ == "__main__":
    main()
