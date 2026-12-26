"""Build the Everest terrain in Blender from everest_data.py's files.

    blender -b --factory-startup --python examples/terrain/everest.py -- DATA_DIR

Writes everest.blend and everest.glb beside the data. 1 unit = 1 km, true vertical scale,
sea level at Z = 0 shifted so that the plinth stands on it. everest_ar.glb is the same block
40 cm wide and lighter, for plugin/tools/glb_to_usdz.py to turn into an iPad or iPhone file.
"""
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix

FLOOR = 4.6                                   # km above sea level: the bottom of the plinth
PEAKS = [("Everest", 8849, 40, 120), ("Lhotse", 8516, 720, -2900),
         ("Lhotse Shar", 8383, 1820, -3220), ("Nuptse", 7861, -3760, -2260),
         ("Changtse", 7543, -980, 4040)]


def material(name, colour, image=None):
    mat = bpy.data.materials.new(name)
    if mat.node_tree is None:
        mat.use_nodes = True
    nodes = mat.node_tree
    shader = next(n for n in nodes.nodes if n.type == "BSDF_PRINCIPLED")
    shader.inputs["Base Color"].default_value = (*colour, 1)
    shader.inputs["Roughness"].default_value = 0.9
    if image:
        tex = nodes.nodes.new("ShaderNodeTexImage")
        tex.image = bpy.data.images.load(str(image))
        tex.image.pack()
        nodes.links.new(tex.outputs["Color"], shader.inputs["Base Color"])
    return mat


def build(folder):
    z = np.load(folder / "heights.npy").astype("f8") / 1000 - FLOOR
    n = len(z)
    axis = np.linspace(-5, 5, n)
    x, y = np.meshgrid(axis, -axis)
    top = np.column_stack([x.ravel(), y.ravel(), z.ravel()])
    idx = np.arange(n * n).reshape(n, n)
    quads = np.stack([idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:], idx[:-1, :-1]], -1).reshape(-1, 4)
    # The plinth: the border, dropped to the floor, then one n-gon underneath.
    rim = np.concatenate([idx[-1, :-1], idx[:0:-1, -1], idx[0, :0:-1], idx[:-1, 0]])
    low = top[rim] * [1, 1, 0]
    a = np.arange(len(rim))
    b = np.roll(a, -1)
    walls = np.stack([n * n + a, n * n + b, rim[b], rim[a]], -1)
    faces = quads.tolist() + walls.tolist() + [(n * n + a[::-1]).tolist()]
    mesh = bpy.data.meshes.new("Everest_terrain")
    mesh.from_pydata(np.vstack([top, low]).tolist(), [], faces)
    if mesh.validate():
        raise SystemExit("the terrain mesh was not valid")

    uv = mesh.uv_layers.new(name="UVMap")
    loops = np.empty(len(mesh.loops), "i4")
    mesh.loops.foreach_get("vertex_index", loops)
    points = np.vstack([top, low])[loops]
    uv.data.foreach_set("uv", ((points[:, :2] + 5) / 10).astype("f4").ravel())
    mesh.materials.append(material("Surface", (1, 1, 1), folder / "surface.jpg"))
    mesh.materials.append(material("Plinth", (0.035, 0.04, 0.05)))
    slot = np.zeros(len(faces), "i4")
    slot[len(quads):] = 1
    mesh.polygons.foreach_set("material_index", slot)
    mesh.polygons.foreach_set("use_smooth", slot == 0)

    obj = bpy.data.objects.new("Everest_terrain", mesh)
    bpy.context.collection.objects.link(obj)
    for name, height, east, north in PEAKS:
        marker = bpy.data.objects.new(f"{name} {height} m", None)
        marker.empty_display_type, marker.empty_display_size = "SINGLE_ARROW", 0.4
        marker.location = (east / 1000, north / 1000, height / 1000 - FLOOR)
        marker.show_name = True
        marker.parent = obj
        bpy.context.collection.objects.link(marker)
    return obj


def main():
    args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    folder = Path(args[0])
    bpy.ops.wm.read_factory_settings(use_empty=True)
    obj = build(folder)
    bpy.ops.wm.save_as_mainfile(filepath=str(folder / "everest.blend"), compress=True)
    bpy.ops.export_scene.gltf(filepath=str(folder / "everest.glb"), export_image_format="JPEG",
                              export_jpeg_quality=88)
    print(f"{len(obj.data.polygons)} faces, " + " x ".join(f"{d:.2f}" for d in obj.dimensions) + " km")

    for marker in list(obj.children):
        bpy.data.objects.remove(marker)
    lighter = obj.modifiers.new("lighter", "DECIMATE")
    lighter.ratio = 0.4
    obj.data.transform(Matrix.Scale(0.04, 4))
    bpy.ops.export_scene.gltf(filepath=str(folder / "everest_ar.glb"), export_apply=True,
                              export_image_format="JPEG", export_jpeg_quality=88)


if __name__ == "__main__":
    main()
