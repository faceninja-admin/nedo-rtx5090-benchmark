"""Studio render of NeDO rollouts in Blender 5.2 with Cycles on OptiX.

Run inside Blender, not with a normal Python interpreter::

    blender -b -P scripts/render_studio_cycles.py -- \
        --rollout outputs/bench/breakdancing/rollout.npz \
        --out-dir renders/breakdancing --start 523 --end 732

    # side-by-side of two rollouts of the same scene (e.g. 15 vs 5 iterations)
    blender -b -P scripts/render_studio_cycles.py -- \
        --rollout outputs/bench/breakdancing/rollout.npz \
        --compare outputs/bench/breakdancing_iter5/rollout.npz \
        --out-dir renders/split --start 530 --end 739

Look
----
* Cycles, OptiX GPU, 96 samples, OptiX denoiser, AgX view transform.
* Dark studio: charcoal floor and backdrop with a soft pool of light behind
  the figure.
* Three-point lighting: large soft key from front-left, cooler fill from
  front-right, rim light from behind to separate the silhouette.
* Dark satin mannequin body; each garment layer (component_id) gets its own
  PBR fabric: Principled BSDF with sheen, a fine noise bump for weave, and
  saturated crimson / indigo / gold / teal / cream colours.
* Camera pulled back so the full figure stays in frame, with an optional slow
  orbit.

The script writes one PNG per frame (frame_0001.png ...). Encode with::

    ffmpeg -framerate 30 -i renders/breakdancing/frame_%04d.png \
        -c:v libx264 -pix_fmt yuv420p -crf 16 -movflags +faststart breakdancing.mp4
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

FABRIC_COLORS = [
    (0.42, 0.025, 0.035, 1.0),  # crimson
    (0.035, 0.06, 0.30, 1.0),   # indigo
    (0.62, 0.45, 0.16, 1.0),    # gold
    (0.03, 0.30, 0.30, 1.0),    # teal
    (0.70, 0.66, 0.56, 1.0),    # cream
]
BODY_COLOR = (0.035, 0.037, 0.042, 1.0)


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rollout", type=Path, required=True, help="rollout.npz from infer.py")
    p.add_argument("--compare", type=Path, default=None, help="Second rollout.npz rendered beside the first")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--start", type=int, default=0, help="First saved frame index")
    p.add_argument("--end", type=int, default=None, help="Last saved frame index (exclusive); default: end of rollout")
    p.add_argument("--step", type=int, default=1)
    p.add_argument("--samples", type=int, default=96)
    p.add_argument("--width", type=int, default=1920)
    p.add_argument("--height", type=int, default=1080)
    p.add_argument("--up-axis", choices=("y", "z"), default="y", help="Up axis of the rollout coordinates")
    p.add_argument("--camera-distance", type=float, default=4.6, help="Camera distance in meters")
    p.add_argument("--camera-height", type=float, default=1.1)
    p.add_argument("--focal-length", type=float, default=50.0)
    p.add_argument("--orbit-degrees", type=float, default=0.0, help="Total camera orbit over the rendered range")
    p.add_argument("--exposure", type=float, default=-0.4)
    p.add_argument("--save-blend", type=Path, default=None, help="Also save the assembled .blend scene")
    p.add_argument("--device", choices=("OPTIX", "CUDA", "CPU"), default="OPTIX")
    p.add_argument("--no-denoise", action="store_true", help="Disable denoising")
    return p.parse_args(argv)


def to_blender(v: np.ndarray, up: str) -> np.ndarray:
    # Convert rollout coordinates to Blender's Z-up system.
    if up == "y":
        return np.stack([v[..., 0], -v[..., 2], v[..., 1]], axis=-1)
    return v


def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def principled(name: str):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    return mat, mat.node_tree.nodes.get("Principled BSDF")


def set_input(bsdf, name: str, value) -> None:
    if name in bsdf.inputs:
        bsdf.inputs[name].default_value = value


def fabric_material(name: str, color):
    mat, bsdf = principled(name)
    nt = mat.node_tree
    set_input(bsdf, "Base Color", color)
    set_input(bsdf, "Roughness", 0.62)
    set_input(bsdf, "Specular IOR Level", 0.35)
    set_input(bsdf, "Sheen Weight", 0.6)
    set_input(bsdf, "Sheen Roughness", 0.35)
    set_input(bsdf, "Sheen Tint", tuple(min(1.0, c * 1.4 + 0.1) for c in color[:3]) + (1.0,))
    tex = nt.nodes.new("ShaderNodeTexNoise")
    tex.inputs["Scale"].default_value = 650.0
    tex.inputs["Detail"].default_value = 6.0
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.18
    bump.inputs["Distance"].default_value = 0.0006
    nt.links.new(tex.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def body_material():
    mat, bsdf = principled("Mannequin")
    set_input(bsdf, "Base Color", BODY_COLOR)
    set_input(bsdf, "Roughness", 0.38)
    set_input(bsdf, "Specular IOR Level", 0.5)
    set_input(bsdf, "Coat Weight", 0.25)
    return mat


def floor_material():
    mat, bsdf = principled("StudioFloor")
    set_input(bsdf, "Base Color", (0.018, 0.019, 0.022, 1.0))
    set_input(bsdf, "Roughness", 0.32)
    return mat


def make_mesh_object(name: str, verts: np.ndarray, faces: np.ndarray, material):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts.tolist(), [], faces.astype(np.int64).tolist())
    mesh.update()
    for poly in mesh.polygons:
        poly.use_smooth = True
    obj = bpy.data.objects.new(name, mesh)
    obj.data.materials.append(material)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def assign_face_materials(obj, faces: np.ndarray, comp, n_layers: int) -> None:
    if comp is None:
        return
    face_layer = comp[faces[:, 0]]
    ids = sorted(int(i) for i in np.unique(comp))
    for poly, layer in zip(obj.data.polygons, face_layer):
        poly.material_index = ids.index(int(layer)) % n_layers


class AnimatedMesh:
    # Updates vertex positions per frame.
    def __init__(self, obj, frames: np.ndarray, offset: np.ndarray):
        self.obj = obj
        self.frames = frames
        self.offset = offset

    def set(self, index: int) -> None:
        idx = min(index, self.frames.shape[0] - 1)
        verts = self.frames[idx] + self.offset
        self.obj.data.vertices.foreach_set("co", np.ascontiguousarray(verts, dtype=np.float32).reshape(-1))
        self.obj.data.update()


def look_at(obj, target: Vector) -> None:
    obj.rotation_euler = (target - obj.location).to_track_quat("-Z", "Y").to_euler()


def add_area(name, location, target, size, power, color=(1, 1, 1)):
    light = bpy.data.lights.new(name, type="AREA")
    light.shape = "DISK"
    light.size = size
    light.energy = power
    light.color = color
    obj = bpy.data.objects.new(name, light)
    obj.location = location
    bpy.context.scene.collection.objects.link(obj)
    look_at(obj, target)
    return obj


def build_studio(center: Vector, floor_z: float) -> None:
    bpy.ops.mesh.primitive_plane_add(size=40.0, location=(center.x, center.y, floor_z))
    floor = bpy.context.active_object
    floor.name = "Floor"
    floor.data.materials.append(floor_material())
    bpy.ops.mesh.primitive_plane_add(size=40.0, location=(center.x, center.y + 7.0, floor_z + 20.0),
                                     rotation=(math.radians(90), 0, 0))
    wall = bpy.context.active_object
    wall.name = "Backdrop"
    wall.data.materials.append(floor.data.materials[0])

    world = bpy.data.worlds.new("StudioWorld")
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    bg.inputs["Color"].default_value = (0.01, 0.011, 0.013, 1.0)
    bg.inputs["Strength"].default_value = 1.0
    bpy.context.scene.world = world

    chest = center + Vector((0, 0, 0.2))
    add_area("Key", center + Vector((-3.2, -3.6, 3.2)), chest, 3.0, 1400.0, (1.0, 0.96, 0.90))
    add_area("Fill", center + Vector((3.8, -3.0, 1.4)), chest, 4.0, 450.0, (0.86, 0.91, 1.0))
    add_area("Rim", center + Vector((1.6, 3.6, 3.4)), chest, 2.0, 1800.0)
    spot = bpy.data.lights.new("BackdropGlow", type="SPOT")
    spot.energy = 2500.0
    spot.spot_size = math.radians(70)
    spot.spot_blend = 1.0
    glow = bpy.data.objects.new("BackdropGlow", spot)
    glow.location = center + Vector((0.0, 3.0, 4.0))
    bpy.context.scene.collection.objects.link(glow)
    look_at(glow, Vector((center.x, center.y + 7.0, center.z + 0.6)))


def setup_render(args) -> None:
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = args.samples
    scene.cycles.use_denoising = not args.no_denoise
    if args.device != "CPU":
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = args.device
        prefs.get_devices()
        for d in prefs.devices:
            d.use = d.type == args.device
        scene.cycles.device = "GPU"
    try:
        scene.cycles.denoiser = "OPTIX" if args.device == "OPTIX" else "OPENIMAGEDENOISE"
    except TypeError:
        pass  # fall back to the denoiser Blender picks for this device
    scene.render.resolution_x = args.width
    scene.render.resolution_y = args.height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.fps = 30
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.exposure = args.exposure


def load(path: Path, up: str) -> dict:
    with np.load(path, allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}
    data["positions"] = to_blender(data["positions"], up)
    data["body_positions"] = to_blender(data["body_positions"], up)
    return data


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    clear_scene()
    setup_render(args)

    rollouts = [load(args.rollout, args.up_axis)]
    if args.compare:
        rollouts.append(load(args.compare, args.up_axis))

    spacing = 1.6
    offsets = [np.zeros(3)] if len(rollouts) == 1 else [np.array([-spacing, 0, 0]), np.array([spacing, 0, 0])]

    animated = []
    all_pts = []
    body_mat = body_material()
    for k, (data, offset) in enumerate(zip(rollouts, offsets)):
        comp = data.get("component_id")
        layers = sorted(int(i) for i in np.unique(comp)) if comp is not None else [0]
        cloth = make_mesh_object("Cloth_%d" % k, data["positions"][0] + offset, data["faces"], body_mat)
        cloth.data.materials.clear()
        for j in range(len(layers)):
            cloth.data.materials.append(fabric_material("Fabric_%d_%d" % (k, j), FABRIC_COLORS[(j + 2 * k) % len(FABRIC_COLORS)]))
        assign_face_materials(cloth, data["faces"], comp, len(layers))
        make_mesh_object("Body_%d" % k, data["body_positions"][0] + offset, data["body_faces"], body_mat)
        animated.append(AnimatedMesh(cloth, data["positions"], offset))
        animated.append(AnimatedMesh(bpy.data.objects["Body_%d" % k], data["body_positions"], offset))
        all_pts.append((data["body_positions"] + offset).reshape(-1, 3))

    pts = np.concatenate(all_pts)
    floor_z = float(pts[:, 2].min())
    center = Vector((0.0, float(np.median(pts[:, 1])), floor_z + 0.95))
    build_studio(center, floor_z)

    cam_data = bpy.data.cameras.new("Camera")
    cam_data.lens = args.focal_length
    cam = bpy.data.objects.new("Camera", cam_data)
    bpy.context.scene.collection.objects.link(cam)
    bpy.context.scene.camera = cam

    start = args.start
    end = args.end if args.end is not None else rollouts[0]["positions"].shape[0]
    indices = list(range(start, end, args.step))
    n = max(1, len(indices) - 1)
    distance = args.camera_distance * (1.35 if len(rollouts) == 2 else 1.0)

    for out_i, f in enumerate(indices):
        for a in animated:
            a.set(f)
        angle = math.radians(-90.0 + args.orbit_degrees * out_i / n)
        cam.location = Vector((center.x + distance * math.cos(angle),
                               center.y + distance * math.sin(angle),
                               floor_z + args.camera_height))
        look_at(cam, center)
        bpy.context.scene.render.filepath = str((args.out_dir / ("frame_%04d.png" % (out_i + 1))).resolve())
        bpy.ops.render.render(write_still=True)
        print("rendered saved frame", f, flush=True)

    if args.save_blend:
        bpy.ops.wm.save_as_mainfile(filepath=str(args.save_blend.resolve()))


if __name__ == "__main__":
    main()
