"""Blender-only worker; no harness dependencies or model imports.

Adapted from the user's figures/render_teaser.py softbox/Cycles setup.
"""
import hashlib
import json
import math
from pathlib import Path
import sys
import time


def checksum(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def configure_gpu(bpy, *, device_index=None):
    """Enable an available Cycles GPU backend without allowing CPU rendering."""
    if device_index is not None and device_index < 0:
        raise ValueError('Cycles GPU device index must be nonnegative')
    preferences = bpy.context.preferences.addons['cycles'].preferences
    failures = []
    for backend in ('OPTIX', 'CUDA', 'HIP', 'ONEAPI', 'METAL'):
        try:
            preferences.compute_device_type = backend
            preferences.get_devices()
        except (TypeError, ValueError, RuntimeError) as exc:
            failures.append(f'{backend}: {exc}')
            continue
        devices = [device for device in preferences.devices if device.type == backend]
        if not devices:
            failures.append(f'{backend}: no GPU devices')
            continue
        if device_index is not None:
            if device_index >= len(devices):
                raise ValueError(f'Cycles GPU index {device_index} is unavailable for {backend}: {len(devices)} devices')
            devices = [devices[device_index]]
        selected = {device.id for device in devices}
        for device in preferences.devices:
            device.use = device.type == backend and device.id in selected
        return dict(backend=backend, devices=[dict(name=d.name, type=d.type, id=d.id) for d in devices])
    raise RuntimeError('Final rendering requires a Cycles GPU; ' + '; '.join(failures))


def main(job_path):
    import bpy
    from mathutils import Matrix, Vector

    started = time.monotonic()
    job = json.loads(Path(job_path).read_text())
    out = Path(job['output'])
    gpu = configure_gpu(bpy)
    print('CYCLES_GPU ' + json.dumps(gpu), flush=True)
    if checksum(job['source']) != job['source_sha256']:
        raise ValueError('Assembly source hash mismatch')
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete(use_global=False)
    bpy.ops.import_scene.gltf(filepath=job['source'])
    objects = [o for o in bpy.context.scene.objects if o.type == 'MESH']
    # Snapshot world matrices first so parent/child hierarchies are never rotated twice.
    worlds = {o.name: o.matrix_world.copy() for o in objects}
    parts = {}
    for obj in objects:
        obj.parent = None
        obj.matrix_world = Matrix.Rotation(-math.pi/2, 4, 'X') @ worlds[obj.name]
        if obj.name.endswith('_covered'):
            obj.hide_render = True
            continue
        pid = obj.name.removesuffix('_visible')
        if pid not in job['colors']['parts']:
            raise ValueError(f'Imported mesh has no planned part color: {obj.name}')
        parts[obj.name] = (pid, obj)
        # Material slots can be shared by imported instances. Isolate only material
        # storage, retaining vertex/face/UV data and polygon material indices.
        if obj.data.users > 1:
            obj.data = obj.data.copy()
    if not parts:
        raise ValueError('No visible assembly meshes')
    bpy.context.view_layer.update()
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    scene.cycles.device = 'GPU'
    scene.cycles.samples = job['settings']['samples']
    scene.cycles.seed = 0
    scene.cycles.use_denoising = True
    scene.render.resolution_percentage = 100
    scene.render.resolution_x = scene.render.resolution_y = job['settings']['size']
    scene.render.image_settings.file_format = 'PNG'
    scene.render.image_settings.color_mode = 'RGBA'
    scene.render.film_transparent = True
    scene.world.use_nodes = True
    background = scene.world.node_tree.nodes['Background']
    background.inputs['Color'].default_value = (1, 1, 1, 1)
    background.inputs['Strength'].default_value = .45
    scene.view_settings.view_transform = 'AgX'
    scene.view_settings.look = 'AgX - Medium High Contrast'

    def material(name, linear_rgb):
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        bsdf = mat.node_tree.nodes['Principled BSDF']
        bsdf.inputs['Base Color'].default_value = (*linear_rgb, 1)
        bsdf.inputs['Roughness'].default_value = .65
        return mat

    def linear(channel):
        c = channel/255
        return c/12.92 if c <= .04045 else ((c+.055)/1.055)**2.4

    clay = material('Final | Neutral Clay', (.42, .45, .50))
    style = job['colors'].get('procedural_style', {})
    procedural_parts = {pid for pid, row in job['colors']['parts'].items()
                        if row.get('render_style') == 'white_triangles_black_wire'}
    procedural = material('Final | Procedural White Triangles + Black Wire', (1, 1, 1))
    nodes, links = procedural.node_tree.nodes, procedural.node_tree.links
    wire = nodes.new('ShaderNodeWireframe')
    wire.use_pixel_size = True
    wire.inputs['Size'].default_value = style.get('wire_width_pixels', 1.0)
    black = nodes.new('ShaderNodeEmission')
    black.inputs['Color'].default_value = (0, 0, 0, 1)
    mix = nodes.new('ShaderNodeMixShader')
    links.new(wire.outputs['Fac'], mix.inputs[0])
    links.new(nodes['Principled BSDF'].outputs['BSDF'], mix.inputs[1])
    links.new(black.outputs[0], mix.inputs[2])
    links.new(mix.outputs[0], nodes['Material Output'].inputs['Surface'])
    geometry = nodes.new('ShaderNodeNewGeometry')
    links.new(geometry.outputs['True Normal'], nodes['Principled BSDF'].inputs['Normal'])
    colors = {pid: material('Final | '+pid, tuple(map(linear, row['rgb'])))
              for pid, row in job['colors']['parts'].items()}
    original = {}
    for name, (_, obj) in parts.items():
        if not obj.data.materials:
            obj.data.materials.append(material('Final | Untextured', (.8, .8, .8)))
        original[name] = list(obj.data.materials)
    points = [o.matrix_world @ Vector(v) for _, o in parts.values() for v in o.bound_box]
    low = Vector(tuple(min(p[i] for p in points) for i in range(3)))
    high = Vector(tuple(max(p[i] for p in points) for i in range(3)))
    target = (low+high)*.5
    radius = (high-low).length*.5
    if not math.isfinite(radius) or radius <= 0:
        raise ValueError('Invalid assembly bounds')
    directions = dict(front=(0, 0, 1), back=(0, 0, -1), left=(-1, 0, 0), right=(1, 0, 0),
        hero=(math.sin(math.radians(8)), .065, math.cos(math.radians(8))))
    frames = {}
    span = 0
    for view in job['views']:
        back = Vector(directions[view]).normalized()
        right = Vector((0, 1, 0)).cross(back).normalized()
        up = back.cross(right)
        frames[view] = (right, up, back)
        span = max(span, *(2*abs((p-target).dot(axis)) for p in points for axis in (right, up)))
    ortho_scale = span*1.12
    camera = bpy.data.cameras.new('Final Camera')
    camera.type = 'ORTHO'
    camera.ortho_scale = ortho_scale
    camera.clip_start, camera.clip_end = radius*.001, radius*100
    cam = bpy.data.objects.new(camera.name, camera)
    scene.collection.objects.link(cam)
    scene.camera = cam
    lights = []
    for i, power in enumerate((120, 65, 95)):
        light = bpy.data.lights.new(f'Final Softbox {i}', 'AREA')
        light.energy, light.shape, light.size = power*radius**2, 'DISK', 3.5*radius
        obj = bpy.data.objects.new(light.name, light)
        scene.collection.objects.link(obj)
        lights.append(obj)
    progress = dict(fingerprint=job['fingerprint'], images=dict(job['completed']))
    metadata = dict(fingerprint=job['fingerprint'], source_sha256=job['source_sha256'],
        blender_version=bpy.app.version_string, renderer=f"Cycles {gpu['backend']} GPU",
        gpu=gpu, samples=scene.cycles.samples,
        bounds=[list(low), list(high)], parts={name: pid for name, (pid, _) in parts.items()},
        procedural_parts=sorted(procedural_parts & {pid for pid, _ in parts.values()}), procedural_style=style,
        cameras={}, images={}, geometry_policy='Original assembly geometry, UVs and transforms; coordinate conversion only')
    for view, (right, up, back) in frames.items():
        cam.location = target+back*radius*7
        cam.rotation_euler = Matrix((right, up, back)).transposed().to_euler()
        for light, delta in zip(lights, (back*3-right*2+up*3, back*2+right*3+up, -back*3+right+up*3)):
            light.location = target+delta*radius
            light.rotation_euler = (target-light.location).to_track_quat('-Z', 'Y').to_euler()
        bpy.context.view_layer.update()
        metadata['cameras'][view] = dict(position=list(cam.location), target=list(target),
            matrix_world=[list(row) for row in cam.matrix_world], ortho_scale=ortho_scale,
            size=[scene.render.resolution_x, scene.render.resolution_y])
        for mode in job['modes']:
            for name, (pid, obj) in parts.items():
                # Replace slots in place: clearing slots can reset polygon indices
                # and corrupt multi-material texture restoration on later views.
                for i, mat in enumerate(original[name]):
                    if pid in procedural_parts and mode in style.get('modes', []):
                        obj.data.materials[i] = procedural
                    else:
                        obj.data.materials[i] = mat if mode == 'textured' else colors[pid] if mode == 'part_colored' else clay
            filename = f'assembly_{mode}_{view}.png'
            reused = filename in job['completed']
            if not reused:
                scene.render.filepath = str(out/filename)
                bpy.ops.render.render(write_still=True)
                progress['images'][filename] = checksum(out/filename)
                save(out/'blender_progress.json', progress)
            metadata['images'][filename] = dict(sha256=progress['images'][filename], reused=reused)
    if checksum(job['source']) != job['source_sha256']:
        raise ValueError('Assembly source changed during rendering')
    metadata['elapsed_seconds'] = time.monotonic()-started
    save(out/'blender_metadata.json', metadata)


if __name__ == '__main__':
    main(sys.argv[sys.argv.index('--')+1])
