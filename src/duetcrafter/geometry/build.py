"""Deterministic, editable Python geometry recipes (no generated-code eval)."""
from pathlib import Path
import json
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation
from ..schemas import Primitive
from .postprocess import postprocess_mesh, DEFAULT_FLOATER_AREA_RATIO


def build_recipe(recipe):
    meshes = []
    for item in recipe:
        p = Primitive.model_validate(item)
        if p.kind == 'box':
            mesh = trimesh.creation.box(extents=p.size)
        elif p.kind == 'sphere':
            mesh = trimesh.creation.icosphere(subdivisions=3, radius=p.size[0])
        elif p.kind == 'cylinder':
            mesh = trimesh.creation.cylinder(radius=p.size[0], height=p.size[1], sections=64)
        else:
            mesh = trimesh.creation.torus(major_radius=p.size[0], minor_radius=p.size[1])
        m = np.eye(4)
        m[:3,:3] = Rotation.from_euler('xyz', p.rotation, degrees=True).as_matrix()
        m[:3,3] = p.translation
        mesh.apply_transform(m)
        mesh.visual.vertex_colors = p.color
        meshes.append(mesh)
    return trimesh.util.concatenate(meshes)


def export_recipe(recipe, directory, floater_area_ratio=DEFAULT_FLOATER_AREA_RATIO):
    directory = Path(directory)
    (directory / 'recipe.json').write_text(json.dumps(recipe, indent=2))
    (directory / 'build.py').write_text('''# Rebuild with the duetcrafter package installed.\nfrom pathlib import Path\nimport json\nfrom duetcrafter.geometry.build import export_recipe\nroot = Path(__file__).resolve().parent\n''' + f'export_recipe(json.loads((root / "recipe.json").read_text()), root, {floater_area_ratio!r})\n')
    mesh = build_recipe(recipe)
    mesh.export(directory / 'raw_mesh.glb')
    report = postprocess_mesh(directory / 'raw_mesh.glb', directory / 'mesh.glb', floater_area_ratio)
    (directory / 'postprocess.json').write_text(json.dumps(report, indent=2))
    return directory / 'mesh.glb'
