"""Export procedural source and a replay of the final per-part geometry."""
from pathlib import Path
from pprint import pformat
import shutil

import numpy as np
import trimesh

from .storage import sha
from .symmetry import canonical_id


def export_programs(store, graph, destination, parts):
    destination = Path(destination)
    nodes = {node.id: node for node in graph.nodes}
    tasks = store.state()['tasks']
    assembly = {}
    for pid, part in parts.items():
        saved = tasks['assembly_part:' + pid]['result']
        matrix = np.asarray(saved['global_matrix'], dtype=float)
        if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
                or not np.allclose(matrix[3], [0, 0, 0, 1])):
            raise ValueError('Invalid published assembly transform: ' + pid)
        # Preserve accepted ARAP geometry in the placement's local frame. The
        # recorded affine transform can then reproduce the exact final scene.
        mesh = trimesh.load(store.root / saved['mesh'], force='mesh', process=False)
        mesh.apply_transform(np.linalg.inv(matrix))
        folder = Path('parts') / pid
        local = folder / 'assembly_local.glb'
        (destination / folder).mkdir(parents=True, exist_ok=True)
        mesh.export(destination / local)
        part['assembly_mesh'] = str(local)
        assembly[pid] = dict(mesh=str(local), source_mesh=part['mesh'], transform=matrix.tolist())

        owner = canonical_id(graph, pid)
        node = nodes[pid] if nodes[pid].procedural else nodes[owner]
        if not node.procedural:
            continue
        for key, filename in (('script', 'model.py'), ('parameters', 'parameters.json')):
            source = store.root / node.procedural[key]
            if sha(source) != node.procedural[key + '_sha256']:
                raise ValueError('Procedural source changed before publication: ' + pid)
            shutil.copyfile(source, destination / folder / filename)
        part.update(model=str(folder / 'model.py'), parameters=str(folder / 'parameters.json'),
                    program_source=owner)

    write_assembly_script(destination, assembly)


def write_assembly_script(destination, assembly):
    script = '''"""Reassemble final parts with their recorded local-to-world transforms.

Each PARTS entry names its final mesh and local-to-world transform.
Classic assembly_local.glb retains local ARAP edits; source_mesh names the
generated source. Lightweight output meshes may already use world coordinates,
with an identity transform. Do not apply the placement twice.
"""
from pathlib import Path

import numpy as np
import trimesh

PARTS = ''' + pformat(assembly, width=100, sort_dicts=False) + '''


def build():
    root = Path(__file__).resolve().parent
    scene = trimesh.Scene()
    for part_id, record in PARTS.items():
        mesh = trimesh.load(root / record['mesh'], force='mesh', process=False)
        scene.add_geometry(mesh, node_name=part_id, geom_name=part_id,
                           transform=np.asarray(record['transform'], dtype=float))
    return scene


if __name__ == '__main__':
    build().export(Path(__file__).with_name('reassembled.glb'))
'''
    (Path(destination) / 'assemble.py').write_text(script)
