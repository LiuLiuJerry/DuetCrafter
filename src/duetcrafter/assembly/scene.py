"""Reference-coordinate assembly with explicit reversible visibility and soft contacts."""
import copy
from pathlib import Path
import numpy as np
import trimesh
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from ..harness.storage import write


def fit_transform(mesh, part, image_size):
    if part.transform is not None:
        return np.array(part.transform, dtype=float)
    w, h = image_size
    unit = max(w, h) / 2
    x0, y0, x1, y1 = part.bbox
    rotation = Rotation.from_euler('xyz', part.rotation, degrees=True).as_matrix()
    vertices = mesh.vertices @ rotation.T
    extent = np.maximum(np.ptp(vertices, axis=0), 1e-8)
    scale = np.sqrt((x1-x0)*(y1-y0)/(extent[0]*extent[1])) / unit
    center = (vertices.min(0) + vertices.max(0)) / 2
    m = np.eye(4)
    m[:3,:3] = rotation * scale
    m[:3,3] = [(x0+x1-w)/2/unit, (h-y0-y1)/2/unit, part.depth]
    m[:3,3] -= center * scale
    return m


def visible_mask(mesh, part, image_size):
    if not part.visible_regions:
        return np.ones(len(mesh.faces), dtype=bool)
    w, h = image_size
    unit = max(w, h)/2
    c = mesh.triangles_center
    u, v = (c[:,0]*unit+w/2)/w, (h/2-c[:,1]*unit)/h
    keep = np.zeros(len(c), dtype=bool)
    for x0,y0,x1,y1 in part.visible_regions:
        keep |= (u>=x0)&(u<=x1)&(v>=y0)&(v<=y1)
    return keep


def _hide(mesh):
    if mesh.visual.kind != 'texture':
        color = [190,190,190,0]
        material = trimesh.visual.material.PBRMaterial(baseColorFactor=color, alphaMode='BLEND')
        mesh.visual = trimesh.visual.TextureVisuals(uv=np.zeros((len(mesh.vertices),2)), material=material)
    else:
        mesh.visual.material = copy.deepcopy(mesh.visual.material)
        color = mesh.visual.material.baseColorFactor
        color = [255,255,255,0] if color is None else list(color[:3]) + [0]
        mesh.visual.material.baseColorFactor = color
        mesh.visual.material.alphaMode = 'BLEND'
    return mesh


def assemble(spec, sources, out, *, loaded=None, encoder=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    parts = {p.id: p for p in spec.parts}
    meshes, matrices, warnings, contacts = {}, {}, [], []
    for part in spec.parts:
        mesh = loaded[part.id].copy() if loaded is not None else trimesh.load(sources[part.id], force='mesh', process=False)
        m = fit_transform(mesh, part, spec.image_size)
        matrices[part.id] = m
        mesh.apply_transform(m)
        meshes[part.id] = mesh
        singular = np.linalg.svd(m[:3,:3], compute_uv=False)
        if singular.max()/singular.min() > spec.policy.max_axis_ratio:
            warnings.append(f'{part.id}: anisotropic scale exceeds preferred ratio')
    # Deterministic coarse depth fitting. Explicit accepted transforms remain frozen.
    for relation in spec.relations:
        if relation.kind != 'attached_to' or relation.anchor_uv is None:
            continue
        child, parent = meshes[relation.source], meshes[relation.target]
        w,h = spec.image_size
        unit = max(w,h)/2
        anchor = [(relation.anchor_uv[0]-w/2)/unit, (h/2-relation.anchor_uv[1])/unit]
        ci = cKDTree(child.vertices[:,:2]).query(anchor, k=min(32,len(child.vertices)))[1]
        pi = cKDTree(parent.vertices[:,:2]).query(anchor, k=min(32,len(parent.vertices)))[1]
        dz = float(np.max(parent.vertices[pi,2]) - np.min(child.vertices[ci,2]))
        applied = parts[relation.source].transform is None
        if applied:
            child.apply_translation([0,0,dz])
            matrices[relation.source][2,3] += dz
        contacts.append(dict(source=relation.source, target=relation.target, proposed_depth_shift=dz,
                             applied=applied, method='nearest projected vertices; coarse surface estimate'))
    scene, full = trimesh.Scene(), trimesh.Scene()
    visible, records = [], []
    for part_id in reversed(spec.decomposition_order):
        part, mesh = parts[part_id], meshes[part_id]
        full.add_geometry(mesh.copy(), node_name=part_id, geom_name=part_id)
        keep = visible_mask(mesh, part, spec.image_size)
        groups = []
        for label, mask, hidden in [('visible', keep, False), ('covered', ~keep, True)]:
            if not mask.any():
                continue
            group = mesh.submesh([np.flatnonzero(mask)], append=True, repair=False)
            if hidden:
                _hide(group)
            else:
                visible.append((part_id, group))
            scene.add_geometry(group, node_name=part_id+'_'+label, geom_name=part_id+'_'+label)
            groups.append(len(group.faces))
        if sum(groups) != len(mesh.faces):
            raise ValueError('Assembly lost source faces')
        records.append(dict(part=part_id, transform=matrices[part_id].tolist(), faces=len(mesh.faces), group_faces=groups))
    # Keep independently selectable root nodes, including reversible covered
    # groups, rather than wrapping all parts in one shared scene parent.
    from .grouped_export import independent_roots
    if encoder is None:
        from ..harness.mesh_artifacts import TextureEncoder
        encoder=TextureEncoder()
    (out/'assembled.glb').write_bytes(independent_roots(encoder.encode(scene))[0])
    (out/'assembled_full.glb').write_bytes(independent_roots(encoder.encode(full))[0])
    reloaded = trimesh.load(out/'assembled.glb', force='scene', process=False)
    if sum(len(m.faces) for m in reloaded.geometry.values()) != sum(r['faces'] for r in records):
        raise ValueError('Export changed face count')
    write(out/'transforms.json', records)
    report = dict(parts=len(records), faces=sum(r['faces'] for r in records), warnings=warnings,
                  contacts=contacts, collision_check='not_verified; no global no-intersection constraint',
                  visibility='Covered faces retained as transparent material groups; full version exported',
                  coordinate_system='x right, y up, z toward camera; longest image side spans [-1,1]')
    write(out/'assembly_report.json', report)
    return visible, report
