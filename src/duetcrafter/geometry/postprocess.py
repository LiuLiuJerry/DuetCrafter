"""Deterministic cleanup of generated part geometry, without altering its source."""
from pathlib import Path

import numpy as np
import trimesh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

# Match the mechanical mesh gate, including numerically zero-area triangles.
MIN_FACE_AREA = 1e-14
DEFAULT_FLOATER_AREA_RATIO = 0.01


def clean_mesh(mesh, floater_area_ratio=DEFAULT_FLOATER_AREA_RATIO):
    """Remove degenerate faces and small disconnected components from a copy.

    Connectivity uses shared positions, including duplicate seam vertices, but
    never welds the actual mesh (UVs, colors and material indices stay intact).
    Components at least `floater_area_ratio` times the largest surface area are
    retained. Zero disables floater removal, not degenerate-face removal.
    """
    if not np.isfinite(floater_area_ratio) or not 0 <= floater_area_ratio <= 1:
        raise ValueError('floater_area_ratio must be between 0 and 1')
    mesh = mesh.copy()
    before = dict(vertices=len(mesh.vertices), faces=len(mesh.faces))
    if not len(mesh.vertices) or not len(mesh.faces) or not np.isfinite(mesh.vertices).all():
        raise ValueError('Empty/nonfinite mesh before postprocessing')
    if mesh.faces.min() < 0 or mesh.faces.max() >= len(mesh.vertices):
        raise ValueError('Invalid face indices before postprocessing')
    areas = mesh.area_faces
    if not np.isfinite(areas).all():
        raise ValueError('Nonfinite triangle areas before postprocessing')
    valid = areas >= MIN_FACE_AREA
    degenerate_faces = int((~valid).sum())
    mesh.update_faces(valid)
    mesh.remove_unreferenced_vertices()
    if not len(mesh.faces):
        raise ValueError('Postprocessing removed all faces (degenerate mesh)')

    _, vertex_ids = np.unique(mesh.vertices, axis=0, return_inverse=True)
    faces = vertex_ids[mesh.faces]
    edges = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    count = int(vertex_ids.max()) + 1
    adjacency = coo_matrix((np.ones(len(edges), dtype=bool), (edges[:, 0], edges[:, 1])),
                           shape=(count, count)).tocsr()
    component_count, labels = connected_components(adjacency, directed=False)
    face_labels = labels[faces[:, 0]]
    component_areas = np.bincount(face_labels, weights=mesh.area_faces, minlength=component_count)
    keep_components = component_areas >= component_areas.max() * floater_area_ratio
    keep_faces = keep_components[face_labels]
    floater_faces = int((~keep_faces).sum())
    mesh.update_faces(keep_faces)
    mesh.remove_unreferenced_vertices()
    report = dict(
        method='shared_position_components_by_surface_area',
        min_face_area=MIN_FACE_AREA, floater_area_ratio=float(floater_area_ratio),
        before=before, after=dict(vertices=len(mesh.vertices), faces=len(mesh.faces)),
        removed_degenerate_faces=degenerate_faces, removed_floater_faces=floater_faces,
        components_before=int(component_count), components_after=int(keep_components.sum()),
        removed_component_areas=component_areas[~keep_components].tolist(),
    )
    return mesh, report


def postprocess_mesh(source, target, floater_area_ratio=DEFAULT_FLOATER_AREA_RATIO):
    """Write a derived GLB; never overwrite an imported or raw generated mesh."""
    source, target = Path(source), Path(target)
    if source.resolve() == target.resolve():
        raise ValueError('Postprocessing requires a separate output path')
    mesh = trimesh.load(source, force='mesh', process=False)
    cleaned, report = clean_mesh(mesh, floater_area_ratio)
    cleaned.export(target)
    return report
