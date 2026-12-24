"""Filter contact patches without modifying source topology or surface bindings."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

CONTRACT = 'largest_contact_component_v1'


def largest_contact_component(mesh, face_ids):
    ids = np.asarray(sorted(set(face_ids)), dtype=np.int64)
    if not len(ids) or ids[0] < 0 or ids[-1] >= len(mesh.faces):
        raise ValueError('Contact region requires valid mesh face IDs')
    # UV seams duplicate vertex indices. Identify exactly coincident positions
    # only in this temporary graph, preserving the original mesh and face IDs.
    _, inverse = np.unique(mesh.triangles[ids].reshape(-1, 3), axis=0, return_inverse=True)
    faces = inverse.reshape(-1, 3)
    edges = np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    owners = np.repeat(np.arange(len(ids)), 3)
    order = np.lexsort((edges[:, 1], edges[:, 0]))
    pairs = np.flatnonzero(np.all(edges[order][1:] == edges[order][:-1], axis=1))
    a, b = owners[order[pairs]], owners[order[pairs + 1]]
    graph = coo_matrix((np.ones(2 * len(a)), (np.r_[a, b], np.r_[b, a])),
                       shape=(len(ids), len(ids)))
    count, labels = connected_components(graph, directed=False)
    areas = np.bincount(labels, weights=mesh.area_faces[ids], minlength=count)
    sizes = np.bincount(labels, minlength=count)
    # Labels follow ascending face IDs; ties retain the lowest original face ID.
    best = max(range(count), key=lambda i: (areas[i], sizes[i], -i))
    kept = ids[labels == best].tolist()
    audit = dict(contract=CONTRACT, connectivity='shared_edge_exact_coincident_positions',
                 selection='surface_area_then_face_count_then_lowest_face_id',
                 component_count=int(count), original_face_count=len(ids), retained_face_count=len(kept),
                 original_area=float(areas.sum()), retained_area=float(areas[best]),
                 removed_faces=ids[labels != best].tolist())
    return kept, audit


def filter_contact_regions(connections, meshes):
    """Filter each named contact endpoint independently, including slot loops."""
    result, audits = [], []
    for original in connections:
        connection = original.model_copy(deep=True)
        for contact in connection.contacts:
            for side in ('parent', 'child'):
                part = getattr(connection, side)
                endpoint = getattr(contact, side)
                original_faces = set(endpoint.region_faces)
                kept, audit = largest_contact_component(meshes[part], endpoint.region_faces)
                keep = set(kept)
                if endpoint.anchor.face not in keep:
                    raise ValueError(f'{connection.id}/{contact.name}/{side}: contact anchor is outside the largest connected region; re-annotate')
                tangent = endpoint.tangent_anchor
                if tangent is not None and tangent.face in original_faces and tangent.face not in keep:
                    raise ValueError(f'{connection.id}/{contact.name}/{side}: contact tangent is on a discarded component; re-annotate')
                endpoint.region_faces = kept
                removed = []
                if connection.slot and connection.slot.contact == contact.name:
                    field = side + '_loop'
                    loop = getattr(connection.slot, field)
                    removed = [dict(index=i, **pick.model_dump()) for i, pick in enumerate(loop) if pick.face not in keep]
                    setattr(connection.slot, field, [pick for pick in loop if pick.face in keep])
                audits.append(dict(connection=connection.id, contact=contact.name, side=side, part=part,
                                   **audit, removed_boundary_points=removed))
        result.append(connection)
    return result, audits
