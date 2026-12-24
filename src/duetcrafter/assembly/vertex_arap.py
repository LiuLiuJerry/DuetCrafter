"""Direct mesh-space ARAP controls shared by interactive and scripted assembly."""
from collections.abc import Mapping
import hashlib
import time

import numpy as np

VERTEX_CONTRACT = 'vertex_displacement'


def _vertex_ids(selection, count):
    """Resolve selections before seam welding, in the caller's vertex order."""
    if isinstance(selection, np.ndarray) or np.isscalar(selection):
        ids = np.atleast_1d(selection)
    else:
        ids = np.asarray(list(selection))
    if ids.dtype.kind == 'b':
        if ids.shape != (count,):
            raise ValueError('ARAP masks must have one boolean per vertex')
        return np.flatnonzero(ids)
    if ids.ndim != 1 or (ids.size and (ids.dtype.kind not in 'iu'
                                      or ids.min() < 0 or ids.max() >= count)):
        raise ValueError('Invalid ARAP vertex ID')
    return ids.astype(np.intp, copy=False)


def _offset_goals(points, direction, magnitude):
    axes = np.asarray(direction, dtype=float)
    distances = np.asarray(magnitude, dtype=float)
    if axes.shape not in ((3,), points.shape) or not np.isfinite(axes).all():
        raise ValueError('Expected one finite XYZ direction or one per moving vertex')
    if (distances.shape not in ((), (len(points),)) or not np.isfinite(distances).all()
            or (distances < 0).any()):
        raise ValueError('Expected a nonnegative finite magnitude or one per moving vertex')
    lengths = np.linalg.norm(axes, axis=-1, keepdims=True)
    if (lengths == 0).any() or not np.isfinite(lengths).all():
        raise ValueError('ARAP direction must have a finite nonzero length')
    return points + (axes / lengths) * distances[..., None]


def prepare_vertices(binding, mesh, targets=None, fixed=(), *, moving=None, direction=None, magnitude=None):
    """Bind original vertex IDs to seam-welded targets on the current mesh."""
    start = time.perf_counter()
    vertices = np.asarray(mesh.vertices)
    if targets is not None:
        if any(v is not None for v in (moving, direction, magnitude)):
            raise ValueError('Choose either absolute targets or relative displacement')
        if not isinstance(targets, Mapping) or not targets:
            raise ValueError('ARAP needs a nonempty mapping of vertex IDs to absolute targets')
        handles = _vertex_ids(targets, len(vertices))
        goals = np.asarray(list(targets.values()), dtype=float)
    else:
        if any(v is None for v in (moving, direction, magnitude)):
            raise ValueError('Relative ARAP requires moving, direction and magnitude')
        handles = _vertex_ids(moving, len(vertices))
        goals = _offset_goals(vertices[handles], direction, magnitude)
    if not len(handles):
        raise ValueError('ARAP needs at least one moving vertex')
    if goals.shape != (len(handles), 3) or not np.isfinite(goals).all():
        raise ValueError('Expected finite xyz targets')
    anchors = _vertex_ids(fixed, len(vertices))
    moving_keys = binding.inverse[handles]
    fixed_keys = binding.inverse[anchors]
    if np.intersect1d(moving_keys, fixed_keys).size:
        raise ValueError('ARAP needs disjoint fixed and moving vertices after seam welding')
    keys = np.concatenate((moving_keys, fixed_keys))
    points = np.vstack((goals, vertices[anchors]))
    ids, first, inverse = np.unique(keys, return_index=True, return_inverse=True)
    if len(ids) < 3:
        raise ValueError('ARAP needs at least three distinct constrained positions')
    if not np.allclose(points[first[inverse]], points):
        raise ValueError('Conflicting targets across a UV seam')
    return dict(ids=ids.tolist(), targets=points[first], vertices=vertices[binding.indices],
                geometry_sha256=hashlib.sha256(vertices.tobytes()).hexdigest(),
                control_vertex_mapping=[], lifted_targets=[], lifting_seconds=0.,
                constraint_contract=VERTEX_CONTRACT, constraint_prepare_seconds=time.perf_counter()-start)
