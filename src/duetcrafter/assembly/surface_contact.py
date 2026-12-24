"""Contact existence on original annotated triangles, without volume queries.

Float64 vertex/face, edge/face and edge/edge tests cover transverse crossings,
coplanar overlaps and tangencies. AABB overlap is only a broad phase. Neither
centroid sampling nor containment inside the other closed mesh proves contact.
"""
import numpy as np
import trimesh
from scipy.spatial import cKDTree


def _triangle_contacts(a, b, tolerance):
    """Return one pair of surface witnesses for corresponding triangle pairs."""
    def witness(p, q, valid=None):
        near = np.linalg.norm(p - q, axis=1) <= tolerance
        if valid is not None:
            near &= valid
        ids = np.flatnonzero(near)
        if len(ids):
            i = int(ids[0])
            return i, p[i], q[i]

    # Vertex-on-face also covers containment of coplanar triangles and
    # overlapping parallel edges, including degenerate edges.
    for source, target, reverse in ((a, b, False), (b, a, True)):
        for k in range(3):
            p = source[:, k]
            q = trimesh.triangles.closest_point(target, p)
            hit = witness(q, p) if reverse else witness(p, q)
            if hit is not None:
                return hit
        normal = np.cross(target[:, 1] - target[:, 0], target[:, 2] - target[:, 0])
        normal /= np.maximum(np.linalg.norm(normal, axis=1)[:, None], np.finfo(float).tiny)
        for k in range(3):
            start = source[:, k]
            delta = source[:, (k + 1) % 3] - start
            denominator = np.einsum('ij,ij->i', delta, normal)
            numerator = np.einsum('ij,ij->i', target[:, 0] - start, normal)
            t = np.zeros(len(a))
            nonparallel = np.abs(denominator) > np.finfo(float).eps * np.linalg.norm(delta, axis=1) * 16
            np.divide(numerator, denominator, out=t, where=nonparallel)
            valid = nonparallel & (t >= 0) & (t <= 1)
            p = start + np.clip(t, 0, 1)[:, None] * delta
            q = trimesh.triangles.closest_point(target, p)
            hit = witness(q, p, valid) if reverse else witness(p, q, valid)
            if hit is not None:
                return hit

    # Interior edge/edge closest points cover coplanar crossings with no
    # contained vertex, and near tangencies within roundoff tolerance.
    for i in range(3):
        p = a[:, i]; u = a[:, (i + 1) % 3] - p
        uu = np.einsum('ij,ij->i', u, u)
        for j in range(3):
            q = b[:, j]; v = b[:, (j + 1) % 3] - q; w = p - q
            vv = np.einsum('ij,ij->i', v, v)
            uv = np.einsum('ij,ij->i', u, v)
            uw = np.einsum('ij,ij->i', u, w)
            vw = np.einsum('ij,ij->i', v, w)
            # Cross product avoids cancellation for nearly parallel edges.
            cross = np.cross(u, v)
            den = np.einsum('ij,ij->i', cross, cross)
            good = den > np.finfo(float).eps ** 2 * uu * vv
            s = np.zeros(len(a)); t = np.zeros(len(a))
            np.divide(uv * vw - vv * uw, den, out=s, where=good)
            np.divide(uu * vw - uv * uw, den, out=t, where=good)
            valid = good & (s >= 0) & (s <= 1) & (t >= 0) & (t <= 1)
            hit = witness(p + s[:, None] * u, q + t[:, None] * v, valid)
            if hit is not None:
                return hit
    return None


def surface_contact(parent, parent_faces, child, child_faces):
    """Exhaustive broad-phase search, stopping only on a verified contact."""
    parent_ids = np.unique(np.asarray(parent_faces, dtype=int))
    child_ids = np.unique(np.asarray(child_faces, dtype=int))
    a = np.asarray(parent.triangles[parent_ids], dtype=float)
    b = np.asarray(child.triangles[child_ids], dtype=float)
    if not len(a) or not len(b) or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Contact requires two nonempty finite actual surface patches')
    scale = max(np.linalg.norm(np.ptp(x.reshape(-1, 3), axis=0)) for x in (a, b))
    magnitude = max(float(np.abs(a).max()), float(np.abs(b).max()), scale)
    tolerance = max(scale * 1e-8, magnitude * np.finfo(float).eps * 64, np.finfo(float).tiny)
    report = dict(passed=False, contact_exists=False, verified=True,
                  numerical_tolerance=float(tolerance), witness=None,
                  method='annotated_triangle_contact_v1', tested_triangle_pairs=0)
    lower, upper = a.min(axis=1), a.max(axis=1)
    centers = (lower + upper) * .5
    radius = float(np.linalg.norm((upper - lower) * .5, axis=1).max())
    tree = cKDTree(centers)
    for index, triangle in enumerate(b):
        lo, hi = triangle.min(0), triangle.max(0)
        # Bounding spheres conservatively find candidates; AABBs prune them.
        candidates = np.asarray(tree.query_ball_point((lo + hi) * .5,
            radius + np.linalg.norm((hi - lo) * .5) + tolerance * 2), dtype=int)
        keep = np.all(lower[candidates] <= hi + tolerance, axis=1) & np.all(upper[candidates] >= lo - tolerance, axis=1)
        candidates = np.sort(candidates[keep])
        for start in range(0, len(candidates), 2048):
            ids = np.asarray(candidates[start:start + 2048], dtype=int)
            other = np.broadcast_to(triangle, (len(ids), 3, 3))
            hit = _triangle_contacts(a[ids], other, tolerance)
            report['tested_triangle_pairs'] += len(ids)
            if hit is not None:
                i, p, q = hit
                report.update(passed=True, contact_exists=True, witness=dict(
                    parent_face=int(parent_ids[ids[i]]), child_face=int(child_ids[index]),
                    parent_point=p.tolist(), child_point=q.tolist(),
                    separation=float(np.linalg.norm(p - q))))
                return report
    return report
