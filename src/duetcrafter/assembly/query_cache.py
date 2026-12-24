"""Worker-local geometry queries, invalidated by actual vertices and face order.

Each part retains one geometry version. UV/material changes do not invalidate
geometry; translation, deformation and topology edits do. Nothing is serialized
into a frozen run, and a fresh worker safely rebuilds its own Open3D scenes.
"""
import hashlib
import numpy as np
import trimesh
from .geometry import collision_query, ray_scene


class GeometryQueryCache:
    def __init__(self):
        self.parts = {}
        self.builds = dict(collision=0, surface=0, patch=0)

    def _entry(self, part, mesh):
        h = hashlib.sha256()
        for array in (mesh.vertices, mesh.faces):
            h.update(str((array.shape, array.dtype.str)).encode())
            h.update(np.ascontiguousarray(array).view(np.uint8))
        fingerprint = h.digest()
        entry = self.parts.get(part)
        if entry is None or entry['fingerprint'] != fingerprint:
            entry = dict(fingerprint=fingerprint, patches={})
            self.parts[part] = entry
        return entry

    def collision(self, part, mesh):
        entry = self._entry(part, mesh)
        if 'collision' not in entry:
            entry['collision'] = collision_query(mesh, scene_factory=lambda m: self._surface(entry, m))
            self.builds['collision'] += 1
        return entry['collision']

    def _surface(self, entry, mesh):
        if 'surface' not in entry:
            entry['surface'] = ray_scene(mesh)
            self.builds['surface'] += 1
        return entry['surface']

    def surface(self, part, mesh):
        return self._surface(self._entry(part, mesh), mesh)

    def patch(self, part, mesh, faces):
        entry = self._entry(part, mesh)
        ids = np.asarray(faces, dtype=np.int64)
        key = ids.tobytes()
        if key not in entry['patches']:
            entry['patches'][key] = ray_scene(trimesh.Trimesh(mesh.vertices, mesh.faces[ids], process=False))
            self.builds['patch'] += 1
        return entry['patches'][key]
