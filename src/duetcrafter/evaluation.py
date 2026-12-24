"""Mechanical gates are separate from visual acceptance."""
import numpy as np
from PIL import Image
import trimesh
from .geometry.postprocess import MIN_FACE_AREA


def image_check(path, size=None):
    with Image.open(path) as im:
        im.load()
        if im.mode != 'RGBA' or im.getchannel('A').getbbox() is None:
            raise ValueError(f'Expected nonempty RGBA: {path}')
        if size is not None and im.size != (size, size):
            raise ValueError(f'Expected {size}x{size} part image')
        return dict(size=list(im.size), alpha_bbox=list(im.getchannel('A').getbbox()))


def mesh_check(path, textured=False, *, loaded=None):
    mesh = loaded if loaded is not None else trimesh.load(path, force='mesh', process=False)
    if not len(mesh.faces) or not len(mesh.vertices) or not np.isfinite(mesh.vertices).all():
        raise ValueError('Empty/nonfinite mesh')
    if mesh.faces.min() < 0 or mesh.faces.max() >= len(mesh.vertices):
        raise ValueError('Invalid face indices')
    if np.ptp(mesh.vertices, axis=0).max() < 1e-9:
        raise ValueError('Zero extent mesh')
    result = dict(vertices=len(mesh.vertices), faces=len(mesh.faces),
                  watertight=bool(mesh.is_watertight), winding_consistent=bool(mesh.is_winding_consistent),
                  degenerate_faces=int((mesh.area_faces < MIN_FACE_AREA).sum()))
    if result['degenerate_faces']:
        raise ValueError(f'Degenerate triangles: {result}')
    if textured:
        uv = getattr(mesh.visual, 'uv', None)
        mat = getattr(mesh.visual, 'material', None)
        if uv is None or not np.isfinite(uv).all():
            raise ValueError('Missing/invalid UVs')
        for key in ('baseColorTexture', 'metallicRoughnessTexture'):
            tex = getattr(mat, key, None)
            if tex is None:
                raise ValueError(f'Missing {key}')
            result[key] = list(tex.size)
    return result
