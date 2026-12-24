"""Bind lightweight annotations to the actual isolated mesh and its four render cameras."""
import hashlib
from pathlib import Path

import numpy as np

from ..assembly.arap_deform import resolve_controls
from ..assembly.landmark_pose import render_four, source_cameras
from ..assembly.pixel_offsets import resolve_pixel_offsets
from ..harness.storage import digest, sha
from ..multiview import VIEWS


def _fingerprint(mesh, views):
    return digest(dict(geometry=[hashlib.sha256(np.ascontiguousarray(a)).hexdigest()
                                 for a in (mesh.vertices, mesh.faces)],
                       cameras=views['cameras'], surfaces={k:sha(p) for k,p in views['surface_maps'].items()}))


def render_arap_views(mesh, directory, size=640):
    """Save clean full-resolution images and retain their exact surface bindings."""
    directory = Path(directory).resolve()
    views = render_four({'part':mesh}, source_cameras(mesh, size), directory, size, save_maps=True)
    views['surface_maps'] = {v:str(directory/f'{v}_surface.npz') for v in VIEWS}
    views['fingerprint'] = _fingerprint(mesh, views)
    return views


def prepare_annotations(binding, mesh, views, annotations):
    from ..harness.single_arap import ArapControl
    if not views or not annotations or views.get('fingerprint') != _fingerprint(mesh, views):
        raise ValueError('Supply annotations and current arap.render views for this mesh')
    points = [ArapControl.model_validate(row) for row in annotations]
    if any(p.source_view is None or p.source_pixel is None or p.feature is None for p in points):
        raise ValueError('Each annotation requires source_view, source_pixel and feature')
    controls = resolve_controls(mesh, points, views)
    cameras = views['cameras']
    moving = {p.id:p.targets for p in points if p.mode == 'moving'}
    fixed = [p.id for p in points if p.mode == 'fixed']
    targets, _ = resolve_pixel_offsets(mesh, controls, moving, cameras)
    local = {v:dict(size=c['size'], scale=[1,1], crop_box=[0,0,*c['size']]) for v,c in cameras.items()}
    return binding.prepare_constraints(mesh, controls, targets, fixed, local, cameras)
