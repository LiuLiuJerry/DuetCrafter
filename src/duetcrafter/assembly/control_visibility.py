"""Part-only nvdiffrast face-ID visibility; no ray casting or scene occluders."""
from collections import OrderedDict
import json
import numpy as np
from .arap_deform import control_positions
from .camera import perspective, project, rotation

_FACE_MAPS = OrderedDict()


def self_visible(mesh, controls, camera, *, face_ids=None):
    """Match each projected control to its actual face in a part-only raster.

    Supplied IDs must come from the same mesh/camera with other parts hidden.
    Subpixel faces without a matching pixel are conservatively not displayed.
    """
    points = control_positions(mesh, controls)
    pixels = project(points, camera)
    visible = np.isfinite(pixels).all(axis=1) & (pixels >= 0).all(axis=1) & (pixels < camera['size']).all(axis=1)
    if perspective(camera):
        depth = camera['distance'] - (points-np.asarray(camera.get('center', [0,0,0]))) @ rotation(camera)[2]
        visible &= (depth >= camera.get('near', .01)) & (depth <= camera.get('far', 1000.))
    if not visible.any():return visible,pixels
    if face_ids is None:
        from ..render.raster import renderer
        rasterizer = renderer()
        scene = rasterizer.prepare({'control_part':mesh},namespace='control_visibility')
        key = (rasterizer,scene['key'],json.dumps(camera,sort_keys=True))
        if key not in _FACE_MAPS:
            _FACE_MAPS[key] = rasterizer.render(scene,camera,identity_only=True)['face_ids']
        _FACE_MAPS.move_to_end(key)
        while len(_FACE_MAPS)>16:_FACE_MAPS.popitem(last=False)
        face_ids = _FACE_MAPS[key]
    if face_ids.shape != tuple(reversed(camera['size'])):
        raise ValueError('Control visibility raster must match the camera pixel grid')
    indices = np.flatnonzero(visible)
    x,y = np.floor(pixels[indices]).astype(int).T
    faces = np.asarray([p['face'] for p in controls])
    visible[indices] &= face_ids[y,x] == faces[indices]
    return visible,pixels
