"""Resolve per-view pixel offsets from the current bound mesh surface points."""
import numpy as np

from .arap_deform import control_positions,AnnotationPreflightError
from .camera import project, perspective, rotation


CONTRACT = 'pixel_offset_from_current_projection_v1'


def resolve_pixel_offsets(mesh, controls, moving, cameras):
    """Return internal absolute targets and an audit, without changing geometry.

    Offsets use the original image grid, including for a reused control ID.
    The reference is the exact current surface projection, never the original
    picked raster pixel, which can be on another camera or an earlier revision.
    """
    positions = {c['id']: p for c, p in zip(controls, control_positions(mesh, controls))}
    if not moving or not set(moving) <= set(positions):
        raise ValueError('Unknown or empty pixel-offset control selections')
    targets = {}; audit = [];failures=[]
    for key, rows in moving.items():
        if len(rows) < 2:
            failures.append(dict(control=key,field='targets',reason='Pixel offsets require at least two distinct views'))
        resolved = []; seen = set()
        for row in rows:
            row = row.model_dump() if hasattr(row, 'model_dump') else row
            view = row['view']
            try:
                if view not in cameras or view in seen:
                    raise ValueError('Unknown or repeated pixel-offset view')
                seen.add(view); camera = cameras[view]; point = positions[key]
                offset = np.asarray(row['offset_pixel'], dtype=float)
                if offset.shape != (2,) or not np.isfinite(offset).all():
                    raise ValueError('Pixel offset must be a finite [dx,dy]')
                if perspective(camera):
                    depth = camera['distance'] - rotation(camera)[2] @ (point-np.asarray(camera.get('center', [0.,0.,0.])))
                    if depth <= camera.get('near', .01):
                        raise ValueError('Pixel-offset source lies behind camera/near plane')
                source = project(point[None], camera)[0]
                if not np.isfinite(source).all() or np.any(source < 0) or np.any(source >= camera['size']):
                    raise ValueError('Pixel-offset source outside original image')
                target = source + offset
                if not np.isfinite(target).all() or np.any(target < 0) or np.any(target >= camera['size']):
                    raise ValueError('Pixel-offset target outside original image')
            except ValueError as exc:
                failures.append(dict(control=key,view=view,field='targets.offset_pixel',reason=str(exc)));continue
            resolved.append(dict(view=view, target_pixel=target.tolist()))
            audit.append(dict(id=key, view=view, source_world=point.tolist(),
                              source_pixel=source.tolist(), offset_pixel=offset.tolist(), target_pixel=target.tolist()))
        targets[key] = resolved
    if failures:raise AnnotationPreflightError(failures,['triangulation for invalid targets','solve'])
    return targets, dict(contract=CONTRACT, targets=audit)
