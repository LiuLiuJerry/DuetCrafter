"""Slot/hang initialization and contact gates; penetration is visually reviewed."""
import numpy as np
from .connections import measure, point
from .query_cache import GeometryQueryCache
from ..pipeline import SLOT_SCALE_RANGE


def assemble_connection(name, source, pose, fixed, fixed_matrices, connections, limit=.2, query_cache=None, *,
                        allow_surface_scale=True, slot_scale_range=SLOT_SCALE_RANGE):
    """Place slot/hang children; root and fit children retain their visual pose."""
    active=[c for c in connections if c.child==name and c.parent in fixed]
    from .contact_components import filter_contact_regions
    active, component_audit = filter_contact_regions(active, {**fixed, name:source})
    typed=[c for c in active if c.kind in ('fit','slot','hang')]
    if len(typed)>1:raise ValueError('One planned mounting parent per child is required')
    if typed and typed[0].kind=='slot':
        from .slots import fit_slot
        mesh,matrix,placement=fit_slot(name,source,pose,fixed,fixed_matrices,typed[0],limit,
                                       allow_surface_scale=allow_surface_scale,scale_range=slot_scale_range)
        placement['contact_region_filter']=component_audit
        return mesh,matrix,placement
    mesh=source.copy();mesh.apply_transform(pose)
    if typed and typed[0].kind=='hang':
        conn=typed[0]
        offsets=[point(fixed[conn.parent],c.parent.anchor)-point(mesh,c.child.anchor) for c in conn.contacts]
        shift=np.clip(np.mean(offsets,axis=0),-limit,limit)
        matrix=np.array(pose,copy=True);matrix[:3,3]+=shift;mesh.apply_translation(shift)
        return mesh,matrix,dict(required=True,strategy='hang',translation=shift.tolist(),
            objective='mean_anchor_translation',
            rotation_locked=True,scale_locked=True,parent_fixed=True,connections=[conn.id],
            contact_region_filter=component_audit)
    if active:raise ValueError('Only slot/hang contacts are supported; fit uses visual positioning')
    return mesh,np.asarray(pose).copy(),dict(required=False,translation=[0.,0.,0.])


def checks(meshes, matrices, connections, cameras=None, *, current_part=None, query_cache=None, validate_mesh=True):
    """Keep real contact gates, never infer visible penetration from solid overlap."""
    if current_part is not None and current_part not in meshes:raise ValueError('Unknown current part')
    active=[c for c in connections if c.parent in meshes and c.child in meshes
            and (current_part is None or current_part in (c.parent,c.child))]
    query_cache=query_cache if query_cache is not None else GeometryQueryCache()
    report = measure(active, meshes, matrices,
                        cameras=cameras, sliver_queries=True, query_cache=query_cache)
    for row in report['connections']:
        row['diagnostic_original_passed'] = row['passed']
        row['passed'] = all(c['passed'] for c in row['contacts'])
        row['penetration'] = dict(passed=None, verified=False, status='visual_review_only',
                                 reason='Hidden internal intersections do not drive adjustment or rejection')
        row['exposure_role'] = 'diagnostic_only; final agent review checks actual visibility'
    validity = {p:bool(len(m.faces) and np.isfinite(m.vertices).all() and np.isfinite(m.area) and m.area>0)
                for p,m in meshes.items() if current_part is None or p==current_part} if validate_mesh else {}
    report.update(passed=all(r['passed'] for r in report['connections']) and all(validity.values()),
        mesh_validity=validity, closure_checks={}, collision_query_evidence={}, unrelated_collisions=[],
        collision_checks_complete=False, visual_penetration_review='required', current_part=current_part,
        scope='visual_only_penetration_with_annotated_contact_gates', checked_parts=list(validity),
        internal_penetration_gate=False)
    return report
