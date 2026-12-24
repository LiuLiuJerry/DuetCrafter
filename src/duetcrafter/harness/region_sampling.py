"""Deterministic surface sampling from agent regions and multi-view motion anchors.

This module never detects penetration or chooses semantic attachment surfaces.
"""
import numpy as np
from scipy.ndimage import distance_transform_edt

from ..assembly.camera import project, lift_pixels
from .deformation_control_plan import (
    CONTRACT, CoveragePolicy, DeformationControlPlan, PlanValidationError,
    annotation_image_errors, polygon_mask,
)
from .storage import digest


def _cells(mask, spacing):
    """One actual surface pixel near each occupied cell's centroid."""
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return
    x0, y0 = int(xs.min()), int(ys.min())
    for y in np.arange(y0, ys.max()+1, spacing):
        for x in np.arange(x0, xs.max()+1, spacing):
            yy, xx = np.nonzero(mask[int(y):int(y+spacing), int(x):int(x+spacing)])
            if not len(xx):
                continue
            xx, yy = xx+int(x), yy+int(y)
            order = np.argsort((xx-xx.mean())**2+(yy-yy.mean())**2, kind='stable')
            yield [(int(xx[i]), int(yy[i])) for i in order]


def sample_plan(plan, *, mesh, surface_maps, cameras, scene_sizes, existing):
    sizes = {v:c['size'] for v,c in cameras.items()}
    failures = annotation_image_errors(plan, sizes, scene_sizes)
    for motion in plan.motions:
        for i, anchor in enumerate(motion.anchors):
            if anchor.source_view not in surface_maps or any(t.view not in cameras for t in anchor.targets):
                failures.append(dict(region=motion.region_id, anchor=i, reason='Unknown motion-anchor view'))
    if failures:
        raise PlanValidationError(dict(annotation_valid=False, failures=failures, solve_reserved=False))
    maps = {}
    for view, path in surface_maps.items():
        with np.load(path) as data:
            maps[view] = {k:data[k] for k in ('face_ids','barycentric')}

    def point(view, pixel):
        xy = np.asarray(pixel, float)
        if xy.shape != (2,) or not np.isfinite(xy).all() or np.any(xy<0) or np.any(xy>=sizes[view]):
            raise ValueError('Motion-anchor source outside original image')
        x,y = np.floor(xy).astype(int); data = maps[view]
        face = int(data['face_ids'][y,x]); bary = data['barycentric'][y,x].astype(float)
        if face<0 or face>=len(mesh.faces) or not np.isfinite(bary).all() or np.min(bary)<-1e-5 or abs(bary.sum()-1)>1e-3:
            raise ValueError('Motion anchor must hit an actual target surface')
        bary /= bary.sum()
        pos = bary @ mesh.triangles[face]
        triangle = mesh.faces[face]
        vertex = int(triangle[np.argmin(np.linalg.norm(mesh.vertices[triangle]-pos,axis=1))])
        return pos, tuple(np.asarray(mesh.vertices[vertex]).tolist())

    region_masks = {}; core_masks = {}
    for region in plan.regions:
        for patch in region.target_patches:
            mask = polygon_mask(patch.polygon,sizes[patch.view]) & (maps[patch.view]['face_ids']>=0)
            region_masks[(region.id,patch.id)] = mask
            if patch.role=='core' and region.verdict=='visible_penetration':
                key=(region.id,patch.view)
                core_masks[key] = core_masks.get(key,np.zeros_like(mask)) | mask
    motions={m.region_id:m for m in plan.motions}; motion_data={}; audit=[]
    diagonal=float(np.linalg.norm(mesh.extents)); limit=.08*diagonal
    for region in plan.regions:
        if region.verdict!='visible_penetration':
            continue
        positions=[]; deltas=[]; views=set()
        for i,anchor in enumerate(motions[region.id].anchors):
            try:
                pos,_=point(anchor.source_view,anchor.source_pixel)
                # Anchor must identify the same agent-selected core, not another shell.
                masks=[region_masks[(region.id,p.id)] for p in region.target_patches if p.view==anchor.source_view and p.role=='core']
                x,y=np.floor(anchor.source_pixel).astype(int)
                if not any(mask[y,x] for mask in masks):
                    raise ValueError('Motion anchor must lie inside its confirmed core patch')
                targets=[]
                for target in anchor.targets:
                    pixel=project([pos],cameras[target.view])[0]+target.offset_pixel
                    if not np.isfinite(pixel).all() or np.any(pixel<0) or np.any(pixel>=sizes[target.view]):
                        raise ValueError('Motion-anchor target outside unchanged original view')
                    targets.append(dict(view=target.view,target_pixel=pixel.tolist()))
                    views.add(target.view)
                goal,error=lift_pixels(targets,cameras,8.)
                positions.append(pos); deltas.append(goal-pos)
                audit.append(dict(region=region.id,anchor=i,reprojection_rmse=error))
            except ValueError as exc:
                failures.append(dict(region=region.id,anchor=i,reason=str(exc)))
        if len(positions)!=len(motions[region.id].anchors):
            continue
        positions=np.asarray(positions);deltas=np.asarray(deltas)
        for i in range(len(positions)):
            for j in range(i):
                lengths=np.linalg.norm(deltas[[i,j]],axis=1)
                if (min(lengths)>1e-9 and np.linalg.norm(positions[i]-positions[j])<diagonal*.15
                        and deltas[i]@deltas[j]<-.25*np.prod(lengths)):
                    failures.append(dict(region=region.id,anchors=[j,i],reason='Nearby motion anchors point in conflicting directions; split or revise the region'))
        maximum=float(np.linalg.norm(deltas,axis=1).max())
        scale=min(1.,limit/maximum) if maximum>0 else 1.
        motion_data[region.id]=(positions,deltas*scale,sorted(views))
        audit.append(dict(region=region.id,trust_step_scale=scale,max_requested_displacement=maximum,max_step_displacement=limit))
    if failures:
        raise PlanValidationError(dict(annotation_valid=False,failures=failures,solve_reserved=False))
    controls=[]; used={}; prefix='sample_'+digest(plan.model_dump())[:16]
    policy=CoveragePolicy()
    def add(view,mask,spacing,*,region=None,weight=None,protection=None):
        for pixels in _cells(mask,spacing):
            for x,y in pixels:
                pos,vertex=point(view,[x+.5,y+.5])
                mode='fixed' if protection else 'moving'
                if vertex in used:
                    if used[vertex]!=mode:
                        raise ValueError('Protected and moving samples map to one welded vertex; separate the regions')
                    continue
                if len(controls)>=512:
                    raise ValueError('Region sampling exceeds 512 controls; split the repair into smaller regions')
                row=dict(id=f'{prefix}_{len(controls)}',source_view=view,source_pixel=[x+.5,y+.5],
                    feature='Deterministic actual-surface sample',mode=mode,reason='Agent-selected region surface sampling')
                if protection:
                    row['protection_ids']=[protection]
                else:
                    anchors,deltas,target_views=motion_data[region]
                    distance=np.linalg.norm(anchors-pos,axis=1)
                    weights=1/np.maximum(distance,diagonal*1e-6)**2;weights/=weights.sum()
                    delta=(weights@deltas)*(float(weight[y,x]) if weight is not None else 1.)
                    row.update(region_ids=[region],targets=[dict(view=v,offset_pixel=(
                        project([pos+delta],cameras[v])[0]-project([pos],cameras[v])[0]).tolist()) for v in target_views])
                controls.append(row);used[vertex]=mode
                break
    try:
        for region in plan.regions:
            if region.verdict!='visible_penetration':
                continue
            # Core first; overlapping transition samples cannot replace core constraints.
            for patch in sorted(region.target_patches,key=lambda p:p.role!='core'):
                mask=region_masks[(region.id,patch.id)];ys,xs=np.nonzero(mask)
                if not len(xs):
                    raise ValueError(f'No actual target surface in patch {patch.id}')
                spacing=max(1.,float(np.clip(min(np.ptp(xs)+1,np.ptp(ys)+1)*policy.short_side_fraction,
                    policy.min_surface_spacing_pixels*min(sizes[patch.view])/1024.,
                    policy.max_surface_spacing_pixels*min(sizes[patch.view])/1024.)))
                taper=None
                if patch.role=='transition':
                    core=core_masks.get((region.id,patch.view))
                    if core is None:
                        raise ValueError('Transition requires a core in the same view for a defined taper')
                    outside=distance_transform_edt(mask|core);from_core=distance_transform_edt(~core)
                    taper=outside/np.maximum(outside+from_core,1e-12)
                add(patch.view,mask,spacing,region=region.id,weight=taper)
        for protection in plan.protection_regions:
            mask=polygon_mask(protection.polygon,sizes[protection.view]) & (maps[protection.view]['face_ids']>=0)
            if not mask.any():
                raise ValueError(f'No actual target surface in protection {protection.id}')
            add(protection.view,mask,max(1.,min(sizes[protection.view])*40/1024.),protection=protection.id)
    except ValueError as exc:
        raise PlanValidationError(dict(annotation_valid=False,failures=[dict(reason=str(exc))],solve_reserved=False)) from exc
    data=plan.model_dump();data.update(version=CONTRACT,controls=controls,motions=[])
    return DeformationControlPlan.model_validate(data),dict(
        contract='deterministic_region_sampling_v1',generated_controls=len(controls),motion_anchors=audit,
        protection_review=plan.protection_review,visual_acceptance='not_evaluated')
