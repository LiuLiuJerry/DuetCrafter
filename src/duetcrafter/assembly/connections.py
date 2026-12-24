"""Mesh-region constraints, rigid connection fitting and independent acceptance.

All regions stay on the supplied topology. No source mesh is modified. Numerical
measurements do not substitute for the mandatory four-view semantic review.
"""
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation
from .geometry import VIEWS, query_watertight, ray_scene, signed, collision_query


def point(mesh, annotation):
    return np.asarray(annotation.barycentric) @ mesh.triangles[annotation.face]


def direction(matrix, value):
    v=np.asarray(matrix)[:3,:3] @ np.asarray(value)
    return v / max(np.linalg.norm(v),1e-12)


def normal_direction(matrix, value):
    # Normals transform contravariantly under canonical anisotropic slot scaling.
    v=np.linalg.solve(np.asarray(matrix)[:3,:3].T,np.asarray(value))
    return v/max(np.linalg.norm(v),1e-12)


def rotation_error(a,b):
    return float(np.degrees(np.arccos(np.clip(np.dot(a,b),-1,1))))


def contact_only_slot(conn):
    return conn.kind=='slot' and conn.slot.surface_mode=='complete_surface'


def validate_regions(connections, meshes, hashes):
    """Validate every index against the exact post-texture assembly mesh."""
    for conn in connections:
        for side in ('parent','child'):
            pid=getattr(conn,side)
            if pid not in meshes:raise ValueError('Unknown connection part: '+pid)
            mesh=meshes[pid]
            for contact in conn.contacts:
                end=getattr(contact,side)
                if end.mesh_sha256!=hashes[pid]:raise ValueError('Stale connection mesh hash: '+pid)
                if max(end.region_faces)>=len(mesh.faces):raise ValueError('Connection face index outside mesh')
                if end.tangent_anchor is not None and end.tangent_anchor.face>=len(mesh.faces):raise ValueError('Tangent face index outside mesh')
                if np.any(mesh.area_faces[end.region_faces]<=1e-12):raise ValueError('Degenerate connection region')
            for exposed in conn.exposure:
                if exposed.side==side and max(exposed.faces)>=len(mesh.faces):raise ValueError('Exposure face index outside mesh')
        if conn.kind=='slot':
            from .slots import validate_sections
            validate_sections(conn,meshes)


def _patch(mesh, faces):
    return trimesh.Trimesh(vertices=mesh.vertices,faces=mesh.faces[faces],process=False)


def _distances(mesh, faces, target, target_faces, target_scene=None):
    import open3d as o3d
    scene=target_scene if target_scene is not None else ray_scene(_patch(target,target_faces))
    distances=scene.compute_distance(o3d.core.Tensor(np.asarray(mesh.triangles_center[faces],np.float32)),nthreads=8).numpy()
    return distances,mesh.area_faces[faces]


def _quantile(values,weights,q):
    order=np.argsort(values);v=values[order];w=weights[order]
    return float(v[min(np.searchsorted(np.cumsum(w),q*w.sum()),len(v)-1)])


def _region_overlap(source, source_faces, target_scene, target_faces):
    """Inside samples count only against the paired target material patch."""
    import open3d as o3d
    pts=source.triangles_center[source_faces]
    depth=signed(target_scene,pts)
    allowed=np.zeros(len(pts),bool)
    inside=np.flatnonzero(depth < -1e-5)
    if len(inside):
        hits=target_scene.compute_closest_points(
            o3d.core.Tensor(np.asarray(pts[inside],np.float32)),nthreads=8)
        allowed[inside]=np.isin(hits['primitive_ids'].numpy(),target_faces)
    return allowed,depth


def _exposure(meshes, pid, region, scenes, counterpart, cameras=None):
    """Area-weighted depth visibility, conditional on the surface facing camera.

    Face centroids are explicit samples. Self-occluded samples are unavailable,
    never evidence of coverage by another part.
    """
    import open3d as o3d
    mesh=meshes[pid];pts=mesh.triangles_center[region.faces];normals=mesh.face_normals[region.faces]
    rows={}
    for view,expected in region.views.items():
        axis=(Rotation.from_euler('xyz',cameras[view]['rotation_xyz_degrees'],degrees=True).as_matrix()[2] if cameras else np.asarray(VIEWS[view],float));axis=axis/np.linalg.norm(axis)
        if cameras and cameras[view].get('projection')=='perspective':
            origin=np.broadcast_to(axis*cameras[view]['distance'],pts.shape)
            delta=pts-origin;length=np.linalg.norm(delta,axis=1);vectors=delta/np.maximum(length[:,None],1e-12)
        else:
            origin=pts+axis*10;vectors=np.broadcast_to(-axis,pts.shape);length=np.full(len(pts),10.)
        rays=o3d.core.Tensor(np.asarray(np.c_[origin,vectors],np.float32))
        own=scenes[pid].cast_rays(rays,nthreads=8)['t_hit'].numpy()
        observed=np.abs(own-length)<2e-4
        weights=mesh.area_faces[region.faces]*np.abs(np.sum(normals*(-vectors),axis=1))*observed
        if weights.sum()<1e-10:
            rows[view]=dict(passed=False,verified=False,reason='No self-visible projected surface samples');continue
        occluded=np.zeros(len(pts),bool)
        for other,scene in scenes.items():
            # A wing/third object cannot satisfy a coat's host-coverage rule.
            relevant=other==counterpart if expected=='covered' else other!=pid
            if relevant:occluded |= scene.cast_rays(rays,nthreads=8)['t_hit'].numpy()<length-2e-4
        fraction=float(np.sum(weights*(~occluded if expected=='visible' else occluded))/weights.sum())
        rows[view]=dict(passed=fraction>=region.fraction,verified=True,fraction=fraction,required=region.fraction,
                        expected=expected,samples=int(observed.sum()))
    return rows


def measure(connections,meshes,matrices,cameras=None,sliver_queries=False,query_cache=None):
    rows=[]
    scenes={};closed={}
    conventional=[c for c in connections if not contact_only_slot(c)]
    if conventional:
        # Visible-region checks still consider every potential occluder. Collision
        # work itself is restricted to the explicitly supplied connections.
        needed={p for c in conventional for p in (c.parent,c.child)}
        if any('visible' in e.views.values() for c in conventional for e in c.exposure):needed=set(meshes)
        selected={p:m for p,m in meshes.items() if p in needed}
        if sliver_queries:
            queries={p:query_cache.collision(p,m) if query_cache is not None else collision_query(m) for p,m in selected.items()}
            scenes={p:q[0] for p,q in queries.items()};closed={p:q[1] for p,q in queries.items()}
        else:
            scenes={p:query_cache.surface(p,m) if query_cache is not None else ray_scene(m) for p,m in selected.items()}
            closed={p:query_watertight(m) for p,m in selected.items()}
    for conn in connections:
        if contact_only_slot(conn):
            from .slots import measure_slot
            slot_report=measure_slot(conn,meshes,matrices)
            # No orientation, exposure, closure or outside-region penetration
            # query/loss for this interface. Visual quality is agent-reviewed.
            rows.append(dict(id=conn.id,kind=conn.kind,parent=conn.parent,child=conn.child,
                overlap_policy=conn.overlap_policy,geometric_gate='contact_exists_only',
                contacts=[dict(name=conn.slot.contact,passed=slot_report['passed'],
                               contact_exists=slot_report['contact_exists'])],
                exposure=[],penetration=dict(passed=None,verified=False,status='not_checked',
                    reason='Complete-surface slot: agent visual adjustment'),
                slot=slot_report,passed=slot_report['passed']))
            continue
        contacts=[]
        for c in conn.contacts:
            parent,child=meshes[conn.parent],meshes[conn.child]
            delta=point(child,c.child.anchor)-point(parent,c.parent.anchor)
            distance=float(np.linalg.norm(delta))
            # Anchor correspondence drives the initial location even when patches
            # have repeated or nearly flat geometry.
            contact_rows=[]
            for sid,tid,se,te in [(conn.child,conn.parent,c.child,c.parent),(conn.parent,conn.child,c.parent,c.child)]:
                source,target=meshes[sid],meshes[tid]
                patch=query_cache.patch(tid,target,te.region_faces) if query_cache is not None else None
                d,w=_distances(source,se.region_faces,target,te.region_faces,patch)
                good=(d>=c.gap_min-1e-6)&(d<=c.gap_max)
                gap_coverage=float(np.sum(w*good)/w.sum())
                overlap=np.zeros(len(d),bool);depth=np.zeros(len(d))
                if closed[sid] and closed[tid]:
                    overlap,depth=_region_overlap(source,se.region_faces,scenes[tid],te.region_faces)
                    good |= overlap
                coverage=float(np.sum(w*good)/w.sum())
                contact_rows.append(dict(coverage=coverage,gap_coverage=gap_coverage,role='diagnostic_only',
                    permitted_overlap_fraction=float(np.sum(w*overlap)/w.sum()),
                    max_permitted_overlap_depth=float(np.max(-depth[overlap])) if overlap.any() else 0.,
                    p95=_quantile(d,w,.95),maximum=float(d.max()),passed=coverage>=c.coverage_min))
            axis_a=normal_direction(matrices[conn.parent],c.parent.axis)
            axis_b=normal_direction(matrices[conn.child],c.child.axis)*(-1 if c.axis_relation=='opposed' else 1)
            tan_a=direction(matrices[conn.parent],c.parent.tangent)
            tan_b=direction(matrices[conn.child],c.child.tangent)
            if conn.kind=='hang':
                axis_a=np.array(parent.face_normals[c.parent.anchor.face],copy=True)
                axis_b=np.array(child.face_normals[c.child.anchor.face],copy=True)*(-1 if c.axis_relation=='opposed' else 1)
                if c.parent.tangent_anchor is not None:tan_a=point(parent,c.parent.tangent_anchor)-point(parent,c.parent.anchor)
                if c.child.tangent_anchor is not None:tan_b=point(child,c.child.tangent_anchor)-point(child,c.child.anchor)
            # Remove the primary component before comparing twist.
            tan_a-=np.dot(tan_a,axis_a)*axis_a;tan_a/=np.linalg.norm(tan_a)
            tan_b-=np.dot(tan_b,axis_b)*axis_b;tan_b/=np.linalg.norm(tan_b)
            angles=[rotation_error(axis_a,axis_b),rotation_error(tan_a,tan_b)]
            anchor_ok=distance<c.gap_max
            contacts.append(dict(name=c.name,anchor_distance=distance,anchor_passed=anchor_ok,
                axis_error_degrees=angles[0],twist_error_degrees=angles[1],region_distances=contact_rows,
                passed=anchor_ok and max(angles)<=c.max_angle_degrees))
        exposures=[]
        for e in conn.exposure:
            result=_exposure(meshes,getattr(conn,e.side),e,scenes,getattr(conn,'child' if e.side=='parent' else 'parent'),cameras)
            exposures.append(dict(name=e.name,views=result,passed=all(r['passed'] for r in result.values())))
        penetration=dict(passed=None,verified=False,status='visual_review_only')
        rows.append(dict(id=conn.id,kind=conn.kind,parent=conn.parent,child=conn.child,overlap_policy=conn.overlap_policy,contacts=contacts,
            geometric_gate='anchor_distance_and_orientation',coverage_role='diagnostic_only',
            exposure=exposures,penetration=penetration,slot=None,
            passed=all(c['passed'] for c in contacts) and all(e['passed'] for e in exposures)))
    return dict(passed=all(r['passed'] for r in rows),connections=rows,
        method='Complete-surface slots: actual annotated triangle contact only. Hang: area-weighted contact/visibility diagnostics; penetration requires visual review. Independent semantic review required')
