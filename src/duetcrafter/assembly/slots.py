"""Cross-section fitting: canonical XYZ scale BEFORE the frozen visual pose.

Original meshes, topology, UVs and assembled parents remain immutable. Section
loops are actual surface picks, not inferred planes or world-space seed regions.
"""
import numpy as np
import trimesh
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from .connections import point, normal_direction
from ..pipeline import SLOT_SCALE_RANGE


def canonical_adjustment(source, scale):
    scale=np.asarray(scale,float)
    if scale.shape!=(3,) or not np.isfinite(scale).all() or np.any(scale<=0):
        raise ValueError('Positive finite canonical XYZ scales required')
    center=source.bounds.mean(axis=0)
    result=np.eye(4);result[:3,:3]=np.diag(scale)
    result[:3,3]=center-scale*center
    return result


def loop_points(mesh, picks):
    if any(p.face>=len(mesh.faces) for p in picks):raise ValueError('Section face index outside mesh')
    return np.asarray([point(mesh,p) for p in picks])


def sample_loop(points, count=96):
    lengths=np.linalg.norm(np.roll(points,-1,axis=0)-points,axis=1)
    if min(lengths)<1e-10:raise ValueError('Section loop has duplicate consecutive points')
    cumulative=np.r_[0,np.cumsum(lengths)]
    positions=np.arange(count)*cumulative[-1]/count
    indices=np.searchsorted(cumulative,positions,side='right')-1
    t=(positions-cumulative[indices])/lengths[indices]
    return points[indices]*(1-t[:,None])+points[(indices+1)%len(points)]*t[:,None]


def validate_sections(conn, meshes):
    if conn.slot.surface_mode!='complete_surface':raise ValueError('Only complete_surface slots are supported')
    contact=next(c for c in conn.contacts if c.name==conn.slot.contact)
    if set(conn.slot.surface_reviews)!={'parent','child'}:
        raise ValueError('Both complete surface reviews are required')
    for side in ('parent','child'):
        mesh=meshes[getattr(conn,side)];end=getattr(contact,side)
        vertices=mesh.triangles[end.region_faces].reshape(-1,3)
        singular=np.linalg.svd(vertices-vertices.mean(0),compute_uv=False)
        if len(singular)<2 or singular[1]<1e-8:
            raise ValueError('Slot surface must have actual two-dimensional extent')
    return


def measure_slot(conn, meshes, matrices):
    from .surface_contact import surface_contact
    contact=next(c for c in conn.contacts if c.name==conn.slot.contact)
    a=_surface_geometry(meshes[conn.parent],contact.parent)[0]
    b=_surface_geometry(meshes[conn.child],contact.child)[0]
    result=surface_contact(meshes[conn.parent],contact.parent.region_faces,
                           meshes[conn.child],contact.child.region_faces)
    return dict(**result,distance_required=False,geometric_gate='contact_exists_only',
                center_distance_diagnostic=float(np.linalg.norm(a-b)),
                receiver=conn.slot.receiver,paired_surface_interpenetration='allowed',
                surface_completeness='agent_visual_evidence',
                semantic_review='required')


def fit_slot(name, source, pose, fixed, fixed_matrices, conn, limit=.2, *, allow_surface_scale=False,
             scale_range=SLOT_SCALE_RANGE):
    if conn.child!=name or conn.parent not in fixed:
        raise ValueError('slot adjusts only the current child; assembled parent is fixed')
    pose=np.asarray(pose,float)
    if not (allow_surface_scale and len(conn.slot.parent_loop)>=4 and len(conn.slot.child_loop)>=4):
        return _fit_complete_surfaces(name,source,pose,fixed,conn,limit)
    contact=next(c for c in conn.contacts if c.name==conn.slot.contact)
    for side,mesh in [('parent',fixed[conn.parent]),('child',source)]:
        picks=getattr(conn.slot,side+'_loop')
        if any(p.face not in getattr(contact,side).region_faces for p in picks):
            raise ValueError('Scale boundary picks must lie on the annotated complete surface')
        pts=loop_points(mesh,picks)
        if len(np.unique(np.round(pts,9),axis=0))<4 or np.linalg.matrix_rank(pts-pts.mean(0))<2:
            raise ValueError('Scale inference requires a spread actual surface boundary')
    # Fixed endpoint is already assembled. Child loops remain in ORIGINAL source space.
    child=loop_points(source,conn.slot.child_loop)
    parent=loop_points(fixed[conn.parent],conn.slot.parent_loop)
    child_samples=sample_loop(child);parent_samples=sample_loop(parent)
    # One section observes only transverse size. Preserve its dominant canonical
    # normal axis exactly: tilt/noise must never shorten the entire component.
    _,_,section_basis=np.linalg.svd(child-child.mean(0),full_matrices=False)
    preserved_axis=int(np.argmax(np.abs(section_basis[-1])))
    scale_axes=[axis for axis in range(3) if axis!=preserved_axis]
    def scales(x):
        value=np.ones(3);value[scale_axes]=np.exp(x[:2]);return value
    contact=next(c for c in conn.contacts if c.name==conn.slot.contact)
    parent_normal=np.asarray(fixed[conn.parent].face_normals[contact.parent.anchor.face])
    length=max(float(np.linalg.norm(np.ptp(parent,axis=0))),1e-6)
    def geometry(x):
        canonical=canonical_adjustment(source,scales(x))
        matrix=pose@canonical;matrix[:3,3]+=x[2:]
        moved=trimesh.transform_points(child_samples,matrix)
        if conn.slot.receiver=='parent':
            diameter=np.max(np.linalg.norm(parent[:,None]-parent[None,:],axis=-1))
            a=parent_samples;b=moved+parent_normal*(diameter*conn.slot.depth_ratio)
        else:
            rim=trimesh.transform_points(child,matrix)
            diameter=np.max(np.linalg.norm(rim[:,None]-rim[None,:],axis=-1))
            normal=normal_direction(matrix,contact.child.axis)
            a=moved;b=parent_samples+normal*(diameter*conn.slot.depth_ratio)
        return a,b,matrix,canonical
    def residual(x):
        a,b,_,_=geometry(x)
        ia=cKDTree(a).query(b)[1];ib=cKDTree(b).query(a)[1]
        return np.r_[(b-a[ia]).ravel()/np.sqrt(len(a)),(a-b[ib]).ravel()/np.sqrt(len(b)),
                     a.mean(0)-b.mean(0),1e-4*length*x[:2]]
    lower=np.r_[np.full(2,np.log(scale_range[0])),np.full(3,-limit)]
    upper=np.r_[np.full(2,np.log(scale_range[1])),np.full(3,limit)]
    start=np.zeros(5)
    a,b,_,_=geometry(start)
    start[2:]=np.clip((a.mean(0)-b.mean(0))*(1 if conn.slot.receiver=='parent' else -1),-limit*.99,limit*.99)
    result=least_squares(residual,start,bounds=(lower,upper),max_nfev=300,ftol=1e-11,xtol=1e-11,gtol=1e-11)
    _,_,matrix,canonical=geometry(result.x)
    placed=source.copy();placed.apply_transform(matrix)
    return placed,matrix,dict(required=True,strategy='slot',objective='cross_section_canonical_xyz',
        canonical_space='original_source_mesh',canonical_scale=scales(result.x).tolist(),preserved_axis='xyz'[preserved_axis],
        scale_axes=['xyz'[axis] for axis in scale_axes],
        scale_constraint='single cross-section: transverse canonical axes only; longitudinal axis fixed at one',
        canonical_adjustment_matrix=canonical.tolist(),canonical_pivot=source.bounds.mean(0).tolist(),
        composition='translation @ visual_pose @ canonical_adjustment',
        translation=result.x[2:].tolist(),rotation_locked=True,scale_locked=False,
        scale_bounds=list(scale_range),success=bool(result.success),cost=float(result.cost),
        evaluations=result.nfev,connections=[conn.id],parent_fixed=True,
        acceptance='pending_geometry_and_visual_review')


def _surface_geometry(mesh, endpoint):
    return _patch_geometry(mesh, endpoint.region_faces, endpoint.anchor.face)


def _patch_geometry(mesh, ids, fallback):
    weights=mesh.area_faces[ids]
    center=np.average(mesh.triangles_center[ids],axis=0,weights=weights)
    normal=np.average(mesh.face_normals[ids],axis=0,weights=weights)
    if np.linalg.norm(normal)<1e-8:normal=mesh.face_normals[fallback]
    normal=normal/max(np.linalg.norm(normal),1e-12)
    diameter=float(np.linalg.norm(np.ptp(mesh.triangles[ids].reshape(-1,3),axis=0)))
    return center,normal,diameter


def _fit_complete_surfaces(name,source,pose,fixed,conn,limit):
    """Translation initializer, not a contact-distance acceptance criterion.

    A curved surface does not identify a justified whole-part scale. Preserve
    the visual shape instead of inflating the entire child to match its rim.
    """
    contact=next(c for c in conn.contacts if c.name==conn.slot.contact)
    placed=source.copy();placed.apply_transform(pose)
    shift,depth=surface_translation(fixed[conn.parent],contact.parent.region_faces,
                                    placed,contact.child.region_faces,conn.slot.receiver,
                                    conn.slot.depth_ratio,contact.parent.anchor.face,contact.child.anchor.face)
    shift=np.clip(shift,-limit,limit)
    matrix=pose.copy();matrix[:3,3]+=shift;placed.apply_translation(shift)
    return placed,matrix,dict(required=True,strategy='slot',surface_mode='complete_surface',
        canonical_space='original_source_mesh',canonical_scale=[1.,1.,1.],
        canonical_adjustment_matrix=np.eye(4).tolist(),translation=shift.tolist(),
        requested_depth=depth,depth_is_initialization_only=True,
        objective='area_weighted_surface_centers_translation_only',distance_required=False,
        scale_constraint='preserve original child shape; no automatic whole-part resizing',
        composition='translation @ visual_pose @ identity_canonical',
        rotation_locked=True,scale_locked=True,parent_fixed=True,success=True,
        connections=[conn.id],acceptance='pending_geometry_and_visual_review')


def surface_translation(parent, parent_faces, child, child_faces, receiver, depth_ratio,
                        parent_anchor=None, child_anchor=None):
    """Area-weighted classic slot initialization on two already oriented meshes."""
    a,an,ad=_patch_geometry(parent,parent_faces,parent_faces[0] if parent_anchor is None else parent_anchor)
    b,bn,bd=_patch_geometry(child,child_faces,child_faces[0] if child_anchor is None else child_anchor)
    normal,diameter=(an,ad) if receiver=='parent' else (bn,bd)
    depth=diameter*depth_ratio
    return a-b+(-normal if receiver=='parent' else normal)*depth,depth
