"""Visual control targets -> direct ARAP. No collision-based proposal or scoring."""
import time
import hashlib
import numpy as np
from .camera import lift_pixels


DEFAULT_ARAP_ENERGY = 'smoothed'
DEFAULT_SMOOTHED_ALPHA = .01
CONSTRAINT_CONTRACT = 'nearest_face_vertex_displacement_v1'


class AnnotationPreflightError(ValueError):
    def __init__(self, failures, skipped=()):
        self.report=dict(annotation_valid=False,failures=failures,skipped_checks=list(skipped),solve_reserved=False)
        super().__init__('ARAP annotation needs revision: '+str(failures))


class VertexConstraintConflict(ValueError):
    def __init__(self, first, second, conflicts=None):
        self.ids = [first, second]
        self.report=dict(annotation_valid=False,failures=conflicts or [dict(controls=self.ids,reason='Shared vertex constraint conflict')],solve_reserved=False)
        super().__init__(f'Shared vertex constraint conflict between controls {first!r} and {second!r}; '
                         'revise their targets or make one free; '+str(self.report['failures']))


def arap_solver_settings(energy=DEFAULT_ARAP_ENERGY, smoothed_alpha=DEFAULT_SMOOTHED_ALPHA):
    if energy not in ('spokes', 'smoothed'):
        raise ValueError('ARAP energy must be spokes or smoothed')
    if not np.isfinite(smoothed_alpha) or smoothed_alpha < 0:
        raise ValueError('ARAP smoothed_alpha must be finite and nonnegative')
    return dict(energy=energy, smoothed_alpha=float(smoothed_alpha))


def control_positions(mesh, controls):
    # Provisional soft parts can legitimately have no verified surface controls.
    # Keep the point-cloud shape so evidence projection still produces a crop.
    return np.asarray([np.asarray(p['barycentric']) @ mesh.triangles[p['face']]
                       for p in controls], dtype=float).reshape(-1, 3)


def resolve_controls(mesh, points, evidence, existing=()):
    rows=list(existing);known={p['id'] for p in rows};maps={};failures=[]
    for p in points:
        if p.id in known:
            failures.append(dict(control=p.id,field='id',reason='Control IDs must be unique; existing anchors are immutable'));continue
        known.add(p.id)
        if p.source_view not in evidence['surface_maps']:
            failures.append(dict(control=p.id,view=p.source_view,field='source_view',reason='Unknown source surface view'));continue
        if p.source_view not in maps:
            with np.load(evidence['surface_maps'][p.source_view]) as data:maps[p.source_view]={k:data[k] for k in ('face_ids','barycentric')}
        data=maps[p.source_view];x,y=map(int,np.floor(p.source_pixel));h,w=data['face_ids'].shape
        if not (0<=p.source_pixel[0]<w and 0<=p.source_pixel[1]<h):
            failures.append(dict(control=p.id,view=p.source_view,field='source_pixel',reason='Control pixel outside source view'));continue
        face=int(data['face_ids'][y,x]);bary=data['barycentric'][y,x].astype(float)
        if face<0 or face>=len(mesh.faces) or not np.isfinite(bary).all() or np.min(bary)<-1e-5 or abs(bary.sum()-1)>1e-3:
            failures.append(dict(control=p.id,view=p.source_view,field='source_pixel',reason='Control must hit an actual mesh surface'));continue
        bary/=bary.sum()
        rows.append(dict(id=p.id,face=face,barycentric=bary.tolist(),source_view=p.source_view,feature=p.feature))
    if failures:raise AnnotationPreflightError(failures,['control spread','region membership','constraint lifting'])
    if len(rows)<4 or np.linalg.matrix_rank(control_positions(mesh,rows)-control_positions(mesh,rows).mean(0))<2:
        raise ValueError('At least four spread, noncollinear controls required')
    return rows


class ArapBinding:
    """Cache seam welding and topology once; update positions on subsequent steps."""
    def __init__(self,mesh):
        _,self.indices,self.inverse=np.unique(np.asarray(mesh.vertices),axis=0,return_index=True,return_inverse=True)
        self.faces=self.inverse[mesh.faces]
        self.original_faces=np.array(mesh.faces,copy=True)
        self.vertex_count=len(mesh.vertices)
        self.position_hash=hashlib.sha256(np.asarray(mesh.vertices).tobytes()).digest()

    def matches(self,mesh):
        if len(mesh.vertices)!=self.vertex_count or not np.array_equal(mesh.faces,self.original_faces):return False
        vertices=np.asarray(mesh.vertices)
        if hashlib.sha256(vertices.tobytes()).digest()==self.position_hash:return True
        # Geometry can change while seam equivalence remains invariant. Never
        # reuse welding if old groups split or previously distinct groups merge.
        representatives=vertices[self.indices]
        return (np.array_equal(vertices,representatives[self.inverse]) and
                len(np.unique(representatives,axis=0))==len(representatives))

    def vertex_constraints(self,mesh,controls,goals,fixed_ids):
        """Transfer each surface displacement to just its nearest face vertex.

        Keep the surface binding for subsequent observations. Translating the
        selected vertex by goal - surface (rather than setting it to goal)
        ensures zero offset never introduces a snap-to-vertex displacement.
        Equal-distance ties use the first corner in the original face order.
        """
        vertices=np.asarray(mesh.vertices)[self.indices]
        known={p['id']:p for p in controls}
        positions=dict(zip(known,control_positions(mesh,controls)))
        constraints={};owners={};mappings=[];conflicts=[]
        for key in sorted(set(goals)|set(fixed_ids)):
            p=known[key];surface=positions[key];face=np.asarray(mesh.faces[p['face']])
            corner=int(np.argmin(np.linalg.norm(mesh.vertices[face]-surface,axis=1)))
            original_id=int(face[corner]);vid=int(self.inverse[original_id])
            delta=goals[key]-surface if key in goals else np.zeros(3)
            target=vertices[vid]+delta
            if vid in constraints and not np.allclose(constraints[vid],target,atol=1e-6,rtol=0):
                conflicts.append(dict(controls=[owners[vid],key],welded_vertex=vid,field='targets',reason='Shared vertex constraint conflict'));continue
            # Equal targets share one hard constraint; never average conflicts.
            if vid not in constraints:
                constraints[vid]=target;owners[vid]=key
            mappings.append(dict(id=key,mode='moving' if key in goals else 'fixed',face=int(p['face']),
                vertex_index=original_id,welded_vertex_index=vid,surface_world=surface.tolist(),
                vertex_before_world=vertices[vid].tolist(),vertex_target_world=target.tolist(),
                displacement_world=delta.tolist(),mapping_distance=float(np.linalg.norm(vertices[vid]-surface))))
        if conflicts:raise VertexConstraintConflict(*conflicts[0]['controls'],conflicts=conflicts)
        ids=sorted(constraints)
        return dict(ids=ids,targets=np.asarray([constraints[i] for i in ids]).reshape(-1,3),
                    vertices=vertices,control_vertex_mapping=mappings,constraint_contract=CONSTRAINT_CONTRACT)

    def prepare_constraints(self,mesh,controls,moving,fixed_ids,local_views,cameras,max_reprojection=8.):
        """Lift and validate all hard constraints before a solve budget is reserved."""
        started=time.perf_counter();known={p['id']:p for p in controls}
        if not moving or not (set(moving)|set(fixed_ids))<=set(known) or set(moving)&set(fixed_ids):
            raise ValueError('Unknown, empty or conflicting ARAP control selections')
        if len(mesh.vertices)!=self.vertex_count or not np.array_equal(mesh.faces,self.original_faces):
            raise ValueError('ARAP topology changed')
        if len(known)!=len(controls):raise ValueError('Duplicate ARAP control IDs')
        goals={};lifts=[];failures=[]
        for key,rows in moving.items():
            mapped=[];valid=True
            for row in rows:
                view=row['view'] if isinstance(row,dict) else row.view
                if view not in local_views or view not in cameras:
                    failures.append(dict(control=key,view=view,field='targets.view',reason='Unknown ARAP target view'));valid=False;continue
                loc=local_views[view];q=np.array(row['target_pixel'] if isinstance(row,dict) else row.target_pixel,dtype=float)
                if not np.isfinite(q).all() or np.any(q<0) or np.any(q>=loc['size']):
                    failures.append(dict(control=key,view=view,field='targets',reason='Target pixel outside crop'));valid=False;continue
                pixel=q/np.asarray(loc['scale'])+loc['crop_box'][:2]
                mapped.append(dict(view=view,target_pixel=pixel))
            if not valid:continue
            try:goal,error=lift_pixels(mapped,cameras,max_reprojection)
            except ValueError as exc:
                failures.append(dict(control=key,field='targets',reason=str(exc)));continue
            goals[key]=goal
            lifts.append(dict(id=key,target_world=goal.tolist(),reprojection_rmse=error))
        if failures:raise AnnotationPreflightError(failures,['vertex constraints','solve'])
        lifting_seconds=time.perf_counter()-started;started=time.perf_counter()
        constraints=self.vertex_constraints(mesh,controls,goals,fixed_ids)
        if len(constraints['ids'])<3:raise ValueError('Insufficient ARAP constraints: need at least three distinct mapped vertices')
        return dict(**constraints,
            lifted_targets=lifts, lifting_seconds=lifting_seconds,
            geometry_sha256=hashlib.sha256(np.asarray(mesh.vertices).tobytes()).hexdigest(),
            constraint_prepare_seconds=time.perf_counter()-started)

    def solve(self,mesh,controls,moving,fixed_ids,local_views,cameras,iterations=100,max_reprojection=8.,
              *,energy=DEFAULT_ARAP_ENERGY,smoothed_alpha=DEFAULT_SMOOTHED_ALPHA):
        prepared=self.prepare_constraints(mesh,controls,moving,fixed_ids,local_views,cameras,max_reprojection)
        return self.solve_prepared(mesh,prepared,iterations,energy=energy,smoothed_alpha=smoothed_alpha)

    def solve_prepared(self,mesh,prepared,iterations=100,*,energy=DEFAULT_ARAP_ENERGY,smoothed_alpha=DEFAULT_SMOOTHED_ALPHA):
        """Consume this binding's preflight without repeating target lifting."""
        settings=arap_solver_settings(energy,smoothed_alpha)
        if (len(mesh.vertices)!=self.vertex_count or not np.array_equal(mesh.faces,self.original_faces)
                or not np.array_equal(np.asarray(mesh.vertices)[self.indices],prepared['vertices'])
                or hashlib.sha256(np.asarray(mesh.vertices).tobytes()).hexdigest()!=prepared['geometry_sha256']):
            raise ValueError('ARAP mesh changed after constraint preflight')
        import open3d as o3d
        vertices=prepared['vertices'];ids=prepared['ids'];lifts=prepared['lifted_targets']
        lifting_seconds=prepared['lifting_seconds'];started=time.perf_counter()
        native=o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(vertices),o3d.utility.Vector3iVector(self.faces))
        prepare_seconds=prepared['constraint_prepare_seconds']+time.perf_counter()-started;started=time.perf_counter()
        solved=native.deform_as_rigid_as_possible(o3d.utility.IntVector(ids),
            o3d.utility.Vector3dVector(prepared['targets']),max_iter=iterations,
            energy=(o3d.geometry.DeformAsRigidAsPossibleEnergy.Smoothed if energy=='smoothed'
                    else o3d.geometry.DeformAsRigidAsPossibleEnergy.Spokes),
            smoothed_alpha=settings['smoothed_alpha'])
        arap_seconds=time.perf_counter()-started;new=np.asarray(solved.vertices)[self.inverse]
        if not np.isfinite(new).all():raise ValueError('Nonfinite ARAP result')
        result=mesh.copy();result.vertices=new
        mapping=[]
        for row in prepared['control_vertex_mapping']:
            after=new[row['vertex_index']]
            mapping.append(dict(row,vertex_after_world=after.tolist(),
                vertex_target_error=float(np.linalg.norm(after-row['vertex_target_world']))))
        return result,dict(backend='open3d_direct_arap',iterations=iterations,lifted_targets=lifts,**settings,
            constraint_contract=prepared.get('constraint_contract', CONSTRAINT_CONTRACT),hard_vertices=len(ids),control_vertex_mapping=mapping,
            lifting_seconds=lifting_seconds,constraint_prepare_seconds=prepare_seconds,arap_seconds=arap_seconds,
            topology_preserved=True,pose_matrix_unchanged=True,intersection_tests_used=False,
            max_displacement=float(np.linalg.norm(new-mesh.vertices,axis=1).max()))
