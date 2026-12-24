"""Transactional image-only pose -> versioned contact/visual assembly.

Classic multiview runs use this pose/contact/visual assembly path.
All agent I/O passes through generation.TaskChannel and graph_flow submission.
"""
from pathlib import Path
import numpy as np
from PIL import Image
from ..multiview import VIEWS
from ..assembly.landmark_pose import CameraEstimate,YAW
from .storage import sha,digest,read,write
from .node_context import prepare_evidence, build_context, verify_context
from ..assembly.contact_regions import ContactRegionAnnotations
from .direct_assembly import InitialPlacement




SCHEMAS={name:cls.model_json_schema() for name,cls in dict(assembly_camera=CameraEstimate,
    assembly_initial_pose=InitialPlacement,
    assembly_contact_regions=ContactRegionAnnotations).items()}
KINDS=set(SCHEMAS)


def _request(store,key,kind,context,fp):
    from .graph_flow import _request as request
    request(store,key,kind,context,SCHEMAS[kind],fp=fp)


def _receipt(store,record,value):
    path=store.path('checks/landmark_assembly/audits')/(record['id']+'.json')
    write(path,dict(kind=record['kind'],context=record['context'],response=value.model_dump()))
    frozen=store.freeze(path,'assembly_annotation')
    return dict(audit=frozen,audit_sha256=sha(store.root/frozen))


def _audit(store,record):
    if sha(store.root/record['audit'])!=record['audit_sha256']:raise ValueError('Assembly annotation audit changed')
    return read(store.root/record['audit'])['response']


def _verify(store,context):
    if 'observation_scope' in context:
        from .graph_flow import current_graph
        verify_context(store,context,current_graph(store))
    elif any(sha(p)!=h for p,h in context['input_hashes'].items()):raise ValueError('Assembly evidence/source changed')
    if store.state()['graph_sha256']!=context['graph_sha256']:raise ValueError('Assembly graph changed')
    scoped=any(t['task_key']==context.get('task_key') and t['task_fingerprint']==context.get('task_fingerprint')
               for t in context.get('evidence_tasks',[])) and 'observation_scope' in context
    if context.get('task_key') and not scoped and not store.cached(context['task_key'],context['task_fingerprint']):
        raise ValueError('Assembly candidate/evidence changed')


def ensure_cameras(store,graph,policy):
    references={v:str(store.root/p) for v,p in graph.reference_views.items()}
    if set(references)!=set(VIEWS):raise ValueError('Landmark assembly requires complete four-view references')
    hashes={p:sha(p) for p in references.values()}
    original=str(store.root/store.state()['reference']);hashes[original]=sha(original)
    basis=dict(projection=policy.assembly_camera_projection,fov=policy.assembly_camera_fov,references=hashes,frames={v:f.model_dump() for v,f in graph.view_frames.items()})
    fp=digest(basis);old=store.state().get('assembly_cameras')
    if old and old['fingerprint']==fp:return _audit(store,old)['cameras'],old
    estimates={}
    for v,path in references.items():
        with Image.open(path) as image:size=list(image.size)
        frame=graph.view_frames[v]
        focal=size[1]/(2*np.tan(np.radians(policy.assembly_camera_fov)/2))
        estimates[v]=dict(projection=policy.assembly_camera_projection,fov_degrees=policy.assembly_camera_fov,
                         distance=float(focal/frame.scale) if policy.assembly_camera_projection=='perspective' else None,size=size,scale=frame.scale,cx=frame.cx,cy=frame.cy,rotation_xyz_degrees=[0.,YAW[v],0.])
    _request(store,'assembly_camera','assembly_camera',dict(basis_fingerprint=fp,graph_sha256=store.state()['graph_sha256'],
        input_hashes=hashes,reference_views=references,original=original,initial_estimates=estimates,
        required_projection=policy.assembly_camera_projection,
        original_canvas_mapping='Original to front-reference canvas uses a fixed aspect-preserving letterbox transform based only on image dimensions. Original mask pixels are never refitted.',
        coordinate_contract='Shared camera world gauge: front rotation identity, X right, Y up, Z toward front. Character height approximately 2 world units. Other views may estimate small camera tilt. These are image-derived estimates, not known physical calibration.'),fp)
    return None,None






def submit_task(store,record,response):
    c=record['context'];_verify(store,c);kind=record['kind']
    if kind=='assembly_initial_pose':
        from .direct_assembly import submit
        return submit(store,record,response)
    if kind=='assembly_contact_regions':
        from .contact_regions import submit_regions
        return submit_regions(store,record,response)
    if kind != 'assembly_camera':
        raise ValueError('Unsupported assembly task')
    value=CameraEstimate.model_validate(response)
    if value.basis_fingerprint!=c['basis_fingerprint']:raise ValueError('Stale assembly request fingerprint')
    if value.camera_model!=c.get('required_projection','orthographic'):raise ValueError('Camera model must match requested projection')
    for view,cam in value.cameras.items():
        with Image.open(c['reference_views'][view]) as image:
            if list(image.size)!=cam.size:raise ValueError('Camera canvas must match original reference dimensions')
    receipt=_receipt(store,record,value)
    with store.transaction() as state:state['assembly_cameras']=dict(receipt,fingerprint=c['basis_fingerprint'])
    return receipt


def _completed_part(store, pid):
    task = store.state()['tasks'].get('assembly_part:'+pid, {})
    if task.get('status') != 'complete':
        return None
    result = task['result']
    if not (store.root/result['mesh']).is_file():
        raise ValueError('Completed assembly mesh is missing: '+pid)
    return result


def require_contact_adjustment(edges, connections, placement=None, *, fallback=None):
    """Require real contact placement or an audited failure with explicit visual placement.

    Zero translation is valid when the contact-based solver already finds the
    original pose suitable. Empty contacts alone never admit a component.
    """
    from .connection_policy import contact_edges
    edges=contact_edges(edges)
    from .contact_fallback import permits
    if permits(edges,connections,fallback,placement):return
    expected={(e.parent,e.child) for e in edges}
    actual=[(c.parent,c.child) for c in connections]
    if set(actual)!=expected or len(actual)!=len(expected):
        raise ValueError('Required contact regions must cover every mounting edge; original-pose fallback forbidden')
    if expected and placement is not None and not placement.get('required'):
        raise ValueError('Contact-based adjustment must execute before assembly; original-pose fallback forbidden')


def contact_region_evaluation(measured, edges, policy):
    from .connection_policy import contact_edges, requires_contact
    mounts = contact_edges(edges)
    skipped = [e for e in mounts if not requires_contact(policy, e.connection_type)]
    if skipped or not policy.assembly_contact_regions:
        status = 'partial' if len(skipped) < len(mounts) else 'disabled_by_ablation'
        measured['contact_region_evaluation']=dict(status=status, passed=None,
            edges=[dict(parent=e.parent,child=e.child,connection_type=e.connection_type) for e in skipped])
    return measured


def _ready_branches(graph, order, fixed, current, limit):
    """Independent nodes can share an annotation round, never a mutable scene."""
    dependencies = {pid: set() for pid in order}
    for edge in graph.edges:
        dependencies[edge.child].add(edge.parent)
    for edge in graph.assembly_precedence:
        dependencies[edge.after].add(edge.before)
    for group in graph.groups:
        for pid in group.members:
            if pid != group.canonical:
                dependencies[pid].add(group.canonical)
    ready = [current]
    for pid in order[order.index(current)+1:]:
        if len(ready) >= limit:
            break
        if pid not in fixed and dependencies[pid].issubset(fixed):
            ready.append(pid)
    return ready


def assemble(store,graph,spec,sources,out,policy):
    from .engine import run_task
    from .contact_regions import ensure_regions
    from ..assembly.region_assembly import assemble_connection,checks
    from .assembly_runtime import runtime, clear_part_progress
    from .graph_flow import current_graph
    from .direct_assembly import enabled as direct_mode, ensure_pose as estimate_pose
    planned_graph=current_graph(store)
    from .connection_policy import require_current_policy, contact_edges, requires_contact
    require_current_policy(policy.model_dump())
    if not graph.reference_views:raise ValueError('Current assembly requires complete reference views; start a multiview run')
    if any(e.connection_type not in ('fit','slot','hang') for e in graph.edges):
        raise ValueError('Current assembly requires explicit fit/slot/hang edges; start a new run with typed connections')
    resident=runtime(store);query_cache=resident.queries
    # Load only the current part and its actual incident dependencies on demand.
    cameras,camera_record=ensure_cameras(store,graph,policy)
    if cameras is None:return None
    nodes={n.id:n for n in graph.nodes};paths={p:str((store.root/f).resolve()) for p,f in sources.items()}
    if resident.sequence is None:
        resident.sequence=dict(index=0,fixed={},reports={},steps=[])
        for pid in store.state().get('part_edit', {}).get('fixed', {}):
            saved=_completed_part(store,pid)
            resident.sequence['fixed'][pid]=saved['mesh']
            resident.sequence['reports'][pid]=saved
            resident.restore(pid,saved['mesh'])
    cursor=resident.sequence
    fixed=cursor['fixed'];reports=cursor['reports'];steps=cursor['steps']
    order=graph.assembly_order()
    batch = policy.assembly_batch_size if direct_mode(policy) and not store.state().get('part_edit') else 1
    if batch > 1 and any(r['status']=='pending' and r['kind'] in ('assembly_initial_pose','assembly_contact_regions')
                         for r in store.state()['requests'].values()):
        return None

    def initial_pose(part):
        pending=resident.pending.setdefault(part,{})
        if 'pose_scope' not in pending:
            evidence=prepare_evidence(store,graph,part,paths,policy)
            pending['pose_scope']=build_context(graph,part,evidence)
        scope=pending['pose_scope']
        return estimate_pose(store,graph,nodes[part],paths[part],cameras,camera_record,policy,scope)

    def contacts(part, placement, edges):
        pending=resident.pending[part]
        parents={e.parent for e in contact_edges(edges)}
        mounted={p:fixed[p] for p in parents}
        if 'contact_scope' not in pending:
            evidence=prepare_evidence(store,graph,part,paths,policy,stage='contact',assembled=mounted)
            pending['contact_scope']=build_context(graph,part,evidence,stage='contact',assembled=mounted)
        return ensure_regions(store,graph,part,placement,mounted,pending['contact_scope'],policy,
                              fixed_matrices={p:reports[p]['global_matrix'] for p in mounted})

    def queue_peers(current, *, annotate=False):
        if batch == 1 or store.state().get('skipped_parts'):
            return
        # Only request branch-local evidence. Never accept a fit, deform a neighbor
        # or advance the prefix until its predecessor has been committed.
        state=store.state()
        for peer in _ready_branches(graph,order,fixed,current,batch)[1:]:
            if state['tasks'].get('assembly_part:'+peer,{}).get('status')=='complete':
                continue
            known=peer in state.get('direct_poses',{})
            if known != annotate:
                continue
            edges=[e for e in graph.edges if e.child==peer]
            if annotate and (not any(requires_contact(policy,e.connection_type) for e in edges) or peer in state.get('node_contact_regions',{})):
                continue
            with availability_scope(store,peer,'assembly'):
                pose=initial_pose(peer)
                if annotate and pose is not None:
                    contacts(peer,pose,edges)

    for index in range(cursor['index'],len(order)):
        pid=order[index]
        restored=_completed_part(store,pid)
        from .part_availability import scope as availability_scope
        with availability_scope(store,pid,'assembly'):
            node=nodes[pid]
            # A missing parent does not turn its child into a new free-standing
            # root at its old visual/bbox pose. Keep the original mounting tree.
            missing_parents=[e.parent for e in planned_graph.edges if e.child==pid and e.parent not in fixed]
            if missing_parents:
                raise ValueError('Required contact parent unavailable: '+', '.join(missing_parents))
            required_edges=[e for e in graph.edges if e.child==pid and e.parent in fixed]
            if restored is not None:
                fixed[pid]=restored['mesh'];reports[pid]=restored;steps.append(dict(restored,index=index))
                resident.restore(pid,restored['mesh'])
                cursor['index']=index+1
                continue
            from .node_context import neighbors
            for adjacent in [pid,*neighbors(graph,pid)]:
                resident.source(adjacent,paths[adjacent])
            pose=initial_pose(pid)
            if pose is None:
                queue_peers(pid)
                return None
            annotation_edges=required_edges
            has_contacts=any(requires_contact(policy,e.connection_type) for e in annotation_edges)
            if has_contacts and pose.get('method')!='agent_direct_visual_v1' and not (pose['observable'] and pose['success']) and policy.quality_failure=='continue':
                raise ValueError('Required contact annotation unavailable: visual pose is unverified; original-pose fallback forbidden')
            elif has_contacts:
                added=contacts(pid,pose,annotation_edges)
            else:added=[]
            if added is None:
                queue_peers(pid,annotate=True)
                return None
            from .contact_fallback import verified_record, mark_unverified
            fallback=verified_record(store,pid,annotation_edges) if has_contacts else None
            mount_added=[c for c in added if c.child==pid]
            mount_fallback=fallback if fallback and contact_edges(required_edges) else None
            placement_edges=annotation_edges if mount_fallback else required_edges
            placement_connections=added if mount_fallback else mount_added
            if has_contacts:require_contact_adjustment(placement_edges,placement_connections,fallback=mount_fallback)
            active=added
            prefix=dict(fixed);prior=dict(reports)
            fp=digest(dict(pose=pose,source=paths[pid],prefix=prefix,
                connections=[c.model_dump() for c in active],policy=policy.model_dump(),node=node.model_dump(),cameras=cameras))
            key='assembly_part:'+pid
            committed=[]
            def build(directory):
                source=resident.source(pid,paths[pid]);mesh=source.copy();pm=np.array(pose['matrix']);mesh.apply_transform(pm)
                locked={p:resident.restore(p,f) for p,f in prefix.items()};matrices={p:np.array(r['global_matrix']) for p,r in prior.items()}
                if not policy.assembly_contact_regions or (contact_edges(required_edges) and not has_contacts):
                    matrix=pm.copy()
                    placement=dict(required=False,strategy='agent_visual_without_contact_regions_v1',
                        translation=[0.,0.,0.],contact_verified=None,parent_fixed=True,
                        annotation_status='disabled_by_ablation')
                elif mount_fallback:
                    matrix=pm.copy()
                    placement=dict(required=False,strategy='agent_visual_fallback',translation=[0.,0.,0.],
                        contact_verified=False,parent_fixed=True)
                else:
                    mesh,matrix,placement=assemble_connection(pid,source,pm,locked,matrices,active,
                        policy.assembly_translation_limit,query_cache=query_cache,allow_surface_scale=True,
                        slot_scale_range=policy.slot_scale_range)
                if has_contacts:require_contact_adjustment(placement_edges,placement_connections,placement,fallback=mount_fallback)
                can_deform=node.can_deform
                canonical=np.asarray(placement.get('canonical_adjustment_matrix',np.eye(4)))
                if not np.allclose(matrix[:3,:3],(pm@canonical)[:3,:3],atol=1e-12):raise ValueError('Connection stage changed frozen visual orientation or scaled outside canonical space')
                if not np.array_equal(mesh.faces,source.faces):raise ValueError('Assembly changed topology')
                if source.visual.kind=='texture' and not np.array_equal(mesh.visual.uv,source.visual.uv):raise ValueError('Assembly changed UVs')
                resident.checkpoint(mesh,directory/'part.mesh.npz',paths[pid])
                np.savez_compressed(directory/'mesh.npz',vertices=mesh.vertices,faces=mesh.faces)
                from .assembly_render import cached_four
                preview=cached_four(store,{**prefix,pid:str(directory/'part.mesh.npz')},cameras,spec.policy.render_size)
                committed.append(mesh)
                result=dict(part=pid,mesh=str(directory/'part.mesh.npz'),mesh_npz=str(directory/'mesh.npz'),
                    pose_matrix=pm.tolist(),pose_mesh_npz=pose['pose_mesh_npz'],pose_previews=pose['previews']['directory'],
                    global_matrix=matrix.tolist(),assembly_delta=(matrix@np.linalg.inv(pm)).tolist(),
                    physical_type=node.physical_type,can_deform=can_deform,connection_initialization=placement,
                    contact_annotation_required=has_contacts,contact_based_adjustment=bool(has_contacts and placement.get('required')),
                    contact_fallback=fallback if mount_fallback else None,
                    interface_contact_fallback=fallback if fallback and not mount_fallback else None,
                    contact_connection_ids=[c.id for c in added],
                    previews=preview['directory'],prefix_parts=[*prefix,pid],
                    canonical_adjustment_matrix=(canonical@np.asarray(pose.get('canonical_adjustment_matrix',np.eye(4)))).tolist(),
                    visual_orientation_locked=True)
                write(directory/'result.json',result)
                return sorted(directory.rglob('*.*')),result
            initial=run_task(store,'assembly_placement:'+pid,fp,build)
            if committed:resident.place(pid,committed[0],initial['mesh'])
            from .visual_fit import adjustment_mode
            mode='contact_fallback' if mount_fallback else adjustment_mode(graph,pid,policy)
            if mode:
                from .visual_fit import advance as advance_fit
                fit=advance_fit(store,graph,pid,initial,fixed,cameras,policy,spec.policy.render_size,source=paths[pid])
                if fit is None:return None
                initial=dict(initial,mesh=fit['paths'][pid],global_matrix=fit['matrix'],previews=fit['preview'],
                    **{'visual_'+mode:fit},
                    canonical_adjustment_matrix=fit['canonical_adjustment_matrix'],
                    scale_and_orientation_locked=False,visual_orientation_locked=mode in ('slot','hang'),
                    assembly_delta=(np.asarray(fit['matrix'])@np.linalg.inv(initial['pose_matrix'])).tolist())
            from .visual_deformation import requires_penetration_review
            penetration_review=requires_penetration_review(graph,pid,policy)
            if (policy.assembly_visual_arap or direct_mode(policy)) and penetration_review:
                from .visual_deformation import advance,_scene
                visual=advance(store,graph,pid,{**fixed,pid:initial['mesh']},cameras,policy,spec.policy.render_size,initial['previews'])
                if visual is None:return None
                final_scene=_scene(store,pid,visual,cameras,spec.policy.render_size)
                from .single_arap import tool_calls
                # The tool journal is the sole solve count; adoption costs nothing.
                visual['rounds']=tool_calls(store,pid,visual)
            else:
                visual=dict(paths={**fixed,pid:initial['mesh']},history=[],rounds={},
                    status='not_required' if not penetration_review else 'disabled',
                    reason='contact_placement_visual_review_only' if not penetration_review else 'policy_disabled',
                    visual_acceptance='not_evaluated')
                final_scene=dict(directory=initial['previews'])
            final_fp=digest(dict(initial=fp,visual=visual))
            def finalize(directory):
                if visual.get('candidate'):raise ValueError('Cannot finalize an unreviewed deformation candidate')
                accepted={p:resident.restore(p,f) for p,f in visual['paths'].items()}
                if any(visual['paths'][p]!=fixed[p] for p in fixed):
                    raise ValueError('Current-child deformation must preserve all assembled neighbors')
                matrices={p:np.array(r['global_matrix']) for p,r in reports.items()};matrices[pid]=np.array(initial['global_matrix'])
                path=directory/(pid+'.glb')
                resident.texture_encoder.export(accepted[pid],path)
                resident.remember(path,accepted[pid])
                measured=checks(accepted,matrices,active,cameras,current_part=pid,query_cache=query_cache,
                                validate_mesh=False)
                mark_unverified(measured,[fallback])
                contact_region_evaluation(measured,required_edges,policy)
                result=dict(initial,mesh=str(path),status='complete',checks=measured,
                    geometry_status='passed' if measured['passed'] else 'failed',previews=final_scene['directory'],
                    connections=[c.model_dump() for c in added],visual_deformation=visual,
                    tool=dict(invoked=visual['rounds'].get(pid,0)>0,backend='open3d_direct_arap',rounds=visual['rounds'].get(pid,0),
                              visual_status=visual['status'],intersection_based_iteration=False))
                write(directory/'result.json',result)
                return sorted(directory.rglob('*.*')),result
            result=run_task(store,key,final_fp,finalize)
            with store.transaction() as state:
                clear_part_progress(state, (pid,))
            resident.restore(pid,result['mesh'])
            fixed[pid]=result['mesh'];reports[pid]=result;steps.append(dict(index=index,**result))
            cursor['index']=index+1
            resident.pending.pop(pid,None)
    final_checks=dict(passed=all(r['checks']['passed'] for r in reports.values()),
        connections=[c for r in reports.values() for c in r['checks']['connections']],
        unverified_connections=[c for r in reports.values() for c in r['checks'].get('unverified_connections', [])])
    contact_region_evaluation(final_checks,graph.edges,policy)
    contact_status=final_checks.get('contact_region_evaluation',{}).get('status')
    report=dict(order=graph.assembly_order(),steps=steps,reference_views=list(VIEWS),
        cameras=cameras,camera_audit=camera_record,assembly_pipeline='landmark_regions',
        review_mode='not_required',initialization=('agent_direct_visual_v1'),
        connection_workflow=policy.connection_workflow,assembly_contact_regions=contact_status!='disabled_by_ablation',
        placement_mode='contact_regions' if contact_status!='disabled_by_ablation' else 'agent_visual_without_contact_regions_v1',
        final_checks=final_checks,residual_intersection_parts=[p for p,r in reports.items() if not r['checks']['passed']])
    from ..assembly.front_boxes import measure_front_boxes, projection_report
    from .visual_fit import CONTRACTS
    meshes = {pid: resident.restore(pid, path) for pid, path in fixed.items()}
    report['front_visible_box_iou'] = measure_front_boxes(
        meshes, nodes, cameras['front'], policy.min_front_box_iou)
    reviews = {pid: history[-1] for pid, part in reports.items() for mode in CONTRACTS
               if (history := part.get('visual_'+mode, {}).get('history'))
               and history[-1].get('action') == 'done'}
    report['front_projection'] = projection_report(report['front_visible_box_iou'], policy, reviews)
    if policy.pipeline_mode == 'classic':
        from ..assembly.front_boxes import check_groups
        from .projection_rework import request_rework
        projection = report['front_projection']
        check_groups(graph, projection, policy)
        if request_rework(store, graph, projection, fixed, cameras, spec.policy.render_size):
            return None
    if store.state().get('part_edit') or (store.state().get('assembly_session') or {}).get('projection_rework'):
        from .assembly_render import cached_four
        report['complete_scene_previews']=cached_four(store,fixed,cameras,spec.policy.render_size)['directory']
    write(Path(out)/'sequence.json',report)
    placed=spec.model_copy(deep=True)
    # Export the assembled subset while retaining the planned graph for missing parts.
    placed.parts=[part for part in placed.parts if part.id in fixed]
    placed.decomposition_order=[pid for pid in placed.decomposition_order if pid in fixed]
    placed.relations=[relation for relation in placed.relations
                      if relation.source in fixed and relation.target in fixed]
    for part in placed.parts:part.transform=np.eye(4).tolist()
    return placed,fixed,report
