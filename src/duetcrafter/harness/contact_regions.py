"""Node-local, pose-gated pixel region annotations and immutable back-projection."""
from ..assembly.contact_regions import ContactRegionAnnotations, resolve_connections, region_previews
from ..assembly.connections import validate_regions
from ..connections import Connection
from ..pipeline import FACE_ON_LIMIT_DEGREES
from .storage import digest, sha, read, write
from .node_context import verify_context


_INITIAL_POSE_METHODS = frozenset(('agent_direct_visual_v1', 'inherited_relative_pose_v1'))


def _publish_previews(store, part, previews):
    for endpoint, row in previews.items():
        store.publish_views('assemble/contact_regions/'+part+'/'+endpoint,
            {'four_views':row['four_views']})


def _solved_pose_task(store, task_key, fingerprint=None):
    task = store.state()['tasks'].get(task_key, {})
    fingerprint = fingerprint or task.get('fingerprint')
    if not store.cached(task_key, fingerprint):
        raise ValueError('Visual pose changed or is incomplete before contact annotation')
    result = task['result']
    direct=task_key.startswith('assembly_initial_pose:') and result.get('method') in _INITIAL_POSE_METHODS
    if not (result.get('success') and (direct or result.get('observable'))):
        raise ValueError('Contact annotation requires a successful observable pose solve')
    return task


def ensure_regions(store, graph, part, pose, fixed, scope, policy, *, fixed_matrices=None):
    from .graph_flow import _request
    # A mounting edge is annotated once, when both endpoints enter assembly.
    # The root has no assembled neighbor yet; its outgoing surfaces are selected
    # together with the child's surfaces when each child reaches this stage.
    edges = [e for e in graph.edges if part in (e.parent, e.child)
             and all(p == part or p in fixed for p in (e.parent, e.child))]
    from .connection_policy import contact_edges
    edges=contact_edges(edges)
    if not edges:
        return []
    initial_pose = pose.get('method') in _INITIAL_POSE_METHODS
    task_key = ('assembly_initial_pose:' if initial_pose else 'assembly_visual_pose:') + part
    task = _solved_pose_task(store, task_key)
    if pose['matrix'] != task['result']['matrix']:
        raise ValueError('Contact regions require the current solved pose matrix')
    pose_fingerprint = digest(dict(task=task['fingerprint'], outputs=task['outputs']))
    basis = dict(part=part, edges=[e.model_dump() for e in edges], evidence=scope['input_hashes'],
        pose_result=pose_fingerprint, pose_task=task['fingerprint'],
        neighbors={p: sha(f) for p, f in fixed.items() if p in scope['observation_scope']['neighbor_ids']},
        endpoint_matrices=fixed_matrices,face_on_limit_degrees=policy.face_on_limit_degrees,
        method='clay_pixel_polygons_v6_placed_contact_cameras')
    fp = digest(basis)
    old = store.state().get('node_contact_regions', {}).get(part)
    retry = 0
    previous_feedback = None
    if old and old['fingerprint'] == fp:
        from .contact_fallback import verified_record
        if verified_record(store,part,edges) is not None:return []
        if old.get('status')=='unresolved' and policy.quality_failure=='continue':
            if sha(store.root/old['audit'])!=old['audit_sha256']:raise ValueError('Contact annotation audit changed')
            retry = old.get('retry_count', 1)
            previous_feedback = old.get('observations', [])
        else:
            if sha(store.root/old['resolved']) != old['resolved_sha256']:
                raise ValueError('Back-projected contact regions changed')
            if sha(store.root/old['audit']) != old['audit_sha256']:
                raise ValueError('Contact annotation audit changed')
            return [Connection.model_validate(c) for c in read(store.root/old['resolved'])['connections']]
    neighbor_inputs = {f: sha(f) for p, f in fixed.items() if p in scope['observation_scope']['neighbor_ids']}
    context = dict(scope, part_id=part, basis_fingerprint=fp, graph_sha256=store.state()['graph_sha256'],
        required_edges=basis['edges'], pose_result_fingerprint=pose_fingerprint, current_pose_matrix=pose['matrix'],
        assembled_neighbor_hashes=neighbor_inputs,
        task_key=task_key, task_fingerprint=task['fingerprint'],
        slot_surface_contract='complete_surface',connection_workflow=policy.connection_workflow,
        face_on_required=initial_pose, contact_max_attempts=policy.contact_max_attempts,
        face_on_limit_degrees=policy.face_on_limit_degrees, slot_scale_range=list(policy.slot_scale_range),
        contact_requirement='Use the attached placed-neighbor contact cameras to attempt real paired contact annotation. '
            'Call check_contact_regions on the draft. Correct geometric failures while attempts remain. '
            'The final failed draft requires explicit visual placement, KEEPING this component and dependents. '
            'Identical retries and final commit reuse the checked draft. See contact_max_attempts for the limit. '
            'An explicit unresolved/unavailable can give up early; contact remains unverified. '
            'Initial pose alone is not completed visual placement: inspect all four scene views and explicitly adjust/retain it. '
            'For hang inspect all complete references and preserve every supported independent mounting location. '
            'For hands identify actual inward-facing palm/inner fingers/inner thumb from anatomy; never substitute dorsal '
            'knuckles, nails or outward fingertips to satisfy the camera gate. Missing/unobservable inner surfaces remain unresolved.',
        annotation_retry=retry, previous_annotation_feedback=previous_feedback,
        contact_region_contract='largest_contact_component_v1: each named contact endpoint retains its largest surface-area connected component using shared edges and exactly coincident position keys across UV seams. Original face IDs remain bound. Discard outside slot boundary points; fewer than four retained points on either side disables automatic scale. Anchors on removed components require re-annotation. Independent hang mounts remain separate.',
        connection_motion=f'slot: automatic contact translation and evidence-supported canonical transverse scaling bounded to {list(policy.slot_scale_range)} per supported axis; optional paired surface boundary loops enable scaling, unsupported length stays fixed. hang: automatic contact translation only. Both slot/hang then receive post-placement agent visual inspection and up to {policy.post_contact_max_adjustments} adjustments combining world translation and uniform_scale in {list(policy.fit_scale_range)} (out-of-range finite values are clipped); canonical_scale must be [1,1,1], and nonuniform scaling is forbidden including contact fallback. Orientation stays locked; fresh four-view candidate review, explicit retain/reject and all actual contact rechecks are required. Every soft current component subsequently enters independent visible-penetration review and ARAP when warranted. fit: separate visual positioning and canonical proportion adjustment, no mandatory contact annotation, followed by the existing penetration judgment and visible-only soft ARAP.',
        coordinate_contract='Pixel polygons and picks use the individual original clay mesh render, sharing the exact camera and pixel grid with face-ID and barycentric maps. Texture appearance is not contact-surface evidence. Harness resolves visible face IDs and barycentric points; no world-space seed/radius or guessed face indices.')
    if initial_pose:
        from .assembly_runtime import runtime
        from .contact_inspection import prepare_default_views
        from copy import deepcopy
        context = deepcopy(context)
        resident = runtime(store); poses = {}
        for pid,evidence in context['local_mesh_views'].items():
            if pid==part:
                matrix = pose['matrix']
                mesh = resident.source(pid,evidence['source']).copy();mesh.apply_transform(matrix)
            else:
                matrix = (fixed_matrices or {}).get(pid)
                if matrix is None:raise ValueError('Placed contact endpoint requires its actual source-to-world matrix')
                mesh = ((resident.restore(pid,fixed[pid])))
            poses[pid] = dict(matrix=matrix,center_world=mesh.bounds.mean(0).tolist(),
                             **({'placed_mesh':fixed[pid]} if pid!=part else {}))
        context['contact_endpoint_poses'] = poses
        prepare_default_views(store,context,size=policy.assembly_landmark_size)
    _request(store, 'assembly_contact_regions:'+part, 'assembly_contact_regions', context,
             ContactRegionAnnotations.model_json_schema(), fp=digest(dict(basis=fp,retry=retry)))
    return None


def annotation_context(store, record):
    from .graph_flow import current_graph
    from .part_availability import execution_graph
    from .contact_inspection import supplement_context
    graph = execution_graph(store,current_graph(store)); c = supplement_context(store, record)
    verify_context(store, c, graph)
    if store.state()['graph_sha256'] != c['graph_sha256']:
        raise ValueError('Assembly graph changed')
    task = _solved_pose_task(store, c['task_key'], c['task_fingerprint'])
    pose_fingerprint = digest(dict(task=task['fingerprint'], outputs=task['outputs']))
    if pose_fingerprint != c['pose_result_fingerprint'] or task['result']['matrix'] != c['current_pose_matrix']:
        raise ValueError('Contact annotation requires the same solved node pose')
    if any(sha(path) != h for path, h in c['assembled_neighbor_hashes'].items()):
        raise ValueError('Assembled neighbor changed during contact annotation')
    return c


def validate_connection_plan(c, value):
    edges = {(e['parent'], e['child']): e for e in c['required_edges']}
    pairs = [(x.parent, x.child) for x in value.connections]
    if set(pairs) != set(edges) or len(pairs) != len(set(pairs)):
        raise ValueError('Contact regions must cover exactly this node mounting edges to assembled neighbors')
    if len({x.id for x in value.connections}) != len(value.connections):
        raise ValueError('Duplicate connection ID')
    allowed = set(c['observation_scope']['allowed_part_ids'])
    for connection in value.connections:
        if not {connection.parent, connection.child} <= allowed or c['part_id'] not in (connection.parent, connection.child):
            raise ValueError('Non-neighbor contact annotation is forbidden')
        edge = edges[(connection.parent, connection.child)]
        if connection.kind != edge['connection_type']:
            raise ValueError('Connection classification differs from planning')
        if connection.kind=='slot' and (connection.slot is None or connection.slot.receiver!=edge['slot_receiver']):
            raise ValueError('slot receiver differs from planning')
        if connection.kind=='slot' and c.get('slot_surface_contract')=='complete_surface' and connection.slot.surface_mode!='complete_surface':
            raise ValueError('New slot requests require complete actual surface annotations')


def submit_regions(store, record, response, *, failure_response=None):
    from .graph_flow import stop
    c = annotation_context(store,record)
    value = ContactRegionAnnotations.model_validate(response)
    if value.basis_fingerprint != c['basis_fingerprint']:
        raise ValueError('Stale contact annotation basis')
    out = store.path('checks/node_contact_regions')/value.basis_fingerprint
    if value.status == 'unresolved':
        from .contact_fallback import enabled, record_failure
        from .graph_flow import policy
        if enabled(policy(store)):return record_failure(store,record,c,failure_response or response)
        previews = region_previews([], c['local_mesh_views'], out/'previews')
        path = out/('unresolved_'+record['id']+'.json'); write(path, dict(context=c, response=value.model_dump(), previews=previews))
        frozen = store.freeze(path, 'node_contact_regions')
        from .quality import continuing
        if continuing(store):
            # A repaired annotation must not leave a global publication failure.
            prior=store.state().get('node_contact_regions',{}).get(c['part_id'],{})
            history=[*prior.get('attempt_history',[]),dict(request_id=record['id'],status='unresolved',audit=frozen,audit_sha256=sha(store.root/frozen))]
            result=dict(status='unresolved',fingerprint=value.basis_fingerprint,audit=frozen,audit_sha256=sha(store.root/frozen),previews=previews,
                        retry_count=c.get('annotation_retry',0)+1,attempt_history=history,
                        observations=value.observations,assembly_admission='blocked_pending_annotation',next_action='repair_annotations_or_unavailable')
            with store.transaction() as state:
                state.setdefault('node_contact_regions',{})[c['part_id']]=result
            _publish_previews(store,c['part_id'],previews)
            return result
        _publish_previews(store,c['part_id'],previews)
        stop(store, 'node_contact_regions_unresolved', dict(part=c['part_id'], audit=frozen, observations=value.observations))
        return dict(status='unresolved', audit=frozen, previews=previews)
    validate_connection_plan(c,value)
    feedback = None
    from .contact_fallback import enabled
    from .graph_flow import policy
    if enabled(policy(store)):
        from .contact_feedback import assess_annotations
        feedback = assess_annotations(store,record,response,context=c)
        if not feedback['passed']:
            if feedback['remaining_attempts']:
                return dict(status='retry_required',contact_feedback=feedback)
            from .contact_fallback import record_failure
            result = record_failure(store,record,c,response,error=ValueError('; '.join(feedback['errors'])))
            return dict(result,contact_feedback=feedback)
    required = {p for x in value.connections for p in (x.parent,x.child)}
    evidence = {p: c['local_mesh_views'][p] for p in required}
    from .assembly_runtime import runtime
    meshes = {p: runtime(store).source(p,e['source']) for p, e in evidence.items()}
    hashes = {p: e['source_sha256'] for p, e in evidence.items()}
    try:
        if c.get('face_on_required'):
            validate_face_on(value,meshes,evidence,c.get('contact_inspections',[]),
                             c.get('face_on_limit_degrees', FACE_ON_LIMIT_DEGREES))
        component_audit = []
        connections = resolve_connections(value, meshes, evidence, hashes, component_audit=component_audit)
        validate_regions(connections, meshes, hashes)
    except ValueError as exc:
        from .contact_fallback import enabled, record_failure
        from .graph_flow import policy
        if not enabled(policy(store)):raise
        return record_failure(store,record,c,response,error=exc)
    # Avoid ambiguous global IDs across separately submitted node transactions.
    for part, old in store.state().get('node_contact_regions', {}).items():
        if part == c['part_id'] or old.get('status')=='unresolved':
            continue
        if sha(store.root/old['resolved']) != old['resolved_sha256']:
            raise ValueError('Prior contact regions changed')
        previous = read(store.root/old['resolved'])['connections']
        if {x.id for x in connections} & {x['id'] for x in previous}:
            raise ValueError('Connection ID already used by another node')
    previews = region_previews(connections, evidence, out/'previews')
    resolved = out/'resolved.json'
    write(resolved, dict(connections=[x.model_dump() for x in connections], previews=previews,
        method='visible pixel polygons -> exact face-ID raster; pixel anchors -> barycentric surface points',
        hidden_faces_inferred=False, source_hashes=hashes, contact_region_filter=component_audit))
    audit = out/'annotations.json'; write(audit, dict(context=c, response=value.model_dump(), request_id=record['id']))
    frozen = store.freeze(audit, 'node_contact_regions'); frozen_resolved = store.freeze(resolved, 'node_contact_regions_resolved')
    prior=store.state().get('node_contact_regions',{}).get(c['part_id'],{})
    result = dict(status='annotated',fingerprint=value.basis_fingerprint, audit=frozen, audit_sha256=sha(store.root/frozen),
        resolved=frozen_resolved, resolved_sha256=sha(store.root/frozen_resolved), previews=previews,
        attempt_history=[*prior.get('attempt_history',[]),dict(request_id=record['id'],status='annotated',audit=frozen,audit_sha256=sha(store.root/frozen))])
    with store.transaction() as state:
        state.setdefault('node_contact_regions', {})[c['part_id']] = result
    _publish_previews(store,c['part_id'],previews)
    return dict(result,contact_feedback=feedback) if feedback is not None else result


def validate_face_on(value, meshes, evidence, inspections, limit=FACE_ON_LIMIT_DEGREES):
    """Require request-bound front-facing contact observations for every mount."""
    from .contact_feedback import face_on_errors
    for connection in value.connections:
        for contact in connection.contacts:
            for side in ('parent','child'):
                pid=getattr(connection,side);endpoint=getattr(contact,side)
                errors=face_on_errors(pid,endpoint,meshes[pid],evidence[pid],inspections,limit)
                if errors:raise ValueError(errors[0])
