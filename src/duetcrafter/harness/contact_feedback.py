"""Bound contact drafts with surface diagnostics and image feedback."""
from copy import deepcopy

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

from ..schemas import Model
from ..pipeline import CONTACT_MAX_ATTEMPTS, FACE_ON_LIMIT_DEGREES
from ..multiview import VIEWS
from ..assembly.contact_regions import ContactRegionAnnotations, SurfaceMaps, resolve_connections
from ..assembly.contact_components import largest_contact_component
from ..assembly.connections import validate_regions
from ..assembly.landmark_pose import project
from .storage import digest, write

CONTRACT = 'contact_draft_feedback_v1'


class ContactCheck(Model):
    request_id: str
    response: ContactRegionAnnotations


def face_on_errors(pid, endpoint, mesh, evidence, inspections, limit=FACE_ON_LIMIT_DEGREES):
    """The same endpoint gate is used by preflight and final submission."""
    available = {(r['part_id'],r['source_view']) for r in inspections}
    view = endpoint.face_on_view
    errors = []
    if not endpoint.face_on_observations or (pid,view) not in available:
        errors.append('Each contact endpoint requires an inspected face-on camera view and observations')
    if endpoint.anchor.source_view != view or view not in {r.source_view for r in endpoint.regions}:
        errors.append('Contact anchor and a region must use the declared face-on inspection view')
    if any((pid,r.source_view) not in available for r in endpoint.regions):
        errors.append('Contact regions must use camera-adjusted inspection views')
    if view in evidence['cameras']:
        binding,_ = SurfaceMaps(mesh,evidence).point(endpoint.anchor)
        towards = Rotation.from_euler('xyz',evidence['cameras'][view]['rotation_xyz_degrees'],degrees=True).as_matrix()[2]
        if float(mesh.face_normals[binding['face']]@towards)+1e-9 < np.cos(np.radians(limit)):
            errors.append(f'Contact anchor is not face-on (surface normal must be within {limit:g} degrees of camera). Rotate and inspect again.')
    return errors


def _endpoint(pid, endpoint, mesh, evidence, context, placed_mesh=None):
    from .contact_inspection import direction_angles
    maps = SurfaceMaps(mesh,evidence)
    limit = context.get('face_on_limit_degrees', FACE_ON_LIMIT_DEGREES)
    report = dict(part_id=pid,passed=False,errors=[],surface_normal_source=None,
                  surface_normal_world=None,suggested_camera=None)
    faces = []; anchor = None; point = None
    try:
        faces = maps.region(endpoint.regions)
        faces,audit = largest_contact_component(mesh,faces)
        report['region_filter'] = {k:v for k,v in audit.items() if k!='removed_faces'}
    except ValueError as exc:report['errors'].append(str(exc))
    try:
        anchor,point = maps.point(endpoint.anchor)
        normal = np.array(mesh.face_normals[anchor['face']],copy=True)
        if not np.isfinite(normal).all() or np.linalg.norm(normal)<.5:
            raise ValueError('Degenerate surface normal at the selected anchor')
        normal /= np.linalg.norm(normal)
        matrix = np.asarray(context.get('contact_endpoint_poses',{}).get(pid,{}).get('matrix',np.eye(4)))
        world_normal = np.linalg.solve(matrix[:3,:3].T,normal)
        if placed_mesh is not None:
            # Parent ARAP can change the world normal without changing the
            # original source face/barycentric annotation binding.
            world_normal = np.array(placed_mesh.face_normals[anchor['face']],copy=True)
        if not np.isfinite(world_normal).all() or np.linalg.norm(world_normal)<1e-12:
            raise ValueError('Degenerate world surface normal at the selected anchor')
        world_normal /= np.linalg.norm(world_normal)
        world_direction = matrix[:3,:3]@normal
        world_direction /= np.linalg.norm(world_direction)
        view = endpoint.anchor.source_view
        towards = Rotation.from_euler('xyz',evidence['cameras'][view]['rotation_xyz_degrees'],degrees=True).as_matrix()[2]
        angle = float(np.degrees(np.arccos(np.clip(normal@towards,-1,1))))
        angles = direction_angles(normal)
        report.update(surface_point_source=point.tolist(),surface_normal_source=normal.tolist(),
            surface_normal_world=world_normal.tolist(),normal_camera_angle_degrees=angle,
            face_on_limit_degrees=limit,suggested_camera=dict(
                part_id=pid,yaw_degrees=angles[1],pitch_degrees=angles[0],
                surface_to_camera_source=normal.tolist(),surface_to_camera_world=world_direction.tolist(),
                suggestion_only=True,visibility_verified=False,
                instructions='Suggested source-space camera along the selected triangle normal. '
                    'Inspect the returned view for occlusion and semantic correctness; do not move or replace the selected surface point.'))
        if anchor['face'] not in faces:
            report['errors'].append('Contact anchor is outside the largest connected region; re-annotate')
    except ValueError as exc:report['errors'].append(str(exc))
    try:
        bound = maps.endpoint(endpoint,evidence['source_sha256'])
        tangent = bound['tangent_anchor']
        if tangent['face'] in bound['region_faces'] and tangent['face'] not in faces:
            report['errors'].append('Contact tangent is on a discarded component; re-annotate')
    except ValueError as exc:report['errors'].append(str(exc))
    if context.get('face_on_required'):
        try:report['errors'].extend(face_on_errors(pid,endpoint,mesh,evidence,context.get('contact_inspections',[]),limit))
        except ValueError as exc:report['errors'].append(str(exc))
    report['errors'] = list(dict.fromkeys(report['errors']))
    report['passed'] = not report['errors']
    return report,dict(faces=faces,anchor=anchor,point=point)


def _render_feedback(out, evidence, meshes, overlays):
    """Reproject the selected actual faces into four original source views."""
    colors = [(255,70,70),(0,190,230),(240,170,0),(150,60,240)]
    views = {}
    for pid,e in evidence.items():
        folder = out/pid;folder.mkdir(exist_ok=True)
        views[pid] = {}
        for view in VIEWS:
            rgba = np.array(Image.open(e['annotation_views'][view]).convert('RGBA'))
            with np.load(e['surface_maps'][view],allow_pickle=False) as data:face_ids = data['face_ids']
            for i,item in enumerate(overlays[pid]):
                mask = np.isin(face_ids,item['faces'])
                rgba[mask,:3] = (.35*rgba[mask,:3]+.65*np.asarray(colors[i%len(colors)])).astype('uint8')
            image = Image.fromarray(rgba);draw = ImageDraw.Draw(image)
            for i,item in enumerate(overlays[pid]):
                if item['anchor'] is None:continue
                p = item['point']; xy = project([p],e['cameras'][view])[0]
                x,y = np.floor(xy).astype(int)
                if not (0<=x<image.width and 0<=y<image.height) or face_ids[y,x]!=item['anchor']['face']:continue
                n = meshes[pid].face_normals[item['anchor']['face']]
                tip = project([p+n*max(meshes[pid].extents)*.12],e['cameras'][view])[0]
                draw.line([tuple(xy),tuple(tip)],fill=(40,255,60,255),width=2)
                draw.ellipse([xy[0]-3,xy[1]-3,xy[0]+3,xy[1]+3],fill=(255,255,0,255))
                draw.text((xy[0]+4,xy[1]+4),str(i+1),fill=(255,255,0,255))
            path = folder/(view+'.png');image.save(path)
            views[pid][view] = dict(annotated=str(path))
    return views


def assess_annotations(store, record, response, *, context=None):
    """Evaluate a unique draft once; retries, refresh and final commit reuse it."""
    from .contact_regions import annotation_context, validate_connection_plan
    from .assembly_runtime import runtime
    from .engine import run_task
    c = context if context is not None else annotation_context(store,record)
    value = ContactRegionAnnotations.model_validate(response)
    if value.status!='annotated':raise ValueError('Contact preflight requires actual draft annotations')
    if value.basis_fingerprint!=c['basis_fingerprint']:raise ValueError('Stale contact annotation basis')
    validate_connection_plan(c,value)
    draft = digest(dict(contract=CONTRACT,response=value.model_dump()))
    history = store.state().get('contact_annotation_attempts',{}).get(c['basis_fingerprint'],[])
    limit = c.get('contact_max_attempts', CONTACT_MAX_ATTEMPTS)
    existing = next((r for r in history if r['draft']==draft),None)
    if existing is not None and history[-1]['draft']!=draft:
        raise ValueError('Stale contact draft; use the latest checked annotation')
    if existing is None:
        if len(history)>=limit:raise ValueError('Contact annotation attempt budget exhausted; finalize the checked draft or use visual placement')
        existing = dict(draft=draft,attempt=len(history)+1,request_id=record['id'])
        with store.transaction() as state:
            state.setdefault('contact_annotation_attempts',{}).setdefault(c['basis_fingerprint'],[]).append(existing)
    attempt = existing['attempt']
    required = {p for edge in c['required_edges'] for p in (edge['parent'],edge['child'])}
    evidence = {p:c['local_mesh_views'][p] for p in sorted(required)}
    meshes = {p:runtime(store).source(p,e['source']) for p,e in evidence.items()}
    # Keep world-mesh evidence read-only so inspection order cannot change
    # final raster part IDs.
    placed_meshes = {p:(meshes[p] if pose['placed_mesh']==evidence[p]['source'] else
                        runtime(store).restore(p,pose['placed_mesh']))
        for p,pose in c.get('contact_endpoint_poses',{}).items() if pose.get('placed_mesh')}
    hashes = {p:e['source_sha256'] for p,e in evidence.items()}
    key = 'assembly_contact_check:'+record['id']+':'+draft[:24]

    def build(out):
        endpoints = [];errors = [];overlays = {p:[] for p in evidence}
        for conn in value.connections:
            for contact in conn.contacts:
                for side in ('parent','child'):
                    pid = getattr(conn,side)
                    row,overlay = _endpoint(pid,getattr(contact,side),meshes[pid],evidence[pid],c,placed_meshes.get(pid))
                    row.update(connection_id=conn.id,contact_name=contact.name,side=side)
                    row['overlay_index'] = len(overlays[pid])+1
                    overlays[pid].append(overlay);endpoints.append(row)
                    errors.extend(f'{conn.id}/{contact.name}/{side}: {e}' for e in row['errors'])
        if not errors:
            try:
                resolved = resolve_connections(value,meshes,evidence,hashes)
                validate_regions(resolved,meshes,hashes)
            except ValueError as exc:errors.append(str(exc))
        views = _render_feedback(out,evidence,meshes,overlays)
        result = dict(request_id=record['id'],check_id='contact_check_'+draft[:24],
            passed=not errors,attempt=attempt,max_attempts=limit,
            remaining_attempts=limit-attempt,errors=errors,endpoints=endpoints,views=views,
            next_action='submit_annotations' if not errors else ('repair_annotations' if attempt<limit else 'agent_visual_placement'),
            semantics_verified=False,annotation_contract=CONTRACT,
            observations=['Geometry validity only; normals are actual selected triangle normals, not semantic contact approval. '
                'Four source-space views show retained region faces with real self-occlusion. Yellow dots mark visible anchors; '
                'green segments show projected outward normals. Camera directions are suggestions and have not been applied.'])
        write(out/'draft.json',dict(response=value.model_dump(),basis=c['basis_fingerprint']))
        write(out/'feedback.json',result)
        return sorted(out.rglob('*.*')),result

    result = run_task(store,key,digest(dict(draft=draft,basis=c['basis_fingerprint'])),build)
    return deepcopy(result)


def check_contact_regions(store, **kwargs):
    """Commit visual fallback when the last allowed draft fails."""
    from .contact_inspection import _request
    from .storage import lock
    options = ContactCheck.model_validate(kwargs)
    response = options.response.model_dump()
    with lock(store.path('.submission.lock')),store.batch_transaction():
        previous = store.state().get('requests',{}).get(options.request_id,{})
        committed = False
        if previous.get('status')=='submitted' and previous.get('kind')=='assembly_contact_regions':
            from .storage import read
            saved = read(store.request_path(options.request_id)/'response.json')
            if digest(saved)!=previous['response_hash']:raise ValueError('Committed contact response changed')
            committed = ContactRegionAnnotations.model_validate(saved).model_dump()==response
        if committed:
            from .storage import sha
            if (previous.get('kind')!='assembly_contact_regions' or
                    sha(store.request_path(options.request_id)/'request.json')!=previous['request_sha256']):
                raise ValueError('Contact request changed')
            record = previous
        else:record = _request(store,options.request_id)
        result = assess_annotations(store,record,response)
    if committed:
        result.update(task_finished=True,already_submitted=True)
    elif not result['passed'] and result['remaining_attempts']==0:
        from .engine import submit
        submit(store,record['id'],response,record['request_sha256'])
        result['task_finished'] = True
    return result
