"""Request-bound clay camera views that remain valid surface annotation evidence."""
from copy import deepcopy
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from pydantic import Field
from ..schemas import Model
from .storage import digest, sha, write


class ContactInspection(Model):
    request_id: str
    part_id: str
    neighbor_part_id: str | None = None
    yaw_degrees: float | None = Field(default=None, ge=-360, le=360)
    pitch_degrees: float | None = Field(default=None, ge=-180, le=180)
    zoom: float = Field(default=1, ge=.25, le=4)
    size: int = Field(default=1024, ge=128, le=2048)


def _request(store, request_id):
    from .engine import pending
    from .node_context import verify_context
    from .graph_flow import current_graph
    record = next((r for r in pending(store) if r['id'] == request_id), None)
    if record is None or record['kind'] != 'assembly_contact_regions':
        raise ValueError('Contact inspection requires a pending contact-region request')
    if sha(store.request_path(request_id)/'request.json') != record['request_sha256']:
        raise ValueError('Contact request changed')
    verify_context(store, record['context'], current_graph(store))
    return record


def direction_angles(direction):
    """Camera +Z points from the surface towards the observer, in source space."""
    d = np.asarray(direction, dtype=float)
    if d.shape != (3,) or not np.isfinite(d).all() or np.linalg.norm(d) < 1e-12:
        raise ValueError('A finite nonzero camera direction is required')
    d /= np.linalg.norm(d)
    return [float(np.degrees(np.arctan2(d[1], d[2]))),
            float(np.degrees(np.arctan2(-d[0], np.hypot(d[1], d[2])))), 0.]


def orbit_camera(vertices, angles, size, zoom):
    rotation = Rotation.from_euler('xyz', angles, degrees=True).as_matrix()
    rotated = vertices@rotation.T
    center = (rotated.min(0)+rotated.max(0))/2
    scale = size*.82/max(np.ptp(rotated,axis=0)[:2])*zoom
    return dict(size=[size]*2, scale=float(scale),
                  cx=float(size/2-scale*center[0]), cy=float(size/2+scale*center[1]),
                  rotation_xyz_degrees=angles)


def render_contact_view(store, evidence, part, *, angles, size, zoom, basis,
                        prefix, request_id=None, provenance=None):
    """One durable isolated raster, shared by defaults and manual inspections."""
    from .engine import run_task
    from .assembly_runtime import runtime
    from ..assembly.landmark_pose import render
    provenance = provenance or {}
    fp = digest(dict(part=part, angles=angles, size=size, zoom=zoom, basis=basis,
                     source=evidence['source_sha256'], provenance=provenance,
                     contract='clay_contact_camera_v3'))
    view_id = 'contact_'+fp[:24]
    key = prefix+':'+view_id

    def build(out):
        mesh = runtime(store).source(part, evidence['source'])
        camera = orbit_camera(np.asarray(mesh.vertices), angles, size, zoom)
        row = render({part:mesh}, camera, size)
        image = out/'clay.png'; maps = out/'surface.npz'; manifest = out/'manifest.json'
        row['clay'].save(image)
        np.savez_compressed(maps, face_ids=row['face_ids'], barycentric=row['barycentric'], owners=row['owners'])
        public = dict(request_id=request_id, part_id=part, source_view=view_id,
            annotation_render='clay', camera=row['camera'], views={view_id:dict(clay=str(image))},
            reference_available=False, camera_initialization=provenance,
            coordinate_contract='Camera and annotation pixels are in the original source-mesh coordinate system. '
                'Use this source_view ID and original pixels; this isolated view is not world-pose or reference evidence.')
        write(manifest, dict(public=public, source_sha256=evidence['source_sha256'],
            basis_fingerprint=basis, surface_map=str(maps), image=str(image)))
        if sha(evidence['source']) != evidence['source_sha256']:
            raise ValueError('Contact source changed during rendering')
        return [image, maps, manifest], public

    return run_task(store, key, fp, build), key, fp


def add_view_evidence(store, context, result, key, fingerprint):
    """Bind an automatically prepared camera to the same immutable task scope."""
    from .storage import read
    task = store.state()['tasks'][key]
    row = read(next(store.root/o['path'] for o in task['outputs'] if Path(o['path']).name == 'manifest.json'))
    pid = result['part_id']; view = result['source_view']; e = context['local_mesh_views'][pid]
    e['annotation_views'][view] = row['image']; e['surface_maps'][view] = row['surface_map']
    e['cameras'][view] = result['camera']
    context.setdefault('contact_inspections', []).append(result)
    context['observation_scope']['allowed_images'].append(row['image'])
    context['evidence_tasks'].append(dict(task_key=key, task_fingerprint=fingerprint))
    context['input_hashes'].update({str((store.root/o['path']).resolve()):o['sha256'] for o in task['outputs']})


def prepare_default_views(store, context, *, size):
    """Look at each source endpoint from the placed neighbor's side."""
    result = []
    poses = context['contact_endpoint_poses']
    for edge in context['required_edges']:
        for pid, other in ((edge['parent'],edge['child']), (edge['child'],edge['parent'])):
            matrix = np.asarray(poses[pid]['matrix'])
            delta = np.asarray(poses[other]['center_world'])-np.asarray(poses[pid]['center_world'])
            degenerate = bool(np.linalg.norm(delta) < 1e-10)
            # Coincident centers do not define a line. Report the ambiguity and
            # use the endpoint's existing source-front direction, without moving it.
            world = matrix[:3,:3]@np.array([0.,0.,1.]) if degenerate else delta
            world /= np.linalg.norm(world)
            local = np.linalg.solve(matrix[:3,:3], world)
            local /= np.linalg.norm(local)
            provenance = dict(method='placed_component_center_line', neighbor_part_id=other,
                centers_coincident=degenerate, surface_to_camera_world=world.tolist(),
                surface_to_camera_source=local.tolist(),
                note='Initial viewing suggestion only; does not identify a semantic contact surface.')
            row,key,fp = render_contact_view(store,context['local_mesh_views'][pid],pid,
                angles=direction_angles(local),size=size,zoom=1.,basis=context['basis_fingerprint'],
                prefix='assembly_contact_default:'+context['part_id'],provenance=provenance)
            row['hidden_parts'] = [p for p in context['local_mesh_views'] if p != pid]
            add_view_evidence(store,context,row,key,fp)
            result.append(dict(part_id=pid,source_view=row['source_view'],
                               camera=row['camera'],**provenance))
    context['default_contact_views'] = result


def inspect_contact_regions(store, **kwargs):
    """Render one isolated endpoint; omitted angles use its placed-neighbor line."""
    options = ContactInspection.model_validate(kwargs)
    record = _request(store, options.request_id); c = record['context']
    if options.part_id not in c['local_mesh_views']:
        raise ValueError('Part is outside the current contact endpoints')
    evidence = c['local_mesh_views'][options.part_id]
    angles = [options.pitch_degrees or 0.,options.yaw_degrees or 0.,0.]
    provenance = dict(method='explicit_source_angles')
    if options.yaw_degrees is None and options.pitch_degrees is None:
        choices = [r for r in c.get('default_contact_views',[]) if r['part_id']==options.part_id
                   and (options.neighbor_part_id is None or r['neighbor_part_id']==options.neighbor_part_id)]
        if len(choices)>1:raise ValueError('Specify neighbor_part_id for an endpoint with multiple mounting neighbors')
        if choices:
            angles = choices[0]['camera']['rotation_xyz_degrees']
            provenance = {k:v for k,v in choices[0].items() if k not in ('part_id','camera','source_view')}
        elif options.neighbor_part_id is not None:
            raise ValueError('Neighbor is outside the current contact pair')
    result,key,_ = render_contact_view(store,evidence,options.part_id,angles=angles,
        size=options.size,zoom=options.zoom,basis=c['basis_fingerprint'],
        prefix='contact_inspection:'+options.request_id,request_id=options.request_id,provenance=provenance)
    result = dict(result, hidden_parts=[p for p in c['local_mesh_views'] if p != options.part_id])
    _request(store, options.request_id)
    # Explicit call order survives JSON key sorting and includes cache hits.
    # The request and all previous raster evidence remain immutable.
    with store.transaction() as state:
        order = state.setdefault('contact_inspection_order', {}).setdefault(options.request_id, [])
        if key in order:order.remove(key)
        order.append(key)
    return result


def supplement_context(store, record):
    """Verify tool receipts before adding their maps to the immutable submission audit."""
    from .storage import read
    c = deepcopy(record['context'])
    prefix = 'contact_inspection:'+record['id']+':'
    state = store.state()
    tasks = {k:t for k,t in state.get('tasks', {}).items()
             if k.startswith(prefix) and t.get('status') == 'complete'}
    recorded = state.get('contact_inspection_order', {}).get(record['id'], [])
    order = sorted((k for k in tasks if k not in recorded), key=lambda k:(tasks[k].get('finished_at', ''), k))
    order.extend(k for k in recorded if k in tasks)
    from ..multiview import VIEWS
    for e in c['local_mesh_views'].values():
        e['preview_view_order'] = [v for v in VIEWS if v in e['annotation_views']]
    for key in order:
        task = tasks[key]
        if not store.cached(key, task['fingerprint']):raise ValueError('Contact inspection evidence changed')
        manifests = [store.root/o['path'] for o in task['outputs'] if Path(o['path']).name == 'manifest.json']
        if len(manifests) != 1:raise ValueError('Missing contact inspection manifest')
        row = read(manifests[0]); public = row['public']; pid = public['part_id']; view = public['source_view']
        if public['request_id'] != record['id'] or pid not in c['local_mesh_views']:
            raise ValueError('Contact inspection belongs to another request or endpoint')
        e = c['local_mesh_views'][pid]
        if row['basis_fingerprint'] != c['basis_fingerprint'] or row['source_sha256'] != e['source_sha256']:
            raise ValueError('Stale contact inspection source or basis')
        e['annotation_views'][view] = row['image']; e['surface_maps'][view] = row['surface_map']
        e['cameras'][view] = public['camera']
        e['preview_view_order'].append(view)
        c.setdefault('contact_inspections', []).append(public)
        c['observation_scope']['allowed_images'].append(row['image'])
        c['evidence_tasks'].append(dict(task_key=key, task_fingerprint=task['fingerprint']))
        for output in task['outputs']:
            c['input_hashes'][str((store.root/output['path']).resolve())] = output['sha256']
    return c
