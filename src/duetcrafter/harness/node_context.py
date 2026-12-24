"""Per-node assembly evidence; no generated part images or whole-scene previews."""
from pathlib import Path
from ..multiview import VIEWS
from ..assembly.landmark_pose import source_cameras, render_four
from .storage import sha, digest, read, write


def neighbors(graph, part):
    return sorted({p for e in graph.edges if part in (e.parent, e.child)
                   for p in (e.parent, e.child)} - {part})


def source_views(store, part, source, policy):
    from .engine import run_task
    from ..render.cache import descriptor, lookup, restore, publish, LANDMARK_FILES
    fingerprint = digest(dict(source=sha(source), size=policy.assembly_landmark_size,
                              annotation_render='textured', metadata_contract=2))
    key = 'assembly_source_views:' + part

    def build(out):
        # Cameras are deterministic from source bytes, size and implementation.
        # Their verified metadata can therefore be looked up before parsing GLB.
        required = [*LANDMARK_FILES, 'source_metadata.json']
        desc = descriptor(source, 'landmarks', dict(backend='nvdiffrast',
                          size=policy.assembly_landmark_size, source_camera_contract=2))
        cached = lookup(source, desc, required, partial=True)
        if cached:
            restore(cached, {name: out/name for name in required})
        if cached and cached['complete']:
            metadata = read(out/'source_metadata.json')
            cache = dict(status='reused', manifest=cached['manifest'])
        else:
            from .assembly_runtime import runtime
            mesh = runtime(store).source(part,source)
            cameras = source_cameras(mesh, policy.assembly_landmark_size)
            material = getattr(mesh.visual, 'material', None)
            has_texture = (mesh.visual.kind == 'texture' and mesh.visual.uv is not None and
                           any(getattr(material, k, None) is not None for k in ('baseColorTexture', 'image')))
            metadata = dict(cameras=cameras, source_appearance=dict(
                visual_kind=mesh.visual.kind, has_texture=bool(has_texture)))
            render_four({part: mesh}, cameras, out, policy.assembly_landmark_size, save_maps=True,
                        query_cache=runtime(store).queries,query_prefix="source",repair=True)
            write(out/'source_metadata.json', metadata)
            cache = publish(source, desc, {name: out/name for name in required})
        result = dict(directory=str(out), source=source, source_sha256=sha(source), cameras=metadata['cameras'],
            annotation_render='textured', annotation_views={v: str(out/f'textured_{v}.png') for v in VIEWS},
            annotation_four_views=str(out/'textured_four_views.png'),
            textured_four_views=str(out/'textured_four_views.png'),
            surface_maps={v: str(out/f'{v}_surface.npz') for v in VIEWS},
            source_appearance=metadata['source_appearance'], render_cache=cache)
        write(out/'manifest.json', result)
        return sorted(out.rglob('*.*')), result

    result = run_task(store, key, fingerprint, build)
    return result, dict(task_key=key, task_fingerprint=fingerprint)


def prepare_evidence(store, graph, part, sources, policy, *, stage='pose', assembled=()):
    """Perform I/O only for the pending node's allowed source evidence."""
    allowed = _allowed(graph, part, stage, assembled)
    prepared = {}
    for pid in allowed:
        evidence, task = source_views(store, pid, sources[pid], policy)
        # run_task has already verified these outputs (or just committed them).
        outputs = store.state()['tasks'][task['task_key']]['outputs']
        hashes = {str((store.root/x['path']).resolve()): x['sha256'] for x in outputs}
        hashes[str(sources[pid])] = evidence['source_sha256']
        prepared[pid] = dict(evidence=evidence, task=task, hashes=hashes)
    references = {v: str(store.root/p) for v, p in graph.reference_views.items()}
    result=dict(parts=prepared, references=references, reference_hashes={p: sha(p) for p in references.values()})
    if stage=='pose':
        from .reference_crops import prepare_reference_crops
        node=next(n for n in graph.nodes if n.id==part)
        crops,task=prepare_reference_crops(store,node,references)
        result.update(reference_crops=crops,crop_task=task,
            crop_hashes={r['image']:sha(r['image']) for r in crops.values()})
    return result


def _allowed(graph, part, stage, assembled):
    if stage not in ('pose', 'contact'):
        raise ValueError('Unknown local assembly evidence stage')
    adjacent = sorted(set(neighbors(graph, part)) & set(assembled)) if stage == 'contact' else []
    return [part, *adjacent]


def build_context(graph, part, prepared, *, stage='pose', assembled=()):
    """Pure projection of prepared evidence: no reads, hashing or rendering."""
    allowed = _allowed(graph, part, stage, assembled)
    adjacent = allowed[1:]
    views, tasks, hashes = {}, [], {}
    for pid in allowed:
        item = prepared['parts'][pid]
        evidence, task = item['evidence'], item['task']
        # Explicit allowlist: no cache manifests or unrelated task internals.
        views[pid] = {k: evidence[k] for k in ('directory', 'source', 'source_sha256', 'cameras',
            'annotation_render', 'annotation_views', 'annotation_four_views', 'textured_four_views',
            'surface_maps', 'source_appearance')}
        if stage == 'contact':
            # All channels share the same rasterization, camera and surface maps.
            # Project only clay evidence into contact tasks; pose tasks stay textured.
            views[pid]['annotation_render'] = 'clay'
            views[pid]['annotation_views'] = {
                v: str(Path(evidence['directory'])/f'clay_{v}.png') for v in VIEWS}
            views[pid].pop('annotation_four_views')
            views[pid].pop('textured_four_views')
        tasks.append(task)
        for path in [evidence['source'], *views[pid]['annotation_views'].values(),
                     *views[pid]['surface_maps'].values()]:
            hashes[path] = item['hashes'][path]
    references = prepared['references']
    hashes.update(prepared['reference_hashes'])
    images = list(references.values()) + [p for e in views.values()
              for p in e['annotation_views'].values()]
    scope = dict(stage=stage, part_id=part, neighbor_ids=adjacent, allowed_part_ids=allowed,
        allowed_images=images, reference_kind='whole_object_reference_views',
        forbidden_evidence=['non_neighbor_parts', 'generated_part_images', 'whole_assembly_previews'],
        history_policy='Use only this node request evidence; do not reuse other-node image observations.',
        enforcement='request_allowlist_and_submission_validation; not a filesystem or conversation sandbox')
    if prepared.get('reference_crops') and stage=='pose':
        tasks.append(prepared['crop_task']);hashes.update(prepared['crop_hashes'])
    identities = {n.id: dict(id=n.id, name=n.name, description=n.description)
                  for n in graph.nodes if n.id in allowed}
    return dict(observation_scope=scope, part_id=part, parts=identities, local_mesh_views=views, evidence_tasks=tasks,
        input_hashes=hashes, references=references,
        **({'reference_crops':prepared['reference_crops']} if prepared.get('reference_crops') and stage=='pose' else {}),
        incident_edges=[e.model_dump() for e in graph.edges
                        if part in (e.parent, e.child) and {e.parent, e.child} <= set(allowed)])


def verify_context(store, context, graph):
    scope = context.get('observation_scope')
    if scope is None:
        raise ValueError('Node observation scope is required')
    part = context['part_id']
    stage = scope.get('stage')
    if stage == 'pose':
        allowed = {part}
    elif stage == 'contact':
        required = context.get('required_edges', context['incident_edges'])
        allowed = {part, *(p for e in required for p in (e['parent'], e['child']))}
        if any(part not in (e['parent'], e['child']) for e in required) or not allowed <= {part, *neighbors(graph, part)}:
            raise ValueError('Contact evidence must contain only required direct neighbors')
    else:
        raise ValueError('Unknown local assembly evidence stage')
    if set(scope['allowed_part_ids']) != allowed or set(context['local_mesh_views']) != allowed:
        raise ValueError('Assembly evidence must contain only the current node and direct neighbors')
    if scope['part_id'] != part or set(scope['neighbor_ids']) != allowed - {part}:
        raise ValueError('Assembly observation scope changed')
    for task in context['evidence_tasks']:
        record=store.state()['tasks'].get(task['task_key'],{})
        needed=[store.root/x['path'] for x in record.get('outputs',[])
                if str((store.root/x['path']).resolve()) in context['input_hashes']]
        if not needed or store.cached_task(task['task_key'], task['task_fingerprint'],task=record,paths=needed) is None:
            raise ValueError('Node source render evidence changed')
    if any(sha(path) != value for path, value in context['input_hashes'].items()):
        raise ValueError('Node observation evidence changed')
