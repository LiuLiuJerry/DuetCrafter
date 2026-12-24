"""Durable stage runner. Models propose artifacts; Python validates and commits."""
from __future__ import annotations
from pathlib import Path
import json
import os
import re
import shutil
import time
import uuid
from PIL import Image
from ..schemas import SceneSpec
from ..backends.contracts import MULTIVIEW_PREPROCESSING
from ..evaluation import image_check
from .storage import Store, digest, lock, now, read, sha, write, operation
from .run_statistics import measured, span, model_call

PACKAGE = Path(__file__).resolve().parents[1]


def engine_hash():
    return digest({str(p.relative_to(PACKAGE)):sha(p) for p in sorted(PACKAGE.rglob('*'))
                   if p.suffix in ('.py','.md') or (p.parent==PACKAGE/'prompts' and p.suffix=='.json')})


_ORGANIZATION_RULE_BLOCK = re.compile(
    r'<!-- organization-rule:([a-z_]+) -->\n(.*?)\n<!-- /organization-rule:\1 -->', re.S)
_ORGANIZATION_RULE_REF = re.compile(r'\{\{organization_rule:([a-z_]+)\}\}')


def _organization_rule_sections(source):
    """Read shared planning semantics from the authoritative prompt only."""
    rules={}
    for match in _ORGANIZATION_RULE_BLOCK.finditer(source):
        name,body=match.groups()
        if name in rules or not body.strip() or '{{organization_rule:' in body:
            raise ValueError(f'Invalid or duplicate organization rule: {name}')
        rules[name]=body
    remainder=_ORGANIZATION_RULE_BLOCK.sub('',source)
    if '<!-- organization-rule:' in remainder or '<!-- /organization-rule:' in remainder:
        raise ValueError('Malformed organization rule section in organization_plan.md')
    return rules


def _organization_rules(source, *, decomposition_level=None, lightweight=False):
    from ..pipeline import resolve_decomposition_level
    rules=_organization_rule_sections(source)
    level=resolve_decomposition_level(decomposition_level, lightweight=lightweight)
    if level is not None:
        directory=PACKAGE/'decomposition_rules'
        selected=(directory/f'level_{level}.md').read_text().strip()
        shared=(directory/'shared.md').read_text().strip()
        rules['part_boundaries']=selected+'\n\n'+shared
        if not lightweight:
            rules.update(_organization_rule_sections((directory/'graph.md').read_text()))
            rules['part_boundaries']+='\n\n'+rules['graph_boundaries']
    return rules


def organization_rule(name, *, decomposition_level=None):
    """Use the planning rule in dynamically constructed generation prompts."""
    source=(PACKAGE/'prompts'/'organization_plan.md').read_text()
    return _organization_rules(source,decomposition_level=decomposition_level)[name]


def prompt(kind, *, decomposition_level=None, policy=None, arap_mode=None):
    text=(PACKAGE/'prompts'/(kind+'.md')).read_text()
    if kind in ('assembly_fit_adjust','assembly_contact_regions'):
        from ..graph import GraphPolicy
        cfg = policy if policy is not None else GraphPolicy()
        for field in ('fit_scale_range','slot_scale_range','fit_max_axis_ratio','face_on_limit_degrees'):
            value = getattr(cfg, field)
            text = text.replace('{{'+field+'}}', json.dumps(value, separators=(',',':')))
    if kind=='organization_plan' or '{{organization_rule:' in text:
        source=text if kind=='organization_plan' else (PACKAGE/'prompts'/'organization_plan.md').read_text()
        rules=_organization_rules(source,
                                  decomposition_level=decomposition_level,
                                  lightweight=kind in ('lightweight','lightweight_reviewer'))

        def include(match):
            name=match.group(1)
            if name not in rules:
                raise ValueError(f'Unknown organization rule: {name}')
            return rules[name]

        text=_ORGANIZATION_RULE_BLOCK.sub(lambda match:rules.get(match.group(1),match.group(2)),text)
        text=_ORGANIZATION_RULE_REF.sub(include,text)
        if '{{organization_rule:' in text:
            raise ValueError(f'Malformed organization rule reference in {kind}.md')
    if kind=='assembly_deform_step':
        mode = getattr(policy,'arap_mode','image_annotation')
        guide = (PACKAGE/'prompts'/'arap.md').read_text().strip()
        if mode != 'all':
            _,vertex = guide.split('### Direct vertex displacement')
            vertex,image = vertex.split('### Image annotations')
            method = 'vertex_controls' if mode=='3d_annotation' else 'control_plan'
            details = ('### Direct vertex displacement'+vertex if mode=='3d_annotation' else '### Image annotations'+image)
            guide = f'Use only {method} for ARAP. Call apply_arap_and_advance with request_id, request_sha256, part_id, {method} and the response. Preserve eligibility, visible evidence, budget and candidate review requirements.\n\n'+details
        text=text.replace('{{classic_arap_tool}}',guide)
    if kind=='lightweight':
        directory=PACKAGE/'lightweight'/'tool_descriptions'
        neural=(directory/'neural_modeling.md').read_text().strip()
        guide=(directory/'arap.md').read_text().strip()
        if arap_mode in ('3d_annotation','image_annotation'):
            intro,image=guide.split('**Render annotations**')
            image,vertex=image.split('**Direct vertex controls**')
            base,selection=intro.split('**Control selection**')
            alternative='**When to use another operation**'+selection.split('**When to use another operation**')[1]
            intro=base+alternative
            vertex,tail=vertex.split('**Returns**')
            returns,example=tail.split('**Example**')
            if arap_mode=='3d_annotation':
                guide=intro+'Use only direct vertex controls.\n\n**Direct vertex controls**'+vertex+'**Returns**'+returns+'**Example**'+example
            else:
                guide=intro+'Use only image annotations.\n\n**Render annotations**'+image+'**Returns**'+returns
        text=text.replace('{{lightweight_tools}}',neural+'\n\n'+guide)
    if '{{lightweight_local_inspection}}' in text:
        guide=(PACKAGE/'lightweight'/'tool_descriptions'/'local_inspection.md').read_text().strip()
        text=text.replace('{{lightweight_local_inspection}}',guide)
    if kind=='organization_plan':
        example=(PACKAGE/'prompts'/'organization_plan.example.json').read_text().strip()
        text=text.replace('{{organization_plan_example}}',example)
    return text


def create_run(root, image, *, config_dir=None, brief='', base=None, graph=None, graph_policy=None,
               agent_model=None, pipeline=None):
    from ..pipeline import resolve_policy
    graph_policy=resolve_policy(graph_policy,agent_model=agent_model,pipeline=pipeline)
    if graph_policy['pipeline_mode'] == 'lightweight':
        raise ValueError('Use lightweight.session.create or duetcrafter new for a whole-scene script run')
    if graph is not None and not isinstance(graph, dict):
        graph=graph.model_dump()
    if graph is not None and any(node.get('mesh') or node.get('textured_mesh') or node.get('backend')=='asset'
                                 for node in graph.get('nodes', ())):
        raise ValueError('An imported plan may contain part images. Meshes must be generated in this run.')
    root=Path(root).resolve(); root.mkdir(parents=True,exist_ok=False)
    state=dict(schema_version=1,storage_format='indexed-v1',workflow='graph',status='created',created_at=now(),engine_sha256=engine_hash(),
               inputs={},tasks={},requests={},scene=None,revision=0,
               history=[],revision_count=0,brief=brief,configs={},
               statistics=dict(contract='run_statistics_v1',run_id=uuid.uuid4().hex))
    from .layout import STAGES, VERSION
    store=Store(root, layout=VERSION)
    for stage in STAGES:(root/stage).mkdir()
    state['layout']=store.layout
    write(store.path('state.json'),state)
    from .run_statistics import initialize as initialize_statistics
    initialize_statistics(store)
    try:
        with span(store, 'initialize', 'plan'):
            return _initialize_run(store,image,config_dir,base,graph,graph_policy)
    except BaseException as exc:
        with store.transaction() as state:state.update(status='failed',error=str(exc))
        from .run_statistics import refresh
        refresh(store)
        raise


def _initialize_run(store,image,config_dir,base,graph,graph_policy):
    reference=store.freeze(image,'reference')
    with store.transaction() as state: state['reference']=reference
    if config_dir:
        for name in ('step1x','texture','assembly'):
            p=Path(config_dir)/(name+'.local.json')
            if p.is_file():
                frozen=store.freeze(p,'config')
                with store.transaction() as state: state['configs'][name]=frozen
    write(store.path('schemas.json'),dict(scene=SceneSpec.model_json_schema()))
    from .graph_flow import initialize
    initialize(store,graph,graph_policy,base)
    store.event('run_created',reference=reference)
    return store


def install_scene(store, data, base=None, revision=False):
    spec=SceneSpec.model_validate(data)
    with Image.open(store.root/store.state().get('render_reference',store.state()['reference'])) as im:
        if list(im.size)!=spec.image_size: raise ValueError('Scene image_size does not match original')
    data=spec.model_dump()
    base=Path(base or store.root).resolve()
    for p in data['parts']:
        from .part_availability import scope as availability_scope
        with availability_scope(store,p['id'],'asset_preflight'):
            for field in ('image','mesh','textured_mesh'):
                if p[field]:
                    path=Path(p[field])
                    path=path if path.is_absolute() else base/path
                    if field=='image':
                        with Image.open(path) as image:size=image.width if p['backend'] in MULTIVIEW_PREPROCESSING else spec.policy.image_size
                        image_check(path,None if p['backend']=='procedural_python' else size)
                    else:
                        from .assembly_runtime import checked_mesh
                        checked_mesh(store,path,textured=field=='textured_mesh' or p.get('textured_mesh')==p.get('mesh'))
                    p[field]=store.freeze(path,field)
            for view,value in p['model_views'].items():
                path=Path(value);path=path if path.is_absolute() else base/path
                with Image.open(path) as image:image_check(path,None if p['backend']=='procedural_python' else image.width)
                p['model_views'][view]=store.freeze(path,'part_views')
            if p['model_view_sheet']:
                from ..part_view_images import split_part_sheet
                path=Path(p['model_view_sheet']);path=path if path.is_absolute() else base/path
                split_part_sheet(path)
                p['model_view_sheet']=store.freeze(path,'part_view_sheets')
    with store.transaction() as state:
        if revision:
            state['history'].append(state['scene'])
            state['revision']+=1
            state['revision_count']+=1
        path=store.relative(f'scenes/revision_{state["revision"]:03d}.json')
        write(store.root/path,data)
        state['scene']=path
        state['scene_sha256']=sha(store.root/path)
        state.setdefault('scene_hashes',{})[path]=state['scene_sha256']
        state['status']='ready'
        for r in state['requests'].values():
            if r['status']=='pending': r['status']='superseded'
    (store.path('completion.json')).unlink(missing_ok=True)
    store.event('scene_installed',scene=path)


def current_spec(store):
    state=store.state()
    if sha(store.root/state['scene'])!=state['scene_sha256']:
        raise ValueError('Active scene changed outside a revision transaction')
    return SceneSpec.model_validate(read(store.root/state['scene']))


def request(store, key, fingerprint, kind, context, schema):
    from .part_availability import enabled, request_part, unavailable_schema
    if enabled(store) and request_part(kind,context):
        if kind=='assembly_fit_adjust' and context.get('adjustment_mode')=='contact_fallback':
            context=dict(context,unavailable_policy='Keep this component. Complete explicit visual placement or submit action=unresolved with the required candidate retain/reject decision; contact annotation failure must not discard it.')
        else:
            note=('Contact annotation failure never discards this component. status=unresolved or unavailable transfers it to explicit agent visual placement with contact unverified.'
                  if kind=='assembly_contact_regions' else
                  'If this part cannot continue, submit status=unavailable, reason and observations; remaining parts continue. Visual image criticism alone does not make an image unavailable.')
            context=dict(context,unavailable_policy=note)
            schema=dict(anyOf=[schema,unavailable_schema()], **({'$defs':schema['$defs']} if '$defs' in schema else {}))
    state=store.state()
    for r in state['requests'].values():
        if r['key']==key and r['fingerprint']==fingerprint and r['status'] in ('pending','submitted'):
            if r['status']=='submitted':
                if kind=='review' and r.get('result',{}).get('verdict') in ('revise','revert'):continue
                return r
            return None
    rid=uuid.uuid4().hex
    record=dict(id=rid,key=key,fingerprint=fingerprint,kind=kind,status='pending',created_at=now(),
                scene_sha256=state.get('scene_sha256'),graph_sha256=state.get('graph_sha256'),context=context,response_schema=schema)
    write((store.request_path(rid, kind)/'request.json'),record)
    record['request_sha256']=sha((store.request_path(rid, kind)/'request.json'))
    with store.transaction() as state:
        state['requests'][rid]=record
        state['status']='waiting_for_agent'
    store.event('request_created',request_id=rid,kind=kind)
    return None


def pending(store):
    return [r for r in store.state()['requests'].values() if r['status']=='pending']


@measured('submit', request_arg='request_id')
@operation
def submit(store, request_id, response, request_sha256=None):
    # Serialize submissions and manual revisions with each other. A running worker
    # never holds this lock while waiting for agent input.
    with lock(store.path('.submission.lock')), store.batch_transaction():
        state=store.state();record=state['requests'].get(request_id)
        if record is None: raise ValueError('Unknown request')
        if record['status']=='submitted':
            if record.get('response_hash')==digest(response):return {'status':'already_submitted'}
            raise ValueError('Request already has a different response')
        if record['status']!='pending' or record.get('scene_sha256')!=state.get('scene_sha256') or (record['kind']!='part_views_session' and record.get('graph_sha256')!=state.get('graph_sha256')):
            raise ValueError('Stale request; fetch the current request')
        actual=sha((store.request_path(request_id)/'request.json'))
        if actual!=record['request_sha256'] or (request_sha256 and request_sha256!=actual):
            raise ValueError('Request checksum mismatch')
        kind=record['kind']
        if kind=='part_views_session':
            from .part_view_session import _active
            _active(store,request_id)
        if state.get('workflow') != 'graph':
            raise ValueError('DuetCrafter requires a graph run')
        from .graph_flow import submit_graph_task
        result=submit_graph_task(store,record,response)
        if kind=='assembly_contact_regions' and result.get('status')=='retry_required':
            store.event('contact_annotation_retry_required',request_id=request_id,
                        attempt=result['contact_feedback']['attempt'])
            return dict(status='retry_required',result=result)
        write((store.request_path(request_id)/'response.json'),response)
        with store.transaction() as state:
            state['requests'][request_id].update(status='submitted',submitted_at=now(),response_hash=digest(response),result=result)
        store.event('artifact_submitted',request_id=request_id,kind=kind)
        return dict(status='submitted',result=result)


def _task_start(store,key,fingerprint):
    previous=store.state()['tasks'].get(key,{})
    if previous.get('status')=='failed' and previous.get('fingerprint')==fingerprint:
        raise RuntimeError(f'{key} failed; inspect error then run retry')
    attempt=previous.get('attempt',0)+1
    from .artifact_sequence import next_directory
    category=key.split(':',1)[0]
    parent=store.path('artifacts/'+(category if category=='assembly_render' else key.replace(':','/')))
    directory=next_directory(parent)
    store.task(key,status='running',fingerprint=fingerprint,attempt=attempt,started_at=now(),pid=os.getpid(),error=None)
    store.event('task_started',key=key,attempt=attempt)
    return directory


def _task_done(store,key,fp,paths,result):
    store.task(key,status='complete',fingerprint=fp,outputs=[store.artifact(p) for p in paths],result=result,finished_at=now(),error=None)
    store.event('task_complete',key=key)


@measured('task', key_arg='key')
def run_task(store,key,fp,fn):
    cached=store.cached_task(key,fp)
    if cached is not None:return cached['result']
    directory=_task_start(store,key,fp)
    try:
        paths,result=fn(directory)
        _task_done(store,key,fp,paths,result)
        return result
    except BaseException as e:
        store.task(key,status='failed',error=str(e));store.event('task_failed',key=key,error=str(e))
        raise


def _asset(store,part,kind,image,mesh=None,face_limit=None):
    policy=current_spec(store).policy
    if kind=='texture' and face_limit is not None:
        policy=policy.model_copy(update={'num_faces':min(policy.num_faces,face_limit)})
    regeneration=store.state().get('geometry_regenerations',{}).get(part.id,0) if kind=='geometry' else 0
    if regeneration:
        policy=policy.model_copy(update={'seed':(policy.seed+regeneration) % (2**32)})
    field='mesh' if kind=='geometry' else 'textured_mesh'
    source=getattr(part,field)
    model_views=part.model_views if kind=='geometry' and part.backend in MULTIVIEW_PREPROCESSING else {}
    model_sheet=part.model_view_sheet if model_views else None
    if kind=='geometry' and part.backend in MULTIVIEW_PREPROCESSING and not source:
        from ..multiview import four_keys
        four_keys(model_views)
    fp=digest(dict(kind=kind,source=source,image=image if kind=='texture' or not source else None,
                   backend=part.backend,generation_orientation=part.generation_orientation,model_views={v:sha(store.root/p) for v,p in model_views.items()},
                   model_sheet_sha256=sha(store.root/model_sheet) if model_sheet else None,
                   mesh=mesh,recipe=[x.model_dump() for x in part.recipe] if kind=='geometry' and not source else None,
                   floater_area_ratio=policy.floater_area_ratio if kind=='geometry' and not source else None,
                   regeneration=regeneration,face_limit=face_limit,engine=store.state()['engine_sha256']))
    key=kind+':'+part.id
    if source or (kind=='geometry' and part.backend=='recipe'):
        def perform(out):
            if source:
                path=out/'mesh.glb';shutil.copy2(store.root/source,path)
                paths=[path]
            else:
                from ..geometry.build import export_recipe
                path=export_recipe([x.model_dump() for x in part.recipe],out,policy.floater_area_ratio)
                paths=[path,out/'recipe.json',out/'build.py',out/'raw_mesh.glb',out/'postprocess.json']
            from .assembly_runtime import checked_mesh
            validation=dict(checked_mesh(store,path,textured=kind=='texture'))
            if kind=='texture' and face_limit is not None and validation['faces']>face_limit:raise ValueError('Asset exceeds the prepared triangle limit')
            if kind=='geometry' and not source: validation['postprocess']=read(out/'postprocess.json')
            write(out/'validation.json',validation);paths.append(out/'validation.json')
            reference=str(path.relative_to(store.root)) if path.is_relative_to(store.root) else str(path)
            return paths,dict(mesh=reference,validation=validation)
        return run_task(store,key,fp,perform),None
    if kind=='geometry' and part.backend=='procedural_python':
        raise ValueError('Procedural geometry requires a completed procedural_mesh task')
    config_name='step1x' if kind=='geometry' else 'texture'
    config=store.state()['configs'].get(config_name)
    if config is None:raise ValueError(f'No {config_name} local model config; provide --config-dir')
    # Geometry ignores pose and texture settings. Texture ignores pose; both include input bytes.
    params=({k:getattr(policy,k) for k in ('seed','mesh_resolution','num_faces','num_tokens')} if kind=='geometry'
            else {k:getattr(policy,k) for k in ('seed','num_faces')})
    fp=digest(dict(previous=fp,image_sha256=sha(store.root/image),
                   mesh_sha256=sha(store.root/mesh) if mesh else None,config_sha256=sha(store.root/config),params=params))
    from ..backends.mesh_delivery import CONTRACT
    delivery=dict(renderer=policy.renderer,render_size=policy.render_size,
                  floater_area_ratio=policy.floater_area_ratio,face_limit=face_limit,
                  generation_orientation=part.generation_orientation if kind=='geometry' else 'standard',
                  reference=str(store.root/(part.image or image)),
                  fingerprint=fp)
    fp=digest(dict(previous=fp,delivery_contract=CONTRACT,delivery=delivery))
    if store.cached(key,fp):
        result=store.state()['tasks'][key]['result']
        # Commit already verified the receipt. cached() binds every delivered
        # file, including that receipt, to its accepted hash.
        if result.get('delivery'):return result,None
    previous=store.state()['tasks'].get(key,{})
    if previous.get('status')=='failed' and previous.get('fingerprint')==fp:
        store.task(key,status='interrupted',error='Worker delivery unavailable; regenerate this part')
    out=_task_start(store,key,fp)
    job=dict(id=part.id,key=key,fingerprint=fp,directory=str(out),image=str(store.root/image),
                     mesh=str(store.root/mesh) if mesh else None,config=config,
                     backend=part.backend,generation_orientation=part.generation_orientation,views={v:str(store.root/p) for v,p in model_views.items()},
                     sheet=str(store.root/model_sheet) if model_sheet else None,
                     floater_area_ratio=policy.floater_area_ratio,seed=policy.seed,regeneration=regeneration,face_limit=face_limit,
                     delivery=delivery)
    # A missing host copy/manifest must not replay valid native inference.
    # Reinstall the verified worker bundle when only host bookkeeping is stale.
    existing=previous.get('result',{})
    if previous.get('fingerprint')==fp and existing.get('delivery'):
        from ..backends.mesh_delivery import verify_delivery,DeliveryError
        generated=store.root/existing['mesh']
        try:verify_delivery(generated,kind,part.id,delivery)
        except DeliveryError:pass
        else:
            if generated.with_suffix('.json').is_file():
                _commit_model_output(store,kind,job,generated,existing.get('batch'))
                return store.state()['tasks'][key]['result'],None
    return None,job


def _commit_model_output(store, kind, job, generated, batch):
    """Normal completion, partial-batch salvage and crash recovery share gates."""
    from ..geometry.postprocess import postprocess_mesh, DEFAULT_FLOATER_AREA_RATIO
    out=Path(job['directory']);target=out/'mesh.glb'
    paths=[target,out/'validation.json']
    cleanup=None;conditioning=None
    delivered=None
    if job.get('delivery'):
        from ..backends.mesh_delivery import verify_delivery
        delivered=verify_delivery(generated,kind,job['id'],job['delivery'])
    if kind=='geometry' and job.get('backend') in MULTIVIEW_PREPROCESSING:
        from ..multiview import four_keys
        receipt=read(Path(generated).with_suffix('.json'))
        if receipt.get('backend')!=job['backend'] or receipt.get('input_preprocessing')!=MULTIVIEW_PREPROCESSING[job['backend']]:
            raise ValueError(job['backend']+' requires its audited preprocessing receipt')
        if receipt.get('mesh_sha256')!=sha(generated):raise ValueError('Multiview mesh receipt mismatch')
        four_keys(receipt['preprocessed_views']);four_keys(receipt['views'])
        conditioning=dict(preprocessing=receipt['input_preprocessing'],views={},source_sha256={})
        if job.get('sheet') and job['backend']=='step1x':
            from ..part_view_images import prepare_part_sheet
            prepared,processing=prepare_part_sheet(job['sheet'])
            native=receipt.get('native_input',{});source=native.get('sheet',{})
            if (native.get('source')!='generated_2x2_sheet' or any(native.get(k)!=v for k,v in processing.items())
                    or source.get('sha256')!=sha(job['sheet']) or sha(source['path'])!=source['sha256']):
                raise ValueError('Stored-view sheet preprocessing receipt mismatch')
            for view,path in job['views'].items():
                with Image.open(path) as image:
                    if image.mode!=prepared[view].mode or image.size!=prepared[view].size or image.tobytes()!=prepared[view].tobytes():
                        raise ValueError('Stored view differs from prepared sheet: '+view)
            conditioning.update(native_input=native,encoder_image_size=receipt.get('encoder_image_size'))
        for view,row in receipt['preprocessed_views'].items():
            source=receipt['views'][view]
            if source['sha256']!=sha(job['views'][view]) or sha(source['path'])!=source['sha256']:
                raise ValueError('Multiview input receipt mismatch: '+view)
            if sha(row['path'])!=row['sha256']:raise ValueError('Native conditioning image changed: '+view)
            with Image.open(row['path']) as image:
                image_check(row['path'],image.width)
                if job.get('sheet') and job['backend']=='step1x' and list(image.size)!=receipt.get('encoder_image_size'):
                    raise ValueError('Conditioning size differs from encoder receipt')
            destination=out/'conditioning'/(view+'.png');destination.parent.mkdir(exist_ok=True)
            shutil.copy2(row['path'],destination);paths.append(destination)
            conditioning['views'][view]=str(destination.relative_to(store.root))
            conditioning['source_sha256'][view]=source['sha256']
        write(out/'native_preprocessing.json',conditioning);paths.append(out/'native_preprocessing.json')
        write(out/'model_receipt.json',receipt);paths.append(out/'model_receipt.json')
    worker_preview=None
    if delivered is not None:
        # Keep the worker's finalized bundle in place. Its receipt and hashes
        # establish validation; no host cleanup, mesh load or raster pass.
        target=Path(generated)
        validation=delivered['validation']
        from .asset_integrity import remember_validation,remember_worker_delivery
        remember_validation(store,target,validation,textured=kind=='texture')
        worker_preview=remember_worker_delivery(store,job['id'],target,delivered)
        paths=[p for p in paths if p!=out/'mesh.glb']
        paths.extend([target.with_suffix('.delivery.json'),target.with_suffix('.json')])
        paths.extend(target.parent/row['path'] for row in delivered['files'].values())
    elif kind=='geometry':
        raw=out/'raw_mesh.glb'
        shutil.copy2(generated,raw)
        cleanup=postprocess_mesh(raw,target,job.get('floater_area_ratio',DEFAULT_FLOATER_AREA_RATIO))
        if job.get('generation_orientation')=='hair_reverse_xz':
            from .hair_orientation import restore_mesh
            orientation=restore_mesh(target)
            write(out/'generation_orientation.json',orientation)
            paths.append(out/'generation_orientation.json')
        write(out/'postprocess.json',cleanup)
        paths.extend([raw,out/'postprocess.json'])
    else:
        shutil.copy2(generated,target)
    if delivered is None:
        from .assembly_runtime import checked_mesh
        validation=dict(checked_mesh(store,target,textured=kind=='texture'))
    if job.get('face_limit') is not None and validation['faces']>job['face_limit']:
        raise ValueError('Texture output exceeds the triangle limit; do not simplify away its UVs after texturing')
    if cleanup is not None:validation['postprocess']=cleanup
    write(out/'validation.json',validation)
    _task_done(store,job['key'],job['fingerprint'],paths,
               dict(mesh=str(target.relative_to(store.root)),batch=batch,validation=validation,
                    **({'delivery':str(target.with_suffix('.delivery.json').relative_to(store.root))}
                       if delivered is not None else {}),
                    **({'worker_preview':worker_preview,'preview_options':delivered['options']} if worker_preview else {}),
                    **({'simplification':read(target.parent/delivered['files']['simplification']['path'])}
                       if delivered is not None and kind=='geometry' else {}),
                    **({'conditioning':conditioning} if conditioning else {})))


def _batch(store,kind,jobs,policy,gpu,*,isolated=False,resource_attempt=0,batch_attempt=0):
    if not jobs:return
    groups={}
    for job in jobs:
        backend=job.get('backend','step1x') if kind=='geometry' else 'texture'
        groups.setdefault((backend,job['config'],None if backend=='step1x' else job.get('seed',policy.seed)),[]).append(job)
    if len(groups)>1:
        for group in groups.values():_batch(store,kind,group,policy,gpu)
        return
    from ..backends.local import run_batch,ModelResourceError,ModelIntegrityError
    from .part_availability import enabled,skip,PartSkipped
    persistent=kind=='geometry' and jobs[0].get('backend')=='step1x'
    policy=policy.model_copy(update={'seed':jobs[0].get('seed',policy.seed)})
    from .artifact_sequence import next_directory
    directory=next_directory(store.path('batches')/kind)
    for job in jobs:
        store.task(job['key'],batch=str(directory.relative_to(store.root)))
    def commit(job, result):
        _commit_model_output(store,kind,job,result/(job['id']+'.glb'),str(directory.relative_to(store.root)))
    part_failures=[]
    try:
        options={'continue_on_error':True} if persistent and enabled(store) else {}
        config_path=store.root/jobs[0]['config']
        # Metadata collection adds no new input prerequisite. The configured
        # backend retains responsibility for validating its own configuration.
        configuration=read(config_path) if config_path.is_file() else {}
        backend=jobs[0].get('backend','step1x') if kind=='geometry' else 'texture'
        with model_call(store,kind=kind,source='local_backend',provider='local',
                        requested_model=backend,model=backend,
                        requested_model_version=configuration.get('model_version'),tokens_applicable=False,
                        configuration_sha256=sha(config_path) if config_path.is_file() else None,
                        model_path=configuration.get('model_path'),
                        items=len(jobs),evidence=str(directory/'invocation.json')) as receipt:
            result=run_batch(kind,jobs,directory,config_path,policy,gpu,**options)
            metadata_path=result/'metadata/run.json'
            if metadata_path.is_file():
                metadata=read(metadata_path)
                if metadata.get('status')=='complete_with_errors':receipt['status']='partial'
                receipt['model_version']=metadata.get('model_version')
        for job in jobs:
            error_path=result/(job['id']+'.error.json')
            if persistent and error_path.is_file():
                failure=read(error_path)
                if failure.get('part_id')!=job['id']:raise ValueError('Worker failure receipt belongs to another part')
                part_failures.append((job,failure,error_path))
            else:commit(job,result)
    except BaseException as e:
        if isinstance(e,ModelIntegrityError):raise
        # Salvage only complete, validated per-part exports from an interrupted batch.
        for job in jobs:
            if store.state()['tasks'][job['key']]['status']=='complete':continue
            result=directory/'result'
            try:
                if (result/(job['id']+'.json')).is_file() and (result/(job['id']+'.glb')).is_file():
                    commit(job,result)
                    continue
            except Exception:
                pass
            store.task(job['key'],status='failed',error=str(e))
        from ..backends.mesh_delivery import DeliveryError
        failed=[j for j in jobs if store.state()['tasks'][j['key']]['status']!='complete']
        if isinstance(e,DeliveryError) and failed and batch_attempt<1:
            store.event('model_delivery_retry',kind=kind,parts=[j['id'] for j in failed],reason=str(e))
            return _batch(store,kind,failed,policy,gpu,resource_attempt=resource_attempt,batch_attempt=batch_attempt+1)
        if isinstance(e,Exception) and enabled(store):
            failed=[j for j in jobs if store.state()['tasks'][j['key']]['status']!='complete']
            if not failed:return
            if isinstance(e,ModelResourceError) and resource_attempt<2:
                import time
                delay=30*(resource_attempt+1)
                store.event('model_resource_retry',kind=kind,parts=[j['id'] for j in failed],
                    attempt=resource_attempt+1,delay_seconds=delay,reason=str(e))
                for job in failed:store.task(job['key'],resource_retries=resource_attempt+1)
                time.sleep(delay)
                return _batch(store,kind,failed,policy,gpu,isolated=isolated,resource_attempt=resource_attempt+1,batch_attempt=batch_attempt)
            if isinstance(e,ModelResourceError) and os.environ.get('DUET_RETRY_BUSY_GPU')=='1':
                # Leave the failed model tasks retryable, never auto-skip a whole batch.
                raise
            if persistent and not isinstance(e,ModelResourceError) and batch_attempt<1:
                store.event('model_batch_retry',kind=kind,parts=[j['id'] for j in failed],
                            attempt=batch_attempt+1,reason=str(e),strategy='reuse_remaining_batch')
                return _batch(store,kind,failed,policy,gpu,resource_attempt=resource_attempt,batch_attempt=batch_attempt+1)
            if persistent or isinstance(e,ModelResourceError) or isolated or len(jobs)==1:
                for job in failed:skip(store,job['id'],kind,str(e),evidence={'batch':str(directory.relative_to(store.root))})
            else:
                for job in failed:
                    try:_batch(store,kind,[job],policy,gpu,isolated=True)
                    except PartSkipped:pass
            if any(j['id'] in store.state().get('skipped_parts',{}) for j in failed):raise PartSkipped(kind) from e
            return
        raise
    else:
        for job,failure,path in part_failures:
            message=failure['error']
            store.task(job['key'],status='failed',error=message)
            if not enabled(store):raise ValueError(message)
            skip(store,job['id'],kind,message,evidence={'batch':str(directory.relative_to(store.root)),
                                                      'failure':str(path.relative_to(store.root))})
        if part_failures:raise PartSkipped(kind)


@measured('build_assets', stage='generate')
def build_assets(store,spec,images,gpu,aliases=None,geometry_ready=None,face_limit=None):
    aliases=aliases or {}
    parts=[p for p in spec.parts if p.id not in aliases]
    preparation_key=digest(dict(scene=store.state().get('scene_sha256'),parts=[p.model_dump() for p in parts],
        aliases=aliases,face_limit=face_limit,images=images,epoch=store.external_epoch,
        regenerations=store.state().get('geometry_regenerations',{})))
    prepared_cache=getattr(store,'_prepared_assets',None)
    if (prepared_cache and prepared_cache['key']==preparation_key and
        all(store.cached(key,fp) for key,fp in prepared_cache['dependencies'].items())):
        geometry=prepared_cache['geometry'];prepared=prepared_cache['prepared']
        if geometry_ready and geometry_ready({p.id:geometry[aliases.get(p.id,p.id)] for p in spec.parts}) is False:return None
        if prepared_cache.get('sources') is not None:return prepared_cache['sources']
        return _texture_assets(store,spec,parts,images,gpu,aliases,geometry,prepared,face_limit,prepared_cache)
    from .part_availability import call
    geometry={};jobs=[]
    for part in parts:
        result,job=call(store,part.id,'geometry',_asset,store,part,'geometry',images[part.id],face_limit=face_limit)
        if job:jobs.append(job)
        else:geometry[part.id]=result['mesh']
    _batch(store,'geometry',jobs,spec.policy,gpu)
    for job in jobs:geometry[job['id']]=store.state()['tasks'][job['key']]['result']['mesh']
    prepared={}
    if face_limit is not None:
        from .mesh_simplification import prepare_geometry
        for part in parts:
            task=store.state()['tasks'].get('geometry:'+part.id,{}).get('result',{})
            if task.get('delivery') and task.get('mesh')==geometry[part.id]:
                prepared[part.id]=dict(mesh=task['mesh'],validation=task['validation'],simplification=task['simplification'])
            else:
                prepared[part.id]=call(store,part.id,'simplify_geometry',prepare_geometry,store,part.id,geometry[part.id],face_limit)
            geometry[part.id]=prepared[part.id]['mesh']
    dependency_keys={kind+':'+p.id for kind in ('geometry','simplify_geometry') for p in parts}
    dependencies={key:task['fingerprint'] for key,task in store.state()['tasks'].items() if key in dependency_keys}
    prepared_cache=store._prepared_assets=dict(key=preparation_key,geometry=geometry,prepared=prepared,dependencies=dependencies)
    if geometry_ready:
        if geometry_ready({p.id:geometry[aliases.get(p.id,p.id)] for p in spec.parts}) is False:
            return None
    return _texture_assets(store,spec,parts,images,gpu,aliases,geometry,prepared,face_limit,prepared_cache)


def _texture_assets(store,spec,parts,images,gpu,aliases,geometry,prepared,face_limit,prepared_cache):
    from .part_availability import call
    sources=dict(geometry)
    if spec.policy.texture:
        jobs=[]
        for part in parts:
            texture_part=part
            if face_limit is not None and part.textured_mesh:
                # Imported high-resolution textured files stay frozen. Reuse is
                # valid only when the prepared geometry and texture fit the cap;
                # otherwise generate a new real texture on the prepared input.
                # Reuse the imported asset's structural metadata. Full mesh
                # acceptance belongs to assembly preflight, not each advance.
                from .assembly_runtime import imported_face_count
                oversized=imported_face_count(store,part.textured_mesh)>face_limit
                if prepared[part.id]['simplification']['simplified'] or oversized:
                    texture_part=part.model_copy(update={'textured_mesh':None})
            texture_image = (part.model_views['front'] if part.generation_orientation == 'hair_reverse_xz'
                             and part.model_views else images[part.id])
            result,job=call(store,part.id,'texture',_asset,store,texture_part,'texture',texture_image,geometry[part.id],face_limit=face_limit)
            if job:jobs.append(job)
            else:sources[part.id]=result['mesh']
        texture_policy=spec.policy if face_limit is None else spec.policy.model_copy(update={'num_faces':min(spec.policy.num_faces,face_limit)})
        _batch(store,'texture',jobs,texture_policy,gpu)
        for job in jobs:sources[job['id']]=store.state()['tasks'][job['key']]['result']['mesh']
    prepared_cache['sources']={p.id:sources[aliases.get(p.id,p.id)] for p in spec.parts}
    from .neural_outputs import publish_classic_sources
    publish_classic_sources(store, parts, geometry, sources)
    for part in parts:
        key='texture:'+part.id;task=store.state()['tasks'].get(key)
        if spec.policy.texture and task:prepared_cache['dependencies'][key]=task['fingerprint']
    return prepared_cache['sources']


def build_model_checks(store,spec,sources,gpu,stage='model_checks'):
    """Render validated part meshes before assembly; pose changes reuse evidence."""
    from ..render.views import part_previews
    preview_folder,preview_key=(('mesh','geo_four_views') if stage=='geometry_checks' or not spec.policy.texture
                                else ('textured_mesh','textured_four_views'))
    references={p.id:str(store.root/p.image) for p in spec.parts if p.image}
    # Legacy generated images are recorded in image tasks rather than SceneSpec.
    for p in spec.parts:
        if p.id not in references:
            image=store.state()['tasks'].get('image:'+p.id,{}).get('result',{}).get('image')
            if image:references[p.id]=str(store.root/image)
    fp=digest(dict(sources={k:sha(store.root/v) for k,v in sources.items()},source_paths=sources,
                   references={k:sha(v) for k,v in references.items()},order=spec.decomposition_order,
                   renderer=spec.policy.renderer,size=spec.policy.render_size,texture=spec.policy.texture,
                   preview_layout='native_2x2_v1'))
    def build(out):
        from .assembly_runtime import runtime,checked_mesh
        from .asset_integrity import IMAGE_KEYS, image_paths
        from ..render.views import sheet
        from ..render.raster import configure_gpu
        configure_gpu(gpu)
        parts={}
        for pid in spec.decomposition_order:
            source=str(store.root/sources[pid])
            kind='texture' if stage!='geometry_checks' and spec.policy.texture else 'geometry'
            asset=store.state()['tasks'].get(kind+':'+pid,{}).get('result',{})
            preview=asset.get('worker_preview')
            options=asset.get('preview_options',{})
            if (preview and asset['mesh']==sources[pid] and options.get('renderer')==spec.policy.renderer
                    and options.get('render_size')==spec.policy.render_size
                    and all(Path(path).is_file() for path in image_paths(preview))):
                for path in image_paths(preview):
                    shutil.copy2(path,out/Path(path).name)
                record={**preview, **{key:Path(preview[key]).name for key in IMAGE_KEYS if key in preview}}
                record['views']={view:{key:Path(path).name for key,path in row.items()}
                                 for view,row in preview['views'].items()}
                parts[pid]=record
                continue
            part_fp=digest(dict(source=sha(source),reference=sha(references[pid]) if pid in references else None,
                renderer=spec.policy.renderer,size=spec.policy.render_size,texture=spec.policy.texture,
                preview_layout='native_2x2_v1'))
            def render_part(directory):
                mesh=runtime(store).source(pid,source)
                one=spec.model_copy(update=dict(parts=[p for p in spec.parts if p.id==pid],decomposition_order=[pid]))
                result=part_previews(one,{pid:source},directory,references,
                    loaded={pid:mesh},validations={pid:checked_mesh(store,source,textured=spec.policy.texture,loaded=mesh)},aggregate=False)
                return sorted(p for p in directory.iterdir() if p.is_file()),dict(directory=str(directory.relative_to(store.root)),part=result['parts'][pid])
            from .part_availability import call
            item=call(store,pid,stage,run_task,store,stage+':'+pid,part_fp,render_part)
            origin=store.root/item['directory']
            store.publish_views('generate/'+preview_folder+'/'+pid,
                {'four_views':str((origin/item['part'][preview_key]).relative_to(store.root))})
            for path in origin.iterdir():
                if path.is_file() and path.name!='part_previews.json':shutil.copy2(path,out/path.name)
            parts[pid]=item['part']
        manifest=dict(parts=parts,note='Independent per-part cache; pixels do not imply approval.')
        write(out/'part_previews.json',manifest)
        for key,mode in [('geo','clay'),('textured','textured')]:
            sheet([out/parts[p][key] for p in spec.decomposition_order],spec.decomposition_order,out/f'parts_{mode}.png')
            sheet([out/parts[p][key+'_four_views'] for p in spec.decomposition_order],spec.decomposition_order,out/f'parts_{mode}_four_views.png',tile=640)
        records={}
        for pid,record in manifest['parts'].items():
            record=dict(record,mesh=sources[pid])
            for key in ('geo','textured','reference','comparison','geo_four_views','textured_four_views'):
                if key in record:record[key]=str((out/record[key]).relative_to(store.root))
            record['views']={v:{k:str((out/p).relative_to(store.root)) for k,p in row.items()}
                             for v,row in record['views'].items()}
            records[pid]=record
        result=dict(directory=str(out.relative_to(store.root)),parts=records,
                    stage=stage,visual_acceptance='not_evaluated')
        write(out/(stage+'.json'),result)
        return sorted(p for p in out.rglob('*') if p.is_file()),result
    result=run_task(store,stage,fp,build)
    write(store.path(stage+'.json'),result)
    for pid,record in result['parts'].items():
        store.publish_views('generate/'+preview_folder+'/'+pid,{'four_views':record[preview_key]})
        source_path=store.root/sources[pid]
        local_delivery=(record.get('worker_delivery') and source_path.resolve().is_relative_to(store.root.resolve())
                        and source_path.with_suffix('.delivery.json').is_file())
        if not record.get('integrity_reused') or local_delivery:
            from ..render.cache import model_descriptor, publish, MODEL_FILES
            from .part_availability import call
            origin=(store.root/record['worker_preview_directory'] if local_delivery
                    else (store.root/record['geo']).parent)
            def adjacent_cache():
                cached=publish(store.root/sources[pid],
                    model_descriptor(store.root/sources[pid],spec.policy.renderer,spec.policy.render_size),
                    {name:origin/(pid+'_'+name) for name in MODEL_FILES})
                if cached['status']!='saved':raise ValueError('Cannot persist mesh-adjacent render cache: '+str(cached))
            call(store,pid,stage,adjacent_cache)
    return result


@measured('build_assembly', stage='assemble')
def build_assembly(store,spec,sources,gpu):
    from .assembly_runtime import session, runtime
    from .direct_assembly import enabled as direct_mode
    from .graph_flow import policy
    studio_enabled = (store.state().get('workflow') == 'graph' and direct_mode(policy(store))
                      and policy(store).final_renderer != 'assembly')
    active=session(store)
    resident=runtime(store)
    if active and resident.final_candidate is not None:
        from ..render.blender import render_contract
        studio_contract = render_contract() if studio_enabled else None
        cached=resident.final_candidate
        if (cached['result']['report']['previews'].get('render_contract') == studio_contract
                and store.cached('assembly',cached['fingerprint'])):return cached['result']
        resident.final_candidate=None
    model_checks=active['model_checks'] if active else build_model_checks(store,spec,sources,gpu)
    graph = None
    if store.state().get('workflow') == 'graph':
        from .graph_flow import current_graph, policy
        from .part_availability import execution_graph
        graph = execution_graph(store,current_graph(store))
    sequence_result=None
    if graph is not None:
        from .landmark_assembly import assemble as assemble_graph_parts
        sequence_result=assemble_graph_parts(store,graph,spec,sources,store.path('checks/assembly_sequence'),policy(store))
        if sequence_result is None:return None
    # Blender is required only when the assembly has actually finished.
    from ..render.blender import render_contract
    studio_contract = render_contract() if studio_enabled else None
    # The graph includes assembly order and physical/deformation metadata.
    fp=digest(dict(scene=spec.model_dump(),sources={k:sha(store.root/v) for k,v in sources.items()},
                   graph=graph.model_dump() if graph else None,
                   model_checks=model_checks['directory'],sequence=sequence_result[2] if sequence_result else None,
                   final_render=studio_contract))
    def build(out):
        from ..assembly.scene import assemble
        from ..render.views import previews
        absolute={k:str(store.root/v) for k,v in sources.items()}
        placed_spec = spec
        sequence = None
        if graph is not None:
            placed_spec,absolute,sequence = sequence_result
            write(out/'sequence/sequence.json',sequence)
        loaded=runtime(store).assembled if sequence is not None and sequence.get('assembly_pipeline')=='landmark_regions' else None
        visible,report=assemble(placed_spec,absolute,out/'assembly',loaded=loaded,encoder=runtime(store).texture_encoder)
        if sequence is not None:
            report['sequential_assembly'] = sequence
            report['collision_check'] = 'contact measurements and visual placement recorded per assembled part'
        from ..render.raster import configure_gpu
        configure_gpu(gpu)
        if sequence is not None and sequence.get('assembly_pipeline')=='landmark_regions':
            from ..assembly.landmark_pose import final_previews,original_mask_metrics
            if studio_contract is not None:
                from ..render.blender import final_colors, render_final
                planned = current_graph(store)
                render_final(out/'assembly/assembled.glb', out/'previews',
                    final_colors(planned.assembly_order(), planned.groups, nodes=planned.nodes), contract=studio_contract,
                    parts_directory=store.root/model_checks['directory'])
            else:
                final_previews(loaded, sequence['cameras'],
                    {v:str(store.root/p) for v,p in graph.reference_views.items()},
                    out/'previews',spec.policy.render_size,query_cache=runtime(store).queries,
                    prepared=sequence.get('complete_scene_previews') or sequence['steps'][-1]['previews'],
                    parts_directory=store.root/model_checks['directory'])
            metrics=original_mask_metrics(loaded,
                sequence['cameras']['front'],store.root/store.state()['reference'],
                store.root/store.state()['render_reference'],store.state()['reference_frame'],
                out/'previews/original_mask_diagnostic',spec.policy.render_size,query_cache=runtime(store).queries)
        else:
            metrics=previews(spec,absolute,visible,store.root/store.state().get('render_reference',store.state()['reference']),out/'previews',store.root/model_checks['directory'])
        report['metrics']=metrics;report['texture_requested']=spec.policy.texture
        report['model_checks']=model_checks
        report['previews']=read(out/'previews/preview_manifest.json')
        report['visual_review']='performed_during_part_assembly'
        write(out/'report.json',report)
        # Rebuild assembly from frozen part sources and scene, without model inference.
        write(out/'scene.json',placed_spec.model_dump())
        write(out/'sources.json',{k:os.path.relpath(v,out) for k,v in absolute.items()})
        return sorted(p for p in out.rglob('*') if p.is_file()),dict(directory=str(out.relative_to(store.root)),report=report)
    result=run_task(store,'assembly',fp,build)
    if active:resident.final_candidate=dict(fingerprint=fp,result=result)
    return result


@measured('advance')
@operation
def advance(store, gpu='auto'):
    if store.state()['engine_sha256']!=engine_hash():
        raise ValueError('Harness code changed since run creation; resume with the same code version or create a new run')
    if store.state().get('workflow') != 'graph':
        raise ValueError('DuetCrafter requires a graph run')
    from .graph_flow import advance_graph
    from .part_availability import PartSkipped
    try:
        return advance_graph(store,gpu)
    except PartSkipped:
        return 'ready'


def recover_batches(store):
    """Recover exported parts after a controller crash; never duplicate a live worker."""
    for key, task in store.state()['tasks'].items():
        if task.get('status') not in ('running','interrupted') or not task.get('batch'):
            continue
        batch=store.root/task['batch']
        process=batch/'process.json'
        if process.is_file():
            pid=read(process)['pid']
            cmd=Path(f'/proc/{pid}/cmdline')
            if cmd.is_file() and b'duetcrafter.backends.' in cmd.read_bytes():
                raise RuntimeError(f'Previous model worker {pid} is still running; resume after it exits')
        invocation=batch/'invocation.json'
        if not invocation.is_file():continue
        for job in read(invocation)['jobs']:
            if job.get('key')!=key or job.get('fingerprint')!=task['fingerprint']:continue
            generated=batch/'result'/(job['id']+'.glb')
            receipt=generated.with_suffix('.json')
            if not generated.is_file() or not receipt.is_file():continue
            from ..backends.mesh_delivery import DeliveryError
            try:_commit_model_output(store,key.split(':',1)[0],job,generated,task['batch'])
            except DeliveryError as exc:
                store.task(key,status='interrupted',error=str(exc))
                store.event('task_delivery_invalid',key=key,error=str(exc))
                continue
            store.event('task_recovered',key=key)


@measured('runner')
def run(store, gpu='auto', watch=False):
    from ..render.raster import configure_gpu
    configure_gpu(gpu)
    with lock(store.path('.worker.lock'),blocking=False):
        while True:
            try:
                with lock(store.path('.submission.lock')), store.operation():
                    store.state()  # Notice another writer before deciding recovery.
                    if getattr(store, '_runner_epoch', None) != store.external_epoch:
                        recover_batches(store)
                        # A dead worker may have left running tasks. Unique attempt dirs make restart safe.
                        with store.transaction() as state:
                            interrupted_assembly = any(key.startswith('assembly') and task['status']=='running'
                                                       for key, task in state['tasks'].items())
                            if interrupted_assembly or state['status']=='failed':
                                from .assembly_runtime import restart_unfinished
                                restart_unfinished(store,state)
                            for task in state['tasks'].values():
                                if task.get('status')=='running':task['status']='interrupted'
                        store._runner_epoch=store.external_epoch
                    status=advance(store,gpu)
            except BaseException as e:
                with store.transaction() as state:state.update(status='failed',error=str(e))
                store.event('run_failed',error=str(e))
                raise
            if status.startswith('complete') or status.startswith('stopped'):return status
            if status=='ready':continue
            if not watch:return status
            while pending(store):
                time.sleep(1)


@measured('retry')
def retry(store):
    from .assembly_runtime import restart_unfinished
    with lock(store.path('.worker.lock'),blocking=False), lock(store.path('.submission.lock')):
        with store.transaction() as state:
            restart_unfinished(store,state)
            for t in state['tasks'].values():
                if t.get('status') in ('failed','interrupted'):t['status']='pending'
            state['status']='ready';state.pop('error',None)
        store.event('retry_requested')
