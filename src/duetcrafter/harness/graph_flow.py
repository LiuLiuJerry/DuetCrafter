"""Graph -> reviewed atomic part images -> geometry/texture -> measured assembly loop."""
from pathlib import Path
import numpy as np
from PIL import Image
from ..graph import PartGraph, GraphPolicy
from ..schemas import SceneSpec
from ..evaluation import image_check
from .storage import read,write,sha,digest,now

KINDS={'assembly_projection_rework','assembly_initial_pose','assembly_fit_adjust','assembly_deform_step','assembly_contact_regions','assembly_camera','reference_mask'}


def connection_summary(graph, final_checks):
    """Expose existing final contact measurements without resampling geometry."""
    if final_checks is None:raise ValueError('Final assembly geometry checks are required')
    if final_checks.get('contact_region_evaluation',{}).get('status')=='disabled_by_ablation':
        return dict(edges=[dict(parent=e.parent,child=e.child,relation=e.relation,connection_type=e.connection_type,
            evaluation='agent_four_view_review' if e.connection_type=='fit' else 'disabled_by_ablation',
            passed=None,evidence_present=False) for e in graph.edges],
            contact_passed=None,passed=None,method='Agent visual placement; contact-region checks disabled by explicit ablation policy')
    disabled={(e['parent'],e['child']) for e in final_checks.get('contact_region_evaluation',{}).get('edges',[])}
    visual={(e['parent'],e['child']) for e in final_checks.get('visual_only_connections',[])}
    rows=[]
    for edge in graph.edges:
        row=dict(parent=edge.parent,child=edge.child,relation=edge.relation,connection_type=edge.connection_type)
        if (edge.parent,edge.child) in disabled:
            row.update(evaluation='disabled_by_ablation',passed=None,evidence_present=False)
        elif (edge.parent,edge.child) in visual:
            row.update(evaluation='independent_visual_review',passed=None,evidence_present=False)
        elif edge.connection_type=='fit':
            row.update(evaluation='agent_four_view_review',passed=None)
        else:
            measured=[r for r in final_checks['connections'] if (r['parent'],r['child'])==(edge.parent,edge.child)]
            row.update(evaluation='annotated_contact_geometry',passed=bool(measured) and all(r['passed'] for r in measured),
                evidence_present=bool(measured))
            unverified=[r for r in final_checks.get('unverified_connections',[])
                        if (r['parent'],r['child'])==(edge.parent,edge.child)]
            if unverified:
                row.update(evaluation='agent_visual_fallback',passed=False,evidence_present=False,
                    contact_status='unverified',annotation_status=unverified[0]['annotation_status'],
                    observations=unverified[0]['observations'])
        rows.append(row)
    active=[r for r in rows if r['evaluation']!='disabled_by_ablation']
    tested=[r for r in active if r['connection_type'] in ('slot','hang') and r['evaluation']!='independent_visual_review']
    return dict(edges=rows,contact_passed=None if visual and not tested else all(r['passed'] for r in tested),
        passed=all(r['passed'] is True for r in active),method='Measurements captured when each part finishes assembly')


def policy(store):
    s=store.state()
    if digest(s['graph_policy'])!=s['graph_policy_sha256'] or ((store.path('graph_policy.json')).exists() and digest(read(store.path('graph_policy.json')))!=s['graph_policy_sha256']):raise ValueError('Graph acceptance policy changed')
    raw=dict(s['graph_policy'])
    from .connection_policy import require_current_policy
    require_current_policy(raw)
    return GraphPolicy.model_validate(raw)


def current_graph(store):
    s=store.state()
    if sha(store.root/s['graph'])!=s['graph_sha256'] or sha(store.path('graph.json'))!=s['graph_sha256']:
        raise ValueError('graph.json changed outside the task submission transaction')
    return PartGraph.model_validate(read(store.root/s['graph']))


def install_graph(store, graph, base=None):
    from .symmetry import share_templates
    from ..graph import enforce_fit_deformable
    graph=enforce_fit_deformable(PartGraph.model_validate(graph));cfg=policy(store)
    if len(graph.nodes)>cfg.max_parts:raise ValueError('Graph exceeds max_parts')
    raw=share_templates(graph.model_dump())
    data=PartGraph.model_validate(raw).model_dump();base=Path(base or store.root).resolve()
    for node in data['nodes']:
        for key in ('image','image_four_views','image_view_sheet','mesh','textured_mesh','visible_mask','cage'):
            if node[key]:
                p=Path(node[key]);p=p if p.is_absolute() else base/p
                if key=='image':
                    with Image.open(p) as image:size=(image.width)
                    image_check(p,None if node['shape_class']=='regular' else size)
                node[key]=store.freeze(p,key)
        if node.get('procedural'):
            for key in ('script','parameters'):
                p=Path(node['procedural'][key]);p=p if p.is_absolute() else base/p
                if sha(p)!=node['procedural'][key+'_sha256']:raise ValueError('Procedural input hash mismatch')
                node['procedural'][key]=store.freeze(p,'procedural_'+key)
        for view, value in node['assembly_visible_masks'].items():
            p=Path(value);p=p if p.is_absolute() else base/p
            node['assembly_visible_masks'][view]=store.freeze(p,'assembly_visible_mask')
        for row in node['views'].values():
            for key in ('image','cropped_image','placed_image','overlay','comparison'):
                if row.get(key):
                    path=Path(row[key]);path=path if path.is_absolute() else base/path
                    row[key]=store.freeze(path,'part_views' if key=='image' else 'part_view_'+key)
    for view,value in data['reference_views'].items():
        path=Path(value);path=path if path.is_absolute() else base/path
        data['reference_views'][view]=store.freeze(path,'reference_views')
    with store.transaction() as s:
        version=s.get('graph_revision',-1)+1
        path=store.relative(f'graphs/{version:04d}.json')
        write(store.root/path,data);write(store.path('graph.json'),data)
        s.update(graph=path,graph_revision=version,graph_sha256=sha(store.root/path),status='ready')
        from .part_view_session import basis
        installed=PartGraph.model_validate(data)
        nodes={n.id:n for n in installed.nodes}
        for r in s['requests'].values():
            if r['status']!='pending':continue
            if r['kind']=='part_views_session':
                node=nodes.get(r['context']['part']['id'])
                if node is not None and r['context'].get('session_basis')==basis(store,node,installed):continue
            r['status']='superseded'
    store.publish_views('plan/views', data['reference_views'])
    for node in data['nodes']:
        store.publish_views('decompose/mv_images/'+node['id'], {v:r['image'] for v,r in node['views'].items()})
        store.publish_views('decompose/mv_images/'+node['id'], {'four_views':node.get('image_four_views')})
    store.event('graph_updated',revision=version,nodes=len(graph.nodes))


def set_reference_mask(store, mask):
    original=Image.open(store.root/store.state()['reference']).convert('RGBA')
    mask=np.asarray(mask)>127
    if mask.shape!=(original.height,original.width) or not mask.any():raise ValueError('Mask must be nonempty and match original dimensions')
    ys,xs=np.nonzero(mask);bbox=[int(xs.min()),int(ys.min()),int(xs.max()+1),int(ys.max()+1)]
    rgba=np.array(original);rgba[:,:,3]=(mask*255).astype('uint8')
    crop=Image.fromarray(rgba).crop(bbox);side=max(crop.size)
    normalized=Image.new('RGBA',(side,side));normalized.paste(crop,((side-crop.width)//2,(side-crop.height)//2))
    path=store.path('reference_normalized.png');normalized.save(path)
    frozen=store.freeze(path,'reference_normalized')
    with store.transaction() as s:
        s['render_reference']=frozen
        s['reference_frame']=dict(original_bbox=bbox,side_pixels=side,
             padding=[(side-crop.width)//2,(side-crop.height)//2],axes='x right, y up, z toward camera',
             units='longest foreground dimension is 2; bbox=[xmin,ymin,zmin,xmax,ymax,zmax]')


def initialize(store, graph=None, config=None, base=None):
    from ..pipeline import resolve_policy
    effective=resolve_policy(config)
    cfg=GraphPolicy.model_validate(effective)
    with store.transaction() as s:
        s.update(graph_policy=cfg.model_dump(),graph_policy_sha256=digest(cfg.model_dump()),
                 graph=None,graph_revision=-1,assembly_iteration=0,part_checks={},
                 part_view_sessions={},part_view_selected={},part_view_generation_counts={})
    write(store.path('graph_policy.json'),cfg.model_dump())
    schemas=read(store.path('schemas.json'))
    schemas.update(graph=PartGraph.model_json_schema(),graph_policy=GraphPolicy.model_json_schema())
    from .procedural import Program
    schemas['procedural_mesh']=Program.model_json_schema()
    from .multiview_flow import SCHEMAS
    schemas.update(SCHEMAS)
    from .landmark_assembly import SCHEMAS as ASSEMBLY_SCHEMAS
    schemas.update(ASSEMBLY_SCHEMAS)
    from .visual_deformation import SCHEMAS as DEFORM_SCHEMAS
    schemas.update(DEFORM_SCHEMAS)
    from .visual_fit import KIND, SCHEMA
    schemas[KIND]=SCHEMA
    write(store.path('schemas.json'),schemas)
    with Image.open(store.root/store.state()['reference']) as im:
        if 'render_reference' not in store.state() and 'A' in im.getbands() and im.getchannel('A').getbbox() is not None and im.getchannel('A').getextrema()[0]<255:
            set_reference_mask(store,im.getchannel('A'))
    if graph is not None:
        install_graph(store,graph,base)
        from .multiview_flow import valid_box
        from ..multiview import four_keys
        imported=current_graph(store)
        four_keys(imported.reference_views);four_keys(imported.view_frames)
        # Imported references are immutable observation canvases, not model
        # conditioning cutouts. White-background RGB references are valid;
        # generated part sheets still require genuine transparent RGBA.
        sizes=set()
        for p in imported.reference_views.values():
            with Image.open(store.root/p) as image:
                image.load()
                if image.mode not in ('RGB','RGBA') or image.width!=image.height or image.width<64:
                    raise ValueError('Imported references require square RGB/RGBA canvases of at least 64 pixels')
                sizes.add(image.size)
        if len(sizes)!=1:raise ValueError('Imported reference views must share their canvas')
        size=next(iter(sizes))
        if any(not (0<=f.cx<=size[0] and 0<=f.cy<=size[1]) for f in imported.view_frames.values()):
            raise ValueError('Imported view origin outside source canvas')
        with Image.open(store.root/store.state()['reference']) as original:original_size=original.size
        for node in imported.nodes:
            if node.image_box is not None:valid_box(node.image_box,original_size)
            if node.views:
                four_keys(node.views)
                for row in node.views.values():valid_box(row.image_box,size)
        value=dict(views=imported.reference_views,frames={v:f.model_dump() for v,f in imported.view_frames.items()},
                   observations=['Imported immutable four-view references'])
        with store.transaction() as s:s['multiview_reference']=value
        write(store.path('reference_views.json'),value)




def image_fingerprint(store,node):
    from .multiview_flow import image_fingerprint as fingerprint
    return fingerprint(store,node)


def submit_graph_task(store,record,response):
    kind=record['kind']
    if response.get('status')=='unavailable':
        from .part_availability import submit_unavailable
        return submit_unavailable(store,record,response)
    if kind=='assembly_projection_rework':
        from .projection_rework import submit
        return submit(store,record,response)
    if kind=='assembly_fit_adjust':
        from .visual_fit import submit
        return submit(store,record,response)
    if kind=='graph_neighbors':
        from .graph_neighbors import submit_neighbors
        return submit_neighbors(store,record,response)
    from .visual_deformation import KINDS as DEFORM_KINDS,submit_task as submit_deformation
    if kind in DEFORM_KINDS:return submit_deformation(store,record,response)
    from .landmark_assembly import KINDS as ASSEMBLY_KINDS,submit_task as submit_assembly
    if kind in ASSEMBLY_KINDS:return submit_assembly(store,record,response)
    if kind=='procedural_mesh':
        from .procedural import submit
        return submit(store,record,response)
    from .multiview_flow import KINDS as MV_KINDS,submit_task
    if kind in MV_KINDS:
        return submit_task(store,record,response)
    if kind=='reference_mask':
        if set(response)!={'mask','observations'} or not response['observations']:raise ValueError('Mask and observations required')
        im=Image.open(response['mask'])
        mask=im.getchannel('A') if im.mode=='RGBA' else im.convert('L')
        set_reference_mask(store,mask)
        return {'reference_frame':store.state()['reference_frame']}
    raise ValueError('Unsupported graph task')


def _request(store,key,kind,context,schema,fp=None):
    from .engine import request,prompt
    cfg=policy(store)
    context=dict(context,instructions=prompt(kind,policy=cfg,
                                             decomposition_level=cfg.decomposition_level))
    context['execution_policy']=dict(quality_failure=policy(store).quality_failure,merge_checks=policy(store).merge_checks)
    request_fp=digest(dict(logical=fp or digest(context),graph_revision=store.state().get('graph_revision'),scene_sha256=store.state().get('scene_sha256')))
    request(store,key,request_fp,kind,context,schema)
    return 'waiting_for_agent'


def derived_scene(store,graph):
    cfg=policy(store);side=store.state()['reference_frame']['side_pixels'];nodes=[]
    with Image.open(store.root/graph.reference_views['front']) as image:width,height=image.size
    for node in graph.nodes:
        from .multiview_flow import valid_box
        box=valid_box(node.views['front'].image_box,(width,height))
        box=[box[0]*side/width,box[1]*side/height,box[2]*side/width,box[3]*side/height]
        depth=0.
        nodes.append(dict(id=node.id,name=node.name,bbox=box,
                          depth=depth,image=node.image,mesh=node.mesh,textured_mesh=node.textured_mesh,
                          generation_orientation=node.generation_orientation,
                          backend=node.backend,recipe=[r.model_dump() for r in node.recipe],procedural=node.procedural,requirements=node.requirements,
                          model_views={v:r.image for v,r in node.views.items() if r.image},model_view_sheet=node.image_view_sheet))
    return SceneSpec.model_validate(dict(name=graph.name,image_size=[side,side],parts=nodes,
                     decomposition_order=list(reversed(graph.assembly_order())),
                     relations=[dict(source=e.child,target=e.parent,kind='fit' if e.connection_type=='fit' else 'attached_to',allow_intersection=True,note=e.relation) for e in graph.edges],
                     policy=cfg.model.model_dump(),notes=['Derived from graph.json; normalized full-object frame; uniform XY fitting.']))


def stop(store,reason,details):
    value=dict(status='stopped_limit',reason=reason,details=details,graph=store.state().get('graph'),finished_at=now())
    write(store.path('completion.json'),value)
    with store.transaction() as s:
        s.update(status='stopped_limit')
        for r in s['requests'].values():
            if r['status']=='pending':r['status']='superseded'
    store.event('graph_limit_reached',reason=reason)
    return 'stopped_limit'


def image_acceptance_report(store, graph):
    """Report actual review evidence; proceeding never turns rejection into approval."""
    from .symmetry import canonical_id
    state=store.state();parts={};groups={}
    for node in graph.nodes:
        image_evidence=bool(node.image and (state['part_checks'].get(node.id)
            or node.shared_image_source or node.procedural_reference))
        # A later model/assembly failure cannot revoke the image-stage admission.
        if node.id in state.get('skipped_parts',{}) and not image_evidence:
            parts[node.id]=dict(status='skipped_unavailable',passed=False,reason=state['skipped_parts'][node.id]['reason'])
            continue
        if policy(store).image_pipeline=='multiview' and canonical_id(graph,node.id)!=node.id:
            from .part_view_sharing import evidence
            shared=evidence(store,graph,node)['shared_image_source']
            parts[node.id]=dict(image=node.image,status='skipped_shared',check=None,
                source_status=shared['source_verdict'],admission=shared.get('source_admission'),shared_image_source=shared)
            continue
        if policy(store).image_pipeline=='multiview' and node.shape_class=='regular':
            from .procedural import reference_evidence
            evidence=reference_evidence(store,graph,node)
            parts[node.id]=dict(image=node.image,status='not_applicable_procedural',check=None,reference_crops=evidence['reference_crops'])
            continue
        check=state['part_checks'].get(node.id)
        valid=bool(check and check.get('fingerprint')==image_fingerprint(store,node))
        parts[node.id]=dict(image=node.image,status=('accepted' if check.get('admission')=='accepted' else ('passed' if check['passed'] else 'failed')) if valid else 'not_reviewed',
                            review_verdict=check.get('review_verdict') if valid else None,check=check if valid else None)
    def accepted(row):
        return row['status'] in ('accepted','passed','not_applicable_procedural') or (row['status']=='skipped_shared' and (row.get('admission')=='accepted' or row['source_status'] in ('passed','not_applicable_procedural')))
    for group in graph.groups:
        groups[group.id]=dict(status='passed' if all(accepted(parts[p]) for p in group.members) else 'failed',
            canonical=group.canonical,members=group.members,source='canonical image review; member image reviews skipped',
            scope='shared_image_source_only',relation=group.kind,axis=group.axis)
    report=dict(mode=('part_views_session'),parts=parts,groups=groups,
                passed=all(accepted(r) for r in [*parts.values(),*groups.values()]),
                historical_reviews=state.get('image_continuation'),
                acceptance_scope='image_stage_admission; original visual judgments remain in each check')
    write(store.path('image_acceptance.json'),report)
    return report


def advance_graph(store,gpu):
    state=store.state()
    if state['status'] in ('complete','complete_unreviewed','complete_with_warnings','complete_with_issues','complete_images','complete_edit_asset','stopped_limit') and (store.path('completion.json')).is_file():
        return state['status']
    from .assembly_runtime import session
    active=session(store)
    if active is None and state.get('part_edit', {}).get('generated'):
        from .editing import prepare_assembly
        active=prepare_assembly(store,gpu)
    if active is not None:
        return finish_graph(store,gpu,current_graph(store),active['acceptance'])
    from .multiview_flow import advance
    return advance(store,gpu)


def finish_graph(store,gpu,graph,acceptance):
    """Generate, assemble and publish the reviewed multiview graph."""
    from .engine import install_scene,current_spec,build_assets,build_assembly,run_task
    from .symmetry import aliases,materialize
    cfg=policy(store);state=store.state()
    from .part_availability import execution_graph,empty_result,manifest
    original_graph=current_graph(store)
    graph=execution_graph(store,original_graph)
    if not graph.nodes:return empty_result(store,original_graph,acceptance)
    from .assembly_runtime import session,begin
    active=session(store)
    if active is None:
        from .procedural import advance as advance_procedural
        procedural_status=advance_procedural(store,graph)
        if procedural_status is not None:return procedural_status
        # Advisory image findings do not relax any mesh or assembly checks.
        scene=derived_scene(store,graph)
        if not state.get('scene') or current_spec(store).model_dump()!=scene.model_dump():
            install_scene(store,scene.model_dump(),revision=bool(state.get('scene')))
        images={n.id:n.image for n in graph.nodes}
        def geometry_ready(geometry):
            nonlocal graph
            from .engine import build_model_checks
            from .multiview_flow import record_native_preprocessing,export_review
            graph=execution_graph(store,record_native_preprocessing(store,current_graph(store)))
            export_review(store,graph,acceptance)
            meshes,_=materialize(store,graph,geometry,task_prefix='symmetry_geometry')
            preview_spec=current_spec(store).model_copy(deep=True);preview_spec.policy.texture=False
            build_model_checks(store,preview_spec,meshes,gpu,stage='geometry_checks')
            return True
        sources=build_assets(store,current_spec(store),images,gpu,aliases=aliases(graph),
                             geometry_ready=geometry_ready,face_limit=cfg.mesh_face_limit)
        sources,group_geometry=materialize(store,graph,sources)
        if state.get('part_edit'):
            pid=state['part_edit']['spec']['part_id']
            node=next(node for node in graph.nodes if node.id==pid)
            with store.transaction() as current:
                current['part_edit']['generated']=dict(node=node.model_dump(),mesh=sources[pid],acceptance=acceptance)
            return 'ready'
        write(store.path('graph_artifacts.json'),dict(graph_sha256=store.state()['graph_sha256'],parts=sources))
        from .engine import build_model_checks
        checks=build_model_checks(store,current_spec(store),sources,gpu)
        active=begin(store,sources,group_geometry,acceptance,checks)
    else:
        sources={n.id:active['sources'][n.id] for n in graph.nodes}
        group_geometry=active['group_geometry']
    assembly=build_assembly(store,current_spec(store),sources,gpu)
    if assembly is None:
        return store.state()['status']
    sequence=assembly['report']['sequential_assembly']
    regional_checks=sequence['final_checks']
    projection=sequence.get('front_projection')
    fp=digest(dict(assembly=assembly['directory'],contract='assembled_part_reports_v3',
                   projection=projection,front_boxes=sequence.get('front_visible_box_iou')))
    def evaluate(out):
        connections=connection_summary(graph,regional_checks)
        iou=assembly['report']['metrics']['front_silhouette_iou']
        contact_enabled=connections['contact_passed'] is not None
        contact_gate=connections['contact_passed'] if contact_enabled else True
        mechanical_passed=contact_gate and group_geometry['passed'] and regional_checks['passed'] and not store.state().get('skipped_parts')
        result=dict(connections=connections,group_geometry=group_geometry,iou=iou,availability=manifest(store,original_graph),
                    iou_diagnostic=dict(role='diagnostic_only',alert_threshold=cfg.min_iou,
                        below_alert_threshold=iou<cfg.min_iou,
                        review_focus=['Check silhouette, camera alignment, missing regions and occlusion against reference'] if iou<cfg.min_iou else []),
                    mechanical_passed=mechanical_passed,
                    passed=(connections['passed'] if contact_enabled else True) and mechanical_passed,
                    contact_regions=regional_checks.get('contact_region_evaluation',{}).get('status','enabled'),iteration=store.state()['assembly_iteration'],
                    candidate_directory=assembly['directory'])
        if projection is not None:
            result['front_visible_box_iou']=sequence['front_visible_box_iou']
            result['front_projection']=projection
            result['passed']=mechanical_passed and projection['passed'] is not False
        if regional_checks is not None:result['regional_checks']=regional_checks
        result['stage_feedback']=[]
        if sequence:
            result['sequential_assembly']=dict(order=sequence['order'],
                residual_intersection_parts=sequence['residual_intersection_parts'],
                steps=[{k:step[k] for k in ('part','physical_type','can_deform','tool','status','previews',
                                          'geometry_status') if k in step}
                       for step in sequence['steps']])
            for step in sequence['steps']:
                for stage in ('visual_fit','visual_slot','visual_hang','visual_contact_fallback','visual_deformation'):
                    local=step.get(stage,{})
                    if local.get('status') not in ('unresolved','stopped_limit'):continue
                    latest=next((r for r in reversed(local.get('history',[])) if r.get('observations')), {})
                    result['stage_feedback'].append(dict(part_id=step['part'],stage=stage,status=local['status'],
                        observations=latest.get('observations',[]),view_observations=latest.get('view_observations',{})))
        write(out/'checks.json',result)
        return [out/'checks.json'],result
    checks=run_task(store,'graph_checks',fp,evaluate)
    from .quality import export_result
    return export_result(store,graph,assembly,acceptance,checks)
