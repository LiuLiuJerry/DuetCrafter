"""Transactional, per-node/per-edge visual ARAP; geometry never judges iterations."""
from copy import deepcopy
from pathlib import Path
from typing import Literal
import time
import numpy as np
from PIL import Image,ImageDraw
from pydantic import Field,model_validator
from ..schemas import Model
from ..multiview import View,VIEWS
from ..assembly.camera import project
from ..assembly.control_visibility import self_visible
from ..assembly.landmark_pose import observations
from .assembly_render import cached_four
from .storage import digest,sha,read,write,now
from .assembly_runtime import runtime
from .deformation_control_plan import REGION_CONTRACT, SUPPORTED_CONTRACTS

PART_COLORED_REVIEW = 'part_colored_only_v1'
REFERENCE_EVIDENCE = 'local_part_scene_reference_v1'








class DeformResponse(Model):
    candidate_fingerprint: str
    previous_candidate: Literal['none','retain','reject'] = 'none'
    candidate_progress: Literal['improved','no_improvement','regression'] | None = None
    action: Literal['adjust','done','unresolved','retry']
    visible_penetration_evidence: dict[str,dict] = Field(default_factory=dict)
    arap_candidate_id: str | None = Field(default=None, pattern=r'^arap_[0-9a-f]{24}$')
    focus_boxes: dict[View,list[float]] = Field(default_factory=dict)
    view_observations: dict[View,str]
    scene_status: Literal['no_visible_penetration','visible_penetration','unresolved'] | None = None
    observations: list[str] = Field(min_length=1)

    @model_validator(mode='after')
    def valid(self):
        observations(self.view_observations)
        if self.action=='adjust' and not self.arap_candidate_id:
            raise ValueError('Adjustment requires an arap_candidate_id from apply_arap; task submission does not solve')
        if self.arap_candidate_id and self.action!='adjust':
            raise ValueError('Select an ARAP tool candidate with adjust')
        if self.previous_candidate=='reject' and self.action not in ('retry','unresolved'):
            raise ValueError('After rollback request fresh coordinates; use retry or unresolved')
        return self






SCHEMAS={k:v.model_json_schema() for k,v in dict(assembly_deform_step=DeformResponse).items()}
KINDS=set(SCHEMAS)


def _save(store,owner,state):
    with store.transaction() as s:s.setdefault('visual_deformations',{})[owner]=state


def _token(state):
    return digest(state)


def request_limit_reached(state, policy):
    return len(state['history'])>=policy.arap_max_rounds*max(1,len(state['paths']))*8


def convergence(state, review=None):
    """Use explicit visual reviews; geometric scores never decide improvement."""
    limit = state.get('arap_no_improvement_limit', 2)
    count = state.get('consecutive_no_improvement', 0)
    if review is not None and state.get('candidate'):
        if review.previous_candidate == 'reject' or review.candidate_progress in ('no_improvement','regression'):
            count += 1
        elif review.previous_candidate == 'retain':
            count = 0
    return dict(contract='visual_stagnation_v1', consecutive_no_improvement=count,
                limit=limit, stopped=count>=limit)


def validate_candidate_progress(state, review):
    candidate=state.get('candidate')
    if candidate and candidate.get('control_plan_contract')==REGION_CONTRACT:
        if review.candidate_progress is None:
            raise ValueError('Review region-motion candidate progress: improved, no_improvement or regression')
        if review.previous_candidate=='reject' and review.candidate_progress=='improved':
            raise ValueError('Rejected candidate cannot claim retained improvement')
        if review.previous_candidate=='retain' and review.candidate_progress=='regression':
            raise ValueError('Regressed candidate must be rolled back to the reviewed predecessor')
    if convergence(state, review)['stopped'] and review.action=='adjust':
        raise ValueError('Consecutive non-improvement limit reached. Retain or roll back and finish unresolved.')


def _request(store,kind,owner,context,token):
    from .graph_flow import _request
    context=dict(context,owner=owner,stage_token=token,candidate_fingerprint=token,
                 graph_sha256=store.state()['graph_sha256'])
    _request(store,kind+':'+owner,kind,context,SCHEMAS[kind],fp=token)


def _rows(store,part):
    record=store.state().get('deformation_controls',{}).get(part)
    if not record:return []
    if sha(store.root/record['path'])!=record['sha256']:raise ValueError('Control catalog changed')
    return read(store.root/record['path'])






def _scene(store,owner,state,cameras,size):
    paths=dict(state['paths'])
    if state.get('candidate'):paths[state['candidate']['part']]=state['candidate']['path']
    return cached_four(store,paths,cameras,size)


def _control_evidence(store,state,pid,path,cameras,size):
    saved=state.get('control_evidence',{}).get(pid)
    if (saved and saved['mesh_sha256']==sha(path) and saved['evidence']['cameras']==cameras
            and all(c['size']==[size,size] for c in cameras.values())):
        if any(sha(f)!=h for f,h in saved['hashes'].items()):raise ValueError('ARAP control evidence changed')
        return saved['evidence']
    rendered=cached_four(store,{pid:path},cameras,size,save_maps=True)
    out=Path(rendered['directory'])
    modes=('part_colored',) if state.get('penetration_review_mode')==PART_COLORED_REVIEW else ('textured','clay')
    return dict(cameras=rendered['cameras'],surface_maps={v:str(out/f'{v}_surface.npz') for v in VIEWS},
        views={v:{mode:str(out/f'{mode}_{v}.png') for mode in modes} for v in VIEWS})


def arap_allowed(graph, part, neighbor=None):
    node=next(n for n in graph.nodes if n.id==part)
    return node.can_deform and (neighbor is None or any(
        e.child==part and (e.parent==neighbor or neighbor in graph.neighbor_ids(part))
        for e in graph.edges))


def _box(value,size):
    q=np.asarray(value,float)
    if q.shape!=(4,) or not np.isfinite(q).all() or np.any(q[:2]<0) or np.any(q[2:]>size) or np.any(q[2:]<=q[:2]):
        raise ValueError('Invalid original-render pixel crop box')
    return q


def _crops(store,folder,scene,paths,task,controls,references,*,mode='textured'):
    folder.mkdir(parents=True,exist_ok=True);pid=task['part_id'];mesh=runtime(store).restore(pid,paths[pid])
    images={};refs={};local={}
    for view,cam in scene['cameras'].items():
        size=np.asarray(cam['size']);visible,xy=self_visible(mesh,controls,cam)
        if view in task.get('boxes',{}):box=_box(task['boxes'][view],size)
        else:
            # Projected bounds only frame evidence; they never classify intersection.
            bounds=project(mesh.vertices,cam);lo=bounds.min(0);hi=bounds.max(0)
            neighbor=task.get('neighbor_id')
            if neighbor:
                other=runtime(store).restore(neighbor,paths[neighbor]);q=project(other.vertices,cam)
                overlap_lo=np.maximum(lo,q.min(0));overlap_hi=np.minimum(hi,q.max(0))
                if np.all(overlap_hi>overlap_lo):lo,hi=overlap_lo,overlap_hi
            center=(lo+hi)/2;span=np.maximum((hi-lo)*1.3,96);box=np.r_[np.maximum(center-span/2,0),np.minimum(center+span/2,size)]
            if np.any(box[2:]<=box[:2]):box=np.r_[np.zeros(2),size]
        box=np.r_[np.floor(box[:2]),np.ceil(box[2:])].astype(int);span=box[2:]-box[:2]
        factor=max(1.,512/max(span));display=np.maximum(1,np.round(span*factor).astype(int));scale=display/span
        with Image.open(Path(scene['directory'])/f'{mode}_{view}.png') as im:im=im.convert('RGB').crop(tuple(box)).resize(tuple(display))
        im.save(folder/f'{view}_clean.png');draw=ImageDraw.Draw(im);points=[]
        for control,q,show in zip(controls,xy,visible):
            if not show:continue
            pixel=(q-box[:2])*scale;inside=bool(np.all(pixel>=0) and np.all(pixel<display))
            if inside:
                points.append(dict(id=control['id'],pixel=pixel.tolist(),in_crop=True,feature=control['feature'],visibility='self_visible'))
                x,y=pixel;draw.ellipse((x-3,y-3,x+3,y+3),fill='cyan');draw.text((x+4,y),control['id'],fill='cyan',stroke_width=1,stroke_fill='black')
        im.save(folder/f'{view}_controls.png')
        if references:
            with Image.open(references[view]) as ref:
                rgba=ref.convert('RGBA')
                ref=Image.alpha_composite(Image.new('RGBA',rgba.size,(242,242,242,255)),rgba).convert('RGB').resize(tuple(size)).crop(tuple(box)).resize(tuple(display))
            ref.save(folder/f'{view}_reference.png')
            refs[view]=str(folder/f'{view}_reference.png')
        images[view]=dict(clean=str(folder/f'{view}_clean.png'),controls=str(folder/f'{view}_controls.png'))
        local[view]=dict(size=display.tolist(),scale=scale.tolist(),crop_box=box.tolist(),points=points)
    return images,refs,local


def requires_penetration_review(graph,owner,policy):
    from .direct_assembly import enabled as direct_mode
    node=next(n for n in graph.nodes if n.id==owner)
    # Explicit deformation permission, independent of physical material type.
    if node.can_deform:return True
    return not (direct_mode(policy) and any(e.child==owner and e.connection_type in ('slot','hang') for e in graph.edges))


def advance(store,graph,owner,paths,cameras,policy,size,initial_preview):
    """Returns accepted paths only when this node's visual loop has terminated."""
    from .connection_policy import enabled
    enabled(policy,graph)
    basis=digest(dict(paths={p:sha(f) for p,f in paths.items()},cameras=cameras,policy=policy.model_dump(),
                      contract=('part_colored_penetration_v2')))
    state=deepcopy(store.state().get('visual_deformations',{}).get(owner))
    if not state or state['basis']!=basis:
        state=dict(basis=basis,paths=paths,initial_paths=paths,queue=[],index=0,
            arap_no_improvement_limit=policy.arap_no_improvement_limit,
            revision=0,candidate=None,history=[],status='active',started_at=now(),initial_preview=initial_preview)
        edges=[e for e in graph.edges if e.child==owner and e.parent in paths]
        state.update(whole_scene_review=True,penetration_review_mode=PART_COLORED_REVIEW,queue=[dict(part_id=owner,
            neighbor_id=edges[0].parent if edges else None,relations=[e.model_dump() for e in edges],boxes={})])
        _save(store,owner,state)
    if state['status']!='active':
        if state.get('candidate'):raise ValueError('Terminated deformation has an unreviewed candidate')
        return state
    mode=('part_colored')
    nodes={n.id:n for n in graph.nodes};token=_token(state)
    references=({})
    started=time.perf_counter();scene=_scene(store,owner,state,cameras,size)
    current_paths=dict(state['paths'])
    if state.get('candidate'):current_paths[state['candidate']['part']]=state['candidate']['path']
    hashes={f:sha(f) for f in current_paths.values()};hashes.update({f:sha(f) for f in references.values()})
    context=dict(scene=scene,paths=current_paths,cameras=scene['cameras'],input_hashes=hashes,visible_penetration_required=True,
        scene_revision=state['revision'],allowed_parts=list(current_paths))
    folder=store.path('checks/visual_deformation')/owner/token
    if state['index']<len(state['queue']):
        from .single_arap import tool_calls
        task=state['queue'][state['index']];pid=task['part_id'];controls=_rows(store,pid)
        from .local_assembly_views import enabled as local_enabled, prepare as prepare_local
        local_evidence=prepare_local(store,graph,pid,current_paths,cameras,size,
            previous=state['paths'] if state['candidate'] else None) if local_enabled(graph,pid) else None
        crop_task=task
        if local_evidence:
            scene=local_evidence['scene']
            crop_task=dict(task,boxes={v:[0,0,size,size] for v in VIEWS})
            # Reference display windows are independent of render pixels. Never
            # crop them with the mesh camera window used by _crops below.
            references={}
            context.update(scene=scene,cameras=scene['cameras'],local_view_contract=local_evidence['contract'],
                local_view_frames=local_evidence['frames'],deformation_evidence_contract=REFERENCE_EVIDENCE,
                reference_views=local_evidence['reference_views'],reference_crops=local_evidence['reference_crops'],
                observation_note=local_evidence['note'])
            hashes.update({f:sha(f) for f in context['reference_views'].values()})
        images,refs,local=_crops(store,folder,scene,current_paths,crop_task,controls,references,mode=mode)
        hashes.update({f:sha(f) for f in [*refs.values(),*[p for row in images.values() for p in row.values()]]})
        kind='assembly_deform_step';context.update(part_id=pid,parts=[nodes[p].model_dump() for p in (pid,task.get('neighbor_id')) if p],
            views=images,references=refs,local_views=local,relations=task.get('relations',[]),issue=task.get('description'),
            can_deform=arap_allowed(graph,pid,task.get('neighbor_id')) and pid==owner and not request_limit_reached(state,policy),
            previous_candidate='pending' if state['candidate'] else 'none',remaining_rounds=0 if request_limit_reached(state,policy) else max(0,policy.arap_max_rounds-tool_calls(store,owner,state).get(pid,0)),
            coordinate_contract='offset_pixel=[dx,dy]: relative to the actual current control projection in each original-size tool view, +x right/+y down; not an absolute target or displayed-crop coordinate. focus_boxes: original full-scene render pixels. Each view lists and draws only controls visible against the current part itself and inside the crop. Other parts may still occlude these controls; labels do not prove full-scene visibility. Unlisted controls are free.',
            control_ids=[p['id'] for p in controls])
        context['arap_mode']=policy.arap_mode
        context['arap_max_rounds']=policy.arap_max_rounds
        context['convergence']=convergence(state)
        if context['convergence']['stopped'] or not policy.assembly_visual_arap:
            context.update(can_deform=False, remaining_rounds=0)
        context.pop('references',None)
        context.update(whole_scene_review=True,parts=[nodes[p].model_dump() for p in current_paths],
            penetration_review_mode=PART_COLORED_REVIEW,
            part_color_legend=scene['part_colors'],
            scene_views={v:str(Path(scene['directory'])/f'part_colored_{v}.png') for v in VIEWS},
            part_colored_views={v:str(Path(scene['directory'])/f'part_colored_{v}.png') for v in VIEWS})
        context['can_deform']=context['can_deform'] and policy.assembly_visual_arap and context['remaining_rounds']>0
        hashes.update({f:sha(f) for f in context['scene_views'].values()})
        hashes.update({f:sha(f) for f in context['part_colored_views'].values()})
        # Even a review-only child needs isolated surface views to distinguish
        # its real openings from an occluding body or another component.
        evidence=_control_evidence(store,state,pid,current_paths[pid],scene['cameras'],size)
        context['part_views']=evidence['views']
        hashes.update({f:sha(f) for row in evidence['views'].values() for f in row.values()})
        if context['can_deform']:
            # Regions use complete-scene pixels; source picks use the matching
            # isolated actual part. Both remain at the original camera resolution.
            mesh=runtime(store).restore(pid,current_paths[pid])
            if policy.arap_mode in ('3d_annotation','all'):
                # A part-scoped snapshot exposes the same indexing used by the resident solver.
                vertex_path = folder/'vertex_geometry.npz'
                np.savez(vertex_path, vertices=mesh.vertices, faces=mesh.faces)
                hashes[str(vertex_path)] = sha(vertex_path)
                context['vertex_geometry'] = str(vertex_path)
            plan_points={}
            for v,cam in evidence['cameras'].items():
                with np.load(evidence['surface_maps'][v]) as data:face_ids=data['face_ids']
                visible,pixels=self_visible(mesh,controls,cam,face_ids=face_ids)
                plan_points[v]=[dict(id=r['id'],pixel=xy.tolist(),feature=r['feature'])
                    for r,shown,xy in zip(controls,visible,pixels) if shown]
            scene_views={v:str(Path(scene['directory'])/f'{mode}_{v}.png') for v in VIEWS}
            context.update(control_plan_contract=REGION_CONTRACT,control_plan_evidence=evidence,
                control_plan_views=dict(part=evidence['views'],scene=scene_views),control_plan_points=plan_points,
                control_plan_scope=dict(part=dict(shown_parts=[pid],hidden_parts=[p for p in current_paths if p!=pid]),
                    scene=dict(shown_parts=list(current_paths),hidden_parts=[])))
            context['coordinate_contract']='control_plan source_pixel and polygons use original-size control_plan_views images, not local crop coordinates. targets use offset_pixel=[dx,dy] from the control point projected from the CURRENT mesh into each original-size view; +x right/+y down. Absolute target_pixel is rejected; [0,0] preserves this view projection. Scene polygons use scene views; source/target surface polygons use isolated part views. Existing IDs have immutable surface bindings; omitted IDs are free. control_plan_points exclude self-occluded points but do not prove full-scene visibility.'
            hashes.update({f:sha(f) for f in [*scene_views.values(),*evidence['surface_maps'].values(),
                *[f for row in evidence['views'].values() for f in row.values()]]})
        if state['candidate']:
            # Local predecessors are rerasterized with the same cameras; all crops match.
            before=local_evidence['previous_scene'] if local_evidence else state['candidate']['before_scene'];before_images,_,_=_crops(store,folder/'previous',before,state['paths'],
                dict(task,boxes={v:loc['crop_box'] for v,loc in local.items()}),controls,references,mode=mode)
            context['previous_views']={v:row['clean'] for v,row in before_images.items()}
            hashes.update({f:sha(f) for f in context['previous_views'].values()})
    else:
        state['status']='visually_done'
        _save(store,owner,state)
        return state
    context.update(prepare_seconds=time.perf_counter()-started,ready_at=now())
    _request(store,kind,owner,context,token)
    return None


def submit_task(store,record,response):
    from .graph_flow import current_graph,policy
    from datetime import datetime
    from .part_availability import execution_graph
    c=record['context'];kind=record['kind'];owner=c['owner'];graph=execution_graph(store,current_graph(store));cfg=policy(store)
    from .connection_policy import enabled,validate_visible_evidence
    enabled(cfg,graph)
    cls=DeformResponse
    value=cls.model_validate(response)
    if c.get('whole_scene_review'):
        if value.scene_status is None:
            raise ValueError('Deformation judgment must include a complete-scene scene_status')
        if value.action=='done' and value.scene_status!='no_visible_penetration':
            raise ValueError('done requires no visible penetration in the complete scene; otherwise use unresolved')
        if value.action=='adjust' and value.scene_status!='visible_penetration':
            raise ValueError('ARAP adjustment requires visible penetration in the complete scene')
    if value.candidate_fingerprint!=c['candidate_fingerprint']:raise ValueError('Stale deformation fingerprint')
    if any(sha(p)!=h for p,h in c['input_hashes'].items()):raise ValueError('Deformation evidence changed')
    if c.get('local_view_contract') and value.focus_boxes:
        raise ValueError('Local four-view requests already show the complete child; use inspect_deformation for supplementary focus instead of focus_boxes')
    state=deepcopy(store.state().get('visual_deformations',{}).get(owner))
    if state is None or _token(state)!=c['stage_token']:raise ValueError('Stale deformation scene revision')
    folder=store.path('checks/visual_deformation/submissions')/record['id'];folder.mkdir(parents=True,exist_ok=True)
    write(folder/'response.json',value.model_dump());timing=dict(prepare_seconds=c.get('prepare_seconds',0),
        agent_interval_seconds=(datetime.fromisoformat(now())-datetime.fromisoformat(c.get('ready_at',record['created_at']))).total_seconds())
    pid=c['part_id']
    candidate=state.get('candidate')
    if bool(candidate)!=(value.previous_candidate!='none'):raise ValueError('Explicit retain/reject required for candidate')
    validate_candidate_progress(state,value)
    if candidate:
        state['consecutive_no_improvement']=convergence(state,value)['consecutive_no_improvement']
        if value.previous_candidate=='retain':state['paths'][pid]=candidate['path']
        state['history'].append(dict(kind='candidate_review',part=pid,decision=value.previous_candidate,
            progress=value.candidate_progress, arap_candidate_id=candidate.get('arap_candidate_id'),metrics=candidate['metrics']))
        state['candidate']=None
    task=state['queue'][state['index']]
    for view,box in value.focus_boxes.items():_box(box,c['cameras'][view]['size'])
    if value.focus_boxes:task['boxes']=value.focus_boxes
    if value.action=='adjust':
        from .single_arap import live_tool
        if request_limit_reached(state,cfg):raise ValueError('Deformation request limit reached; review the pending candidate without another adjustment')
        if not c.get('can_deform') or not arap_allowed(graph,pid,task.get('neighbor_id')):
            raise ValueError('ARAP requires the current deformable component; parent and global pose stay fixed')
        validate_visible_evidence(value.visible_penetration_evidence,c['cameras'],store=store,request_id=record['id'])
        tool,_=live_tool(store,record['id']);selected=tool.candidate(value.arap_candidate_id)
        if selected['public']['part_id']!=pid:raise ValueError('ARAP candidate belongs to a different part')
        from ..assembly.vertex_arap import VERTEX_CONTRACT
        if selected['public'].get('control_plan_contract') not in (*SUPPORTED_CONTRACTS, VERTEX_CONTRACT):
            raise ValueError('Selected candidate lacks validated ARAP constraints')
        state['candidate']=dict(part=pid,path=selected['mesh'],before_scene=c['scene'],
            metrics=selected['public']['metrics'],arap_candidate_id=value.arap_candidate_id,
            control_plan_contract=selected['public']['control_plan_contract'])
        renders=selected['public'].get('renders',{})
        if set(renders)==set(VIEWS) and all(r['shown_parts']==[pid] for r in renders.values()):
            modes=('part_colored',) if c.get('penetration_review_mode')==PART_COLORED_REVIEW else ('textured','clay')
            evidence=dict(cameras={v:r['camera'] for v,r in renders.items()},
                views={v:{m:r['views']['inspection'][m] for m in modes} for v,r in renders.items()},
                surface_maps={v:str(tool.output/value.arap_candidate_id/'renders'/r['inspection_id']/'surface.npz') for v,r in renders.items()})
            files=[*evidence['surface_maps'].values(),*[f for row in evidence['views'].values() for f in row.values()]]
            state.setdefault('control_evidence',{})[pid]=dict(mesh_sha256=sha(selected['mesh']),evidence=evidence,
                hashes={f:sha(f) for f in files})
        timing.update(selected['public']['metrics'])
        # Reuse the tool's saved bindings; submission never writes solve artifacts.
        controls_path=tool.output/value.arap_candidate_id/'controls.json'
        old=store.state().get('deformation_controls',{}).get(pid,{})
        with store.transaction() as saved:
            saved.setdefault('deformation_controls',{})[pid]=dict(path=str(controls_path.relative_to(store.root)),
                sha256=sha(controls_path),source_sha256=old.get('source_sha256',sha(state['paths'][pid])),provenance=selected['public']['control_plan_contract'])
    elif value.action=='done':
        state['index']+=1
        if c.get('whole_scene_review'):state['status']='visually_done'
    elif value.action=='unresolved':
        state['status']='unresolved'
        if c.get('whole_scene_review'):
            from .single_arap import tool_calls
            if tool_calls(store,owner,state).get(pid,0)>=cfg.arap_max_rounds:state['status']='stopped_limit'
    elif value.action=='retry' and not candidate and not value.focus_boxes:raise ValueError('Retry requires rollback or new crop')
    state['history'].append(dict(kind=kind,part=pid,**value.model_dump()));state['revision']+=1
    if convergence(state)['stopped'] and not state.get('candidate') and state['status'] in ('active','unresolved','stopped_limit'):
        if state['status']=='active':state['status']='unresolved'
        state['stop_reason']='consecutive_non_improving_candidates'
    # Bound repeated reframing/annotation requests without declaring success.
    if request_limit_reached(state,cfg) and not state.get('candidate') and state['status']=='active':
        state['status']='stopped_limit'
    _save(store,owner,state)
    write(folder/'timing.json',timing)
    return dict(status='submitted',timing=str((folder/'timing.json').relative_to(store.root)))
