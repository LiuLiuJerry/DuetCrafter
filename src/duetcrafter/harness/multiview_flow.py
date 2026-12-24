"""Session/API-neutral four-view planning and bounded per-part agent sessions.

All graph changes use install_graph and all generated files are frozen. Image
box IoU is explicitly a rectangle metric; it never impersonates per-part visible
pixel IoU. Independent raw image content reviews precede model generation.
"""
from typing import Literal
import numpy as np
from PIL import Image
from pydantic import Field, StrictBool, model_validator
from ..schemas import Model
from ..graph import PartGraph, GraphNode, GraphEdge, SymmetryGroup, AssemblyPrecedence, SHAPE_CLASS_DESCRIPTION
from ..multiview import View, ViewFrame, PartView, VIEWS, four_keys
from ..multiview import SUBJECT_VIEW_CONVENTION, whole_reference_for_engine
from ..render.views import sheet
from .storage import write, sha, digest, now

KINDS={'reference_description','reference_views','organization_plan','part_view_plan','part_views_session'}


class ReferenceDescription(Model):
    source_fingerprint: str
    description: str = Field(min_length=1,pattern=r'\S',description='Detailed original-image observations written before generation; distinguish visible evidence from hidden/inferred details')


class ReferenceViews(Model):
    description_fingerprint: str
    views: dict[View,str]
    frames: dict[View,ViewFrame]
    observations: list[str] = Field(min_length=1)

    @model_validator(mode='after')
    def check(self):
        four_keys(self.views);four_keys(self.frames)
        return self


class OrganizationNode(Model):
    id: str
    name: str = Field(min_length=1)
    generation_orientation: Literal['standard', 'hair_reverse_xz'] = 'standard'
    level: str = Field(pattern='^L[012]$')
    description: str = Field(min_length=1)
    physical_type: str = Field(pattern='^(rigid|soft)$')
    deformable: StrictBool = Field(description='Local assembly deformation permission. Required for fit children and independent of generation method.')
    deformation_reason: str = Field(min_length=1)
    group: str | None = None
    shape_class: Literal['regular','irregular'] = Field(description=SHAPE_CLASS_DESCRIPTION)
    shape_reason: str = Field(min_length=1)
    requirements: list[str] = Field(default_factory=list)


class OrganizationEdge(GraphEdge):
    connection_type: Literal['fit','slot','hang']


class OrganizationPlan(Model):
    name: str
    root: str
    root_reason: str = Field(pattern='^(innermost|largest)$')
    nodes: list[OrganizationNode] = Field(min_length=1)
    edges: list[OrganizationEdge]
    groups: list[SymmetryGroup] = Field(default_factory=list)
    assembly_precedence: list[AssemblyPrecedence] = Field(default_factory=list)
    observations: list[str] = Field(min_length=1)

    def graph(self):
        graph=PartGraph(name=self.name,root=self.root,root_reason=self.root_reason,
            nodes=[GraphNode(**n.model_dump(),backend='procedural_python' if n.shape_class=='regular' else 'step1x') for n in self.nodes],
            edges=self.edges,groups=self.groups,build_order=[n.id for n in self.nodes],
            assembly_precedence=self.assembly_precedence)
        for group in graph.groups:
            if len({n.shape_class for n in graph.nodes if n.id in group.members})!=1:
                raise ValueError('Shared group members must use the same shape classification')
        peripheral=False
        for node in graph.nodes:
            if node.level!='L0':peripheral=True
            elif peripheral:raise ValueError('Plan the connected L0 backbone before peripheral parts')
        if graph.nodes[0].id!=graph.root or graph.nodes[0].level!='L0':
            raise ValueError('The first L0 component must be the actual root')
        from ..graph import enforce_fit_deformable
        return enforce_fit_deformable(graph)


class PartViewPlan(Model):
    shape_class: Literal['regular','irregular'] | None = Field(default=None, description=SHAPE_CLASS_DESCRIPTION)
    shape_reason: str | None = Field(default=None,min_length=1)
    visibility: dict[View,Literal['visible','partially_visible','hidden']] = Field(default_factory=dict)
    original_image_box: list[float] = Field(min_length=4,max_length=4)
    image_boxes: dict[View,list[float]]
    source_fingerprint: str
    observations: list[str] = Field(min_length=1)


from .part_view_session import SessionResult

SCHEMAS={k:v.model_json_schema() for k,v in {
    'reference_description':ReferenceDescription,'reference_views':ReferenceViews,'organization_plan':OrganizationPlan,
    'part_view_plan':PartViewPlan,'part_views_session':SessionResult}.items()}


def rgba(path, size=None):
    with Image.open(path) as source:
        source.load()
        if source.mode!='RGBA':raise ValueError('Generated views require actual RGBA: '+str(path))
        image=source.copy()
    alpha=image.getchannel('A')
    if image.width!=image.height or image.width<64 or (size and image.size!=size):
        raise ValueError('A view must be square, at least 64 pixels, and match any explicitly required canvas')
    if alpha.getbbox() is None or alpha.getextrema()[0]==255:
        raise ValueError('A nonempty object and transparent background are required')
    return image


def valid_box(box,size):
    value=np.asarray(box,float)
    if value.shape!=(4,) or not np.isfinite(value).all() or not (0<=value[0]<value[2]<=size[0] and 0<=value[1]<value[3]<=size[1]):
        raise ValueError('Image box must be inside its original image')
    return value.tolist()


def references(store):
    value=store.state().get('multiview_reference')
    if value is None:return None
    for path in value['views'].values():
        if sha(store.root/path)!=store.state()['inputs'][path]:raise ValueError('Four-view reference changed')
    return whole_reference_for_engine(value)


def reference_description_basis(store):
    state=store.state()
    return digest(dict(original=sha(store.root/state['reference']),brief=state.get('brief','')))


def reference_description(store):
    value=store.state().get('reference_description')
    if value is None:return None
    value=ReferenceDescription.model_validate(value).model_dump()
    if value['source_fingerprint']!=reference_description_basis(store):
        raise ValueError('Original image/brief changed after reference description')
    return value


def reference_generation_prompt(description):
    from .engine import prompt
    return prompt('reference_views_generate').rstrip()+'\n\nDetailed description of the input image\n'+description


def source_fingerprint(store,node=None):
    value=dict(reference=references(store),original=store.state()['reference'],placement_mode='none')
    if node:
        from .graph_flow import current_graph
        graph=current_graph(store)
        value.update(part=node.id,name=node.name,description=node.description,requirements=node.requirements,
                     original_image_box=node.image_box,
                     boxes={v:r.image_box for v,r in node.views.items()},
                     reference_keypoints={v:r.reference_keypoints for v,r in node.views.items()},
                     reference_contours={v:r.reference_contours for v,r in node.views.items()},
                     reference_visible_regions={v:r.reference_visible_regions for v,r in node.views.items()},
                     edges=[e.model_dump() for e in graph.edges if node.id in (e.parent,e.child)])
    return digest(value)


def image_fingerprint(store,node):
    from .part_view_session import fingerprint
    return fingerprint(store,node)


def context(store,node=None):
    from .graph_flow import policy
    ref=references(store)
    value=dict(original=str(store.root/store.state()['reference']),
        references={v:str(store.root/p) for v,p in ref['views'].items()},frames=ref['frames'],
        camera_convention='front +Z, back -Z, left -X, right +X; Y up; frames are estimated, not calibrated',
        source_fingerprint=source_fingerprint(store,node))
    value.update(placement_mode='none',
                 part_image_size=policy(store).model.image_size,
                 pose_requirement='Keep original joint angles, limb bends, fingers/grips, head/limb orientation and camera-relative pose; recenter/scale the image only, never repose the anatomy.')
    if node:
        from .graph_flow import current_graph
        graph=current_graph(store)
        value.update(part=node.model_dump(),relations=[e.model_dump() for e in graph.edges if node.id in (e.parent,e.child)],
                     graph=str(store.path('graph.json')))
        if node.group:
            group=next(g for g in graph.groups if g.id==node.group)
            canonical=next(n for n in graph.nodes if n.id==group.canonical)
            value.update(group=group.model_dump(),canonical_part=canonical.model_dump(),
                         canonical_images={v:str(store.root/r.image) for v,r in canonical.views.items() if r.image})
    return value


def alignment(store,node):
    from .part_view_session import alignment as session_alignment
    return session_alignment(store,node)


def submit_task(store,record,response):
    from .graph_flow import current_graph,install_graph
    kind=record['kind']
    if kind=='part_views_session':
        from .part_view_session import submit_session
        return submit_session(store,record,response)
    if kind=='reference_description':
        result=ReferenceDescription.model_validate(response)
        if result.source_fingerprint!=record['context']['source_fingerprint'] or result.source_fingerprint!=reference_description_basis(store):
            raise ValueError('Stale original-image description')
        value=result.model_dump()
        with store.transaction() as state:state['reference_description']=value
        write(store.path('reference_description.json'),value)
        return value
    if kind=='reference_views':
        result=ReferenceViews.model_validate(response);sizes=set()
        description=reference_description(store)
        if description is None:raise ValueError('Submit original-image description before generating reference views')
        fingerprint=digest(description)
        if result.description_fingerprint!=fingerprint or record['context'].get('description_fingerprint')!=fingerprint:
            raise ValueError('Stale reference description for generated views')
        generation_prompt=reference_generation_prompt(description['description'])
        if record['context'].get('generation_prompt')!=generation_prompt:
            raise ValueError('Reference generation prompt changed')
        for view,path in result.views.items():
            image=rgba(path);sizes.add(image.size);frame=result.frames[view]
            if not (0<=frame.cx<=image.width and 0<=frame.cy<=image.height):raise ValueError('View origin outside source canvas')
        if len(sizes)!=1:raise ValueError('Whole-object reference views must share canvas dimensions')
        value=dict(views={v:store.freeze(p,'reference_views') for v,p in result.views.items()},
                   frames={v:f.model_dump() for v,f in result.frames.items()},observations=result.observations,
                   source_description=description,description_fingerprint=fingerprint,generation_prompt=generation_prompt,
                   view_convention=SUBJECT_VIEW_CONVENTION)
        with store.transaction() as state:state['multiview_reference']=value
        write(store.path('reference_views.json'),value)
        store.publish_views('plan/views', value['views'])
        return value
    if kind=='organization_plan':
        result=OrganizationPlan.model_validate(response);graph=result.graph();ref=references(store)
        data=graph.model_dump();data.update(reference_views=ref['views'],view_frames=ref['frames'])
        install_graph(store,data)
        return dict(graph=store.state()['graph'],observations=result.observations)
    graph=current_graph(store);pid=record['context']['part']['id'];node=next(n for n in graph.nodes if n.id==pid)
    if record['context']['source_fingerprint']!=source_fingerprint(store,node):raise ValueError('Stale four-view sources')
    if kind=='part_view_plan':
        from .procedural import needs_classification
        result=PartViewPlan.model_validate(response);four_keys(result.image_boxes)
        classify=needs_classification(node)
        if classify and (result.shape_class is None or not result.shape_reason):
            raise ValueError('Imported unclassified parts require shape_class and shape_reason')
        if not classify and result.shape_class is not None and result.shape_class!=node.shape_class:
            raise ValueError('Part shape classification is already fixed')
        shape_class=result.shape_class if classify else node.shape_class
        if shape_class=='regular':
            four_keys(result.visibility)
            if all(v=='hidden' for v in result.visibility.values()):raise ValueError('Regular part needs at least one visible reference view')
        if result.source_fingerprint!=source_fingerprint(store,node):raise ValueError('Source fingerprint mismatch')
        with Image.open(store.root/store.state()['reference']) as original:valid_box(result.original_image_box,original.size)
        for view,box in result.image_boxes.items():
            with Image.open(store.root/graph.reference_views[view]) as image:valid_box(box,image.size)
        planned=node.image_box is not None and set(node.views)==set(VIEWS)
        if planned:
            visibility_only=classify or node.shape_class=='regular' and any(r.visibility is None for r in node.views.values())
            if not visibility_only:raise ValueError('Part was already planned')
            if (result.original_image_box!=node.image_box
                    or result.image_boxes!={v:r.image_box for v,r in node.views.items()}):
                raise ValueError('Visibility annotation must preserve existing fixed bounds')
        data=graph.model_dump();item=next(n for n in data['nodes'] if n['id']==pid)
        item.update(image_box=result.original_image_box,
                    image_four_views=None,
                    views={v:(node.views[v].model_copy(update={'visibility':result.visibility.get(v,node.views[v].visibility)}).model_dump()
                        if planned else PartView(image='',image_box=box,visibility=result.visibility.get(v)).model_dump()) for v,box in result.image_boxes.items()})
        if classify:
            item.update(shape_class=shape_class,shape_reason=result.shape_reason,
                backend='procedural_python' if shape_class=='regular' else node.backend)
        install_graph(store,data)
        return dict(graph=store.state()['graph'],observations=result.observations)
    raise ValueError('Unsupported multiview task')


def record_native_preprocessing(store,graph):
    """Record the actual native model inputs; never generate a second crop."""
    from .graph_flow import install_graph,current_graph
    from .symmetry import canonical_id
    data=graph.model_dump();changed=False;tasks=store.state()['tasks']
    for node in data['nodes']:
        canonical=canonical_id(graph,node['id'])
        task=tasks.get('geometry:'+canonical,{})
        result=task.get('result',{}).get('conditioning')
        if not result:continue  # Explicit imported meshes have no model-preprocessing claim.
        if not store.cached('geometry:'+canonical,task['fingerprint']):
            raise ValueError('Native preprocessing evidence changed')
        source=next(n for n in graph.nodes if n.id==canonical)
        for view,row in node['views'].items():
            if result['source_sha256'][view]!=sha(store.root/source.views[view].image):
                raise ValueError('Native preprocessing belongs to different part images')
            cropped=store.freeze(store.root/result['views'][view],'part_view_cropped_image')
            patch=dict(cropped_image=cropped,preprocessing=result['preprocessing'],conditioning_source=canonical)
            changed |= any(row.get(k)!=v for k,v in patch.items())
            row.update(patch)
    if changed:
        install_graph(store,data)
        return current_graph(store)
    return graph


def export_review(store,graph,acceptance):
    """Reuse original four-view evidence; overview preserves every RGBA pixel."""
    from ..render.raw_views import rgba_grid
    folder=store.path('decompose');folder.mkdir(exist_ok=True)
    pages=[];records={};labels=[]
    for node in graph.nodes:
        if acceptance['parts'][node.id]['status']=='skipped_unavailable':
            records[node.id]=dict(status='skipped_unavailable',reason=store.state()['skipped_parts'][node.id]['reason'])
            continue
        labels.append(node.id)
        evidence=alignment(store,node)
        records[node.id]=dict(name=node.name,original_image_box=node.image_box,
            image_four_views=node.image_four_views,
            views={v:r.model_dump() for v,r in node.views.items()},alignment=evidence,
            review=acceptance['parts'][node.id])
        part_panels=[];part_labels=[]
        raw=evidence.get('status') in ('skipped_shared','reference_crops','content_reviewed')
        if raw:
            if node.image_view_sheet:
                target=store.root/node.image_view_sheet
                source='native_four_view_sheet'
            else:
                target=folder/'original_views'/f'{node.id}.png'
                rgba_grid([store.root/node.views[v].image if node.views[v].image else None for v in VIEWS],target)
                source='original_individual_views'
            reference=str(target.relative_to(store.root)) if target.is_relative_to(store.root) else str(target)
            records[node.id].update(review_image=reference,review_image_source=source)
            pages.append(reference)
            continue
        for view in VIEWS:
            path=node.views[view].image if raw else evidence['views'][view]['comparison']
            if not path:continue
            label=node.id+' / '+view
            if raw:label+=' / '+('REFERENCE CROP' if node.shape_class=='regular' else 'CONTENT REVIEWED' if evidence.get('status')=='content_reviewed' else 'SHARED - NOT REVIEWED')
            part_panels.append(store.root/path);part_labels.append(label)
        target=folder/f'review_{len(pages)+1:03d}.png'
        sheet(part_panels,part_labels,target,tile=640);pages.append(str(target.relative_to(store.root)))
    overview=folder/'contact_sheet.png'
    if pages:rgba_grid([store.root/p for p in pages],overview,columns=2)
    write(folder/'manifest.json',dict(pipeline='multiview',original=store.state()['reference'],
        reference_views=graph.reference_views,view_frames={v:f.model_dump() for v,f in graph.view_frames.items()},
        overview=str(overview.relative_to(store.root)),pages=pages,parts=records,
        overview_layout=dict(columns=min(2,len(pages)),part_ids=labels,source='original_four_views',resized=False,alpha='preserved'),
        placement_mode='none',
        preprocessing='Raw centered RGBA images feed the selected backend preprocessing (default Step1X-3D with approved alpha); no extra model crop. No image-stage placement or overlay is computed; 3D placement is solved during assembly. cropped_image is absent until inference; shared geometry records its canonical conditioning_source.'))


def advance(store,gpu):
    from .graph_flow import policy,current_graph,_request,finish_graph
    cfg=policy(store);state=store.state();ref=references(store)
    if ref is None:
        description=reference_description(store)
        if description is None:
            return _request(store,'reference_description','reference_description',dict(
                original=str(store.root/state['reference']),brief=state['brief'],
                source_fingerprint=reference_description_basis(store)),SCHEMAS['reference_description'])
        return _request(store,'reference_views','reference_views',dict(original=str(store.root/state['reference']),brief=state['brief'],
            view_order=list(VIEWS),source_description=description['description'],description_fingerprint=digest(description),
            generation_prompt=reference_generation_prompt(description['description']),
            frame_note='After generation, return observed body-axis origins and common world-scale estimates for downstream placement. These are not generation instructions or physical calibration.'),SCHEMAS['reference_views'])
    if 'render_reference' not in state:
        return _request(store,'reference_mask','reference_mask',dict(original=str(store.root/state['reference']),brief=state['brief']),
            dict(type='object',required=['mask','observations'],properties={'mask':{'type':'string'},'observations':{'type':'array','items':{'type':'string'},'minItems':1}},additionalProperties=False))
    if not state['graph']:
        return _request(store,'organization_plan','organization_plan',dict(context(store),brief=state['brief'],max_parts=cfg.max_parts),SCHEMAS['organization_plan'])
    submitted = {record['kind'] for record in state['requests'].values() if record['status'] == 'submitted'}
    if 'organization_plan' in submitted and 'graph_neighbors' not in submitted:
        from .graph_neighbors import request_neighbors
        return request_neighbors(store)
    if schedule_parts(store):return 'waiting_for_agent'
    graph=current_graph(store)
    from .graph_flow import image_acceptance_report
    state=store.state()
    acceptance=image_acceptance_report(store,graph)
    export_review(store,graph,acceptance)
    if cfg.stop_after=='images':
        result=dict(status='complete_images',stage='images',graph=state['graph'],parts=len(graph.nodes),
            images={n.id:n.image for n in graph.nodes},views={n.id:{v:r.model_dump() for v,r in n.views.items()} for n in graph.nodes},
            image_acceptance=acceptance,finished_at=now())
        write(store.path('image_results.json'),result);write(store.path('completion.json'),result)
        with store.transaction() as state:state['status']='complete_images'
        return 'complete_images'
    return finish_graph(store,gpu,graph,acceptance)


def schedule_parts(store):
    """Plan fixed inputs, then fill independent canonical slots. No model work."""
    from .graph_flow import policy,current_graph,_request
    from .symmetry import canonical_id
    cfg=policy(store)
    if not store.state().get('graph') or 'render_reference' not in store.state() or references(store) is None:return False
    from .part_view_session import request_context, fingerprint
    from .part_view_sharing import share, source_record
    from .procedural import needs_classification
    graph=current_graph(store)
    for pid in graph.assembly_order():
        node=next(n for n in graph.nodes if n.id==pid)
        if pid in store.state().get('skipped_parts',{}):continue
        if (node.image_box is None or set(node.views)!=set(VIEWS) or needs_classification(node)
                or node.shape_class=='regular' and any(r.visibility is None for r in node.views.values())):
            _request(store,'part_view_plan:'+pid,'part_view_plan',context(store,node),SCHEMAS['part_view_plan'])
            return True
    # Finish all fixed plans before exposing independent generation requests.
    # Image selections thereafter cannot change another part's review inputs.
    from .engine import pending
    active={r['context']['part']['id'] for r in pending(store) if r['kind']=='part_views_session'}
    deferred=False
    for pid in graph.assembly_order():
        node=next(n for n in graph.nodes if n.id==pid)
        if pid in store.state().get('skipped_parts',{}):continue
        if canonical_id(graph,pid)!=pid:
            if source_record(store,graph,node) is None:
                deferred=True;continue
            graph=share(store,graph,node)
            continue
        if node.shape_class=='regular':
            from .procedural import prepare_references
            from .part_availability import call
            graph=call(store,pid,'reference_crops',prepare_references,store,graph,node)
            continue
        check=store.state()['part_checks'].get(pid)
        if not check or check.get('fingerprint')!=fingerprint(store,node):
            deferred=True
            if pid in active or len(active)>=cfg.part_image_max_concurrency:continue
            ctx=request_context(store,node)
            _request(store,'part_views_session:'+pid,'part_views_session',ctx,SCHEMAS['part_views_session'])
            active.add(pid)
    return bool(active or deferred)
