"""Persist reference-grounded part prose before reserving any image generation."""
from pydantic import Field, model_validator

from ..schemas import Model
from ..multiview import VIEWS, View
from .storage import digest, sha, read, write, now


VIEW_DIRECTIONS = {
    'front': 'Top left, front view. Match the object front and part orientation in the full front reference.',
    'back': 'Top right, back view. Keep the same pose as the front and retain each asymmetric feature on its original side.',
    'left': 'Bottom left. Match the full left reference and look from -X so the object front projects toward image right.',
    'right': 'Bottom right. Match the full right reference and look from +X so the object front projects toward image left.',
}


class PartDescription(Model):
    detailed_description: str = Field(min_length=1, pattern=r'\S')
    view_descriptions: dict[View, str]

    @model_validator(mode='after')
    def four_descriptions(self):
        if set(self.view_descriptions) != set(VIEWS) or any(not s.strip() for s in self.view_descriptions.values()):
            raise ValueError('Describe all four view directions, orientation landmarks and occlusion/inference')
        return self


def enabled(store):
    from .graph_flow import policy
    return policy(store).part_image_prompt == 'description_first_v1'


def save(store, node, session, value):
    """Called inside the part-session submission lock; never spends image budget."""
    if any(a['status'] == 'generating' for a in session['attempts']):
        raise ValueError('Resolve pending generation before changing its description')
    from .graph_flow import current_graph
    from .part_view_session import basis
    parsed = PartDescription.model_validate(value)
    graph = current_graph(store)
    references = {v:dict(path=graph.reference_views[v], sha256=sha(store.root/graph.reference_views[v])) for v in VIEWS}
    data = dict(contract='description_first_v1', basis=basis(store, node), part_id=node.id,
                brief=node.description, references=references, **parsed.model_dump())
    fingerprint = digest(data)
    path = store.path('decompose/data/part_view_sessions')/node.id/'descriptions'/(fingerprint+'.json')
    if path.exists():
        previous=read(path)
        if (previous.get('fingerprint')!=fingerprint or
            digest({k:v for k,v in previous.items() if k not in ('fingerprint','created_at')})!=fingerprint):
            raise ValueError('Part description evidence changed')
    else:write(path, dict(data, fingerprint=fingerprint, created_at=now()))
    record = dict(path=str(path.relative_to(store.root)), sha256=sha(path), fingerprint=fingerprint)
    with store.transaction() as state:
        target=state['part_view_sessions'][node.id]
        target['description']=record
        if record not in target.setdefault('description_history',[]):target['description_history'].append(record)
    return load(store, node.id)


def load(store, pid):
    session=store.state()['part_view_sessions'][pid]
    record=session.get('description')
    if not record:return None
    if sha(store.root/record['path'])!=record['sha256']:raise ValueError('Part description evidence changed')
    value=read(store.root/record['path'])
    if value['basis']!=session['basis']:raise ValueError('Stale part description')
    for ref in value['references'].values():
        if sha(store.root/ref['path'])!=ref['sha256']:raise ValueError('Part description reference changed')
    return value


def public_context(store,pid):
    if not enabled(store):return {}
    value=load(store,pid)
    directions=dict(VIEW_DIRECTIONS)
    return dict(description_required=True, view_directions=directions,
        part_description={k:value[k] for k in ('detailed_description','view_descriptions','fingerprint')} if value else None)


def _aspect_ratio_prompt(node):
    """Use planned full-part bounds as unitless, approximate silhouette guidance."""
    rows=[]
    for source in VIEWS:
        if source not in node.views:continue
        left,top,right,bottom=node.views[source].image_box
        ratio=(bottom-top)/(right-left)
        rows.append(f'{source} from the {source} reference has a height-to-width ratio of approximately {ratio:.3g}:1.')
    if not rows:return ''
    return ('\n<estimated_part_aspect_ratios>\n'
        'The 2D plan estimates these unitless ratios for the projected whole part. '
        'Measure the full vertical and horizontal extent of its silhouette within each view, including all of its structures and attached details. '
        'Keep the canvas aspect ratio and individual feature widths separate from this measurement.\n'+'\n'.join(rows)+'\n'
        'Use the full references and part description to preserve these approximate proportions and the relative positions of key structures. '
        'Center and uniformly scale the whole part with padding. Preserve joint angles, gaps between structures, and local widths. '
        'Render the same complete shape and fixed pose in all four quadrants without stretching individual views. '
        'Infer supported backs, sides and connecting spans from the visible references. '
        'Exclude occluders and separately planned parts from the silhouette and predicted extent. '
        'Treat these ratios as approximate guidance and prioritize visible evidence. '
        'Output four views of the complete single part on a truly transparent background, without scale lines, numerals, or annotations.\n'
        '</estimated_part_aspect_ratios>')


def generation_input(store,pid,feedback=None):
    value=load(store,pid)
    if value is None:raise ValueError('Submit action=describe with detailed_description and all four view_descriptions before generation')
    prompt=(f'Extract and complete the following single part from the four whole-object views. {value["brief"]}\n'
        'The full references are in front, back, left, and right order. Preserve the pose, proportions, and materials shown.\n'
        '<part_description>\n'+value['detailed_description']+'\n</part_description>\n'
        '<view_descriptions>\n'+'\n'.join(f'{v}: {VIEW_DIRECTIONS[v]}\n{value["view_descriptions"][v]}' for v in VIEWS)
        +'\n</view_descriptions>\n'
        'Prefer a 1036 × 1036 RGBA PNG with actual transparency. Use a 2 × 2 grid of equal quadrants with front and back '
        'on the top row and left and right on the bottom row. '
        'Show the same complete, fixed-pose part in each quadrant. Center and uniformly scale it with padding. '
        'Keep joint angles, bends, and grip unchanged. '
        'Retain the small ornaments and 3D details that belong to this part. Exclude other independent parts. '
        'Respect the same termination boundaries across views. '
        'Omit text, labels, borders, dividers, ground, and cast shadows. Keep the reference handedness and view order.')
    from .graph_flow import current_graph, policy
    node=next(n for n in current_graph(store).nodes if n.id==pid)
    from .engine import organization_rule
    prompt+=('\nGenerate only the geometry and interfaces assigned to this node. '
        'Preserve its 3D ornaments, their arrangement and relief, its silhouette and volume. Exclude separately planned parts.\n'
        +organization_rule('exterior_extent',decomposition_level=policy(store).decomposition_level))
    prompt+=_aspect_ratio_prompt(node)
    from .part_view_session import failed_review_feedback
    failed_review=failed_review_feedback(store,pid)
    if failed_review:
        import json
        prompt+='\nAddress every issue from the previous failed review while preserving the part boundary, references, and pose.\n'+json.dumps(failed_review,ensure_ascii=False)
    if feedback:prompt+='\nApply the following feedback within the same reference and pose constraints.\n'+str(feedback)
    images=[str(store.root/value['references'][v]['path']) for v in VIEWS]
    from .editing import use_edit_reference
    prompt,images=use_edit_reference(store,prompt,images)
    return dict(prompt=prompt, referenced_image_paths=images,
                transparent_background=True, description_fingerprint=value['fingerprint'])
